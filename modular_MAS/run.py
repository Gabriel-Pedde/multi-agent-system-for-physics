"""
CLI entry point: run a Co-Scientist campaign for a registered Problem plugin.

The engine (core/) is problem-agnostic; PROBLEMS maps a --problem name to a
factory, so porting the orchestrator to a new physical problem is: implement
core.problem.Problem, register the factory here, done.

Run (from repo root):
    python -m modular_MAS.run --problem headon --backend ollama --max-rounds 3
    python -m modular_MAS.run --problem headon --resume output/headon_metric/campaign_<stamp>
    python -m modular_MAS.run --problem turb --backend nim --skip-retrieve
    python -m modular_MAS.run --problem spinchain --backend vllm --reuse-corpus
    python -m modular_MAS.run --problem spinchain_bench --backend vllm --reuse-corpus
    python -m modular_MAS.run --config modular_MAS/CONFIGURATION.md --backend ollama --init-only
    python -m modular_MAS.run --config modular_MAS/CONFIGURATION.md --backend ollama
    python -m modular_MAS.run --plan output/init_plan_<stamp>.json
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from .core.hypothesis import campaign_dir, campaign_stamp, load_latest_round
from .core.llm import OPENROUTER_EFFORTS, VLLM_EFFORTS, VLLM_THINKING_BUDGET, make_backend
from .core.orchestrator import run, write_report
from .core.problem import Problem


def _make_headon() -> Problem:
    from .headon.problem import HeadOnMetricProblem
    return HeadOnMetricProblem()


def _make_turb() -> Problem:
    from .turb.problem import TurbulenceClosureProblem
    return TurbulenceClosureProblem()


def _make_spinchain() -> Problem:
    from .spinchain.problem import SpinChainProblem
    return SpinChainProblem("frontier")


def _make_spinchain_bench() -> Problem:
    from .spinchain.problem import SpinChainProblem
    return SpinChainProblem("benchmark")


PROBLEMS = {
    "headon": _make_headon,
    "turb": _make_turb,
    "spinchain": _make_spinchain,
    "spinchain_bench": _make_spinchain_bench,
}


def build_config(problem: Problem, args) -> dict:
    constants = problem.default_constants()
    if args.tol is not None:
        if "tol" not in constants:
            print(f"[config] WARNING: --tol has no effect on {problem.name}: it has "
                  "no single 'tol' constant (its tolerances are per-gate constants)")
        constants["tol"] = args.tol
    return {
        "problem": problem.name,
        "provider": args.backend,
        "creative_model": args.model,
        # Defaults to the CREATIVE model, not to the provider default: with the
        # provider default here, `--model X` would move only the creative backend
        # and leave the critic on the built-in slug. With --provider-pin that
        # upstream may not serve the slug at all: every reflect call then 404s
        # and the whole generation is silently left without a critique.
        "critique_model": args.critique_model or args.model,
        "reasoning_effort": args.reasoning_effort,
        "thinking_budget": args.thinking_budget,
        "provider_pin": args.provider_pin,
        "seed": args.seed,
        "constants": constants,
        "task": problem.task(constants),
        "max_rounds": args.max_rounds,
        "n_generate": args.n_generate,
        "pool_size": args.pool_size,
        "evolve_k": args.evolve_k,
        "exemplars": args.exemplars,
        "resume": args.resume,
        "reuse_corpus": args.reuse_corpus,
        "skip_retrieve": args.skip_retrieve,
        "papers_per_topic": args.papers_per_topic,
        "corpus_dir": str(problem.corpus_dir),
        "notebook_size": args.notebook_size,
        "evolve_tools": not args.no_evolve_tools,
        "evolve_calls": args.evolve_calls,
        "parent_choice": not args.no_parent_choice,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Co-Scientist campaign runner (problem-agnostic engine + problem plugins)")
    p.add_argument("--problem", choices=sorted(PROBLEMS), default="headon")
    p.add_argument("--backend", choices=["ollama", "vllm", "nim", "openrouter"],
                   default="nim")
    p.add_argument("--model", default=None, help="creative model id (default: provider default)")
    p.add_argument("--critique-model", default=None,
                   help="reflection model id (default: --model, or the provider "
                        "default if that is unset too)")
    # The union of the two backends' vocabularies: the levels are the served
    # model's, not a shared standard, and each branch rejects the ones it cannot
    # render (see vllm_thinking / openrouter_reasoning) at backend construction.
    p.add_argument("--reasoning-effort",
                   choices=sorted(set(OPENROUTER_EFFORTS) | set(VLLM_EFFORTS)),
                   default="off",
                   help="openrouter and vllm only: think before answering. OFF by "
                        "default because reasoning comes out of the same completion "
                        "budget as the answer, and a model that does not stop "
                        "thinking spends all of it and returns no tool call at all "
                        "(measured on both routes — see core/llm.py). Valid levels "
                        f"are {'/'.join(OPENROUTER_EFFORTS)} on openrouter and "
                        f"{'/'.join(VLLM_EFFORTS)} on vllm; turn it on only for a "
                        "model measured to terminate well inside the cap")
    p.add_argument("--thinking-budget", type=int, default=VLLM_THINKING_BUDGET,
                   help="vllm only: HARD cap on reasoning tokens per call, "
                        "enforced by the sampler (it forces </think> when spent, "
                        "so the tool call still happens). Only applies with "
                        "--reasoning-effort on (default: %(default)s). 0 or "
                        "less means unlimited, which "
                        "can spend a call's whole completion cap on reasoning and "
                        "return nothing — do not ask for it without a reason")
    p.add_argument("--seed", type=int, default=None,
                   help="vllm only: base sampling seed, stamped per LLM call as "
                        "base + a call counter (NOT one constant seed: vLLM "
                        "honours `seed` per request, so a constant would make "
                        "every call with an identical prompt return identical "
                        "text). Two campaigns with different --seed draw "
                        "independently and each records its seed in the "
                        "checkpoint config — which is what a variance study "
                        "needs. It does NOT give bitwise replay: under "
                        "continuous batching vLLM's numerics depend on which "
                        "requests decode together. Unset (default) leaves the "
                        "sampler exactly as every campaign so far ran it")
    p.add_argument("--provider-pin", default=None,
                   help="openrouter only: pin the upstream (e.g. 'openai', "
                        "'azure/eu') with allow_fallbacks=false. Unpinned, a slug "
                        "is load-balanced across upstreams that differ in price "
                        "and in whether they honour the reasoning parameter, so a "
                        "pin is what makes a run reproducible and priceable")
    p.add_argument("--max-rounds", type=int, default=3)
    p.add_argument("--n-generate", type=int, default=3, help="new proposals per round")
    p.add_argument("--pool-size", type=int, default=10, help="max active hypotheses after dedup")
    p.add_argument("--evolve-k", type=int, default=3, help="hypotheses evolved per round")
    p.add_argument("--exemplars", type=int, default=3, help="leaders shown to the generator")
    p.add_argument("--tol", type=float, default=None,
                   help="override the problem's per-gate pass tolerance")
    p.add_argument("--resume", default=None, help="campaign dir to resume from")
    p.add_argument("--reuse-corpus", action="store_true",
                   help="skip the arXiv MCP download agent if an index/PDFs exist")
    p.add_argument("--skip-retrieve", action="store_true",
                   help="bypass literature retrieval entirely (offline runs / no-literature ablation)")
    p.add_argument("--papers-per-topic", type=int, default=6,
                   help="papers the retriever downloads per topic")
    p.add_argument("--corpus-dir", default=None,
                   help="literature corpus directory (index.json + ingested.json) to "
                        "use instead of the problem's own corpus, e.g. a filtered copy "
                        "with some papers held out; default: the problem's corpus")
    p.add_argument("--notebook-size", type=int, default=16,
                   help="max passages in the literature notebook")
    p.add_argument("--no-evolve-tools", action="store_true",
                   help="ablation: evolve with a single structured call, without "
                        "the evaluator tools (and so without measured evidence)")
    p.add_argument("--evolve-calls", type=int, default=3,
                   help="evaluator tool-call budget per evolved parent (hard "
                        "limit; 1 gives each agent a single measurement)")
    p.add_argument("--no-parent-choice", action="store_true",
                   help="ablation: evolve the top-K hypotheses by rank instead "
                        "of letting an agent choose the K parents (by headroom) "
                        "from the whole active pool, newborns included")
    p.add_argument("--config", default=None,
                   help="a researcher's CONFIGURATION.md: an LLM init agent (on "
                        "--backend/--model) translates it into the problem, knobs, "
                        "seeds, literature queries and prompt notes of the campaign. "
                        "Flags given explicitly on the command line still win")
    p.add_argument("--plan", default=None,
                   help="replay a resolved init plan without the LLM: an "
                        "init_plan.json or any round_*.json of a configured campaign")
    p.add_argument("--init-only", action="store_true",
                   help="with --config: resolve and print the plan, write it to "
                        "output/init_plan_<stamp>.json, and stop before the campaign")
    return p


def explicit_dests(p: argparse.ArgumentParser) -> set[str]:
    """The dests set ON THE COMMAND LINE (abbreviations included): re-parse with
    every default suppressed, so only what was actually typed survives."""
    saved = {a.dest: a.default for a in p._actions}
    for a in p._actions:
        a.default = argparse.SUPPRESS
    try:
        return set(vars(p.parse_args()))
    finally:
        for a in p._actions:
            a.default = saved[a.dest]


def _load_plan(path: str) -> dict:
    data = json.loads(Path(path).read_text())
    return data.get("config", {}).get("init", data) if "round" in data else data


def configure(p: argparse.ArgumentParser, args) -> tuple[Problem, dict | None]:
    """Pick the Problem and fold an init plan (from --config, --plan, or the
    checkpoint being resumed) into args. Returns (problem, resolved plan|None)."""
    from .core import init_agent
    resolved = None
    if args.config:
        md = Path(args.config).read_text()
        problems = {}
        for name, make in PROBLEMS.items():
            try:
                problems[name] = make()
            except Exception as exc:      # one broken plugin must not block the rest
                print(f"[init] problem {name!r} unavailable ({type(exc).__name__}: {exc})")
        backend = make_backend("init", args.backend, args.model, args.reasoning_effort,
                               args.provider_pin, thinking_budget=args.thinking_budget)
        resolved, warnings = init_agent.plan_campaign(backend, md, problems, p)
        resolved.update({"config_file": str(args.config), "config_text": md,
                         "warnings": warnings})
    elif args.plan:
        resolved = _load_plan(args.plan)
    elif args.resume:
        ckpt = load_latest_round(Path(args.resume))
        resolved = ((ckpt or {}).get("config") or {}).get("init")
    if resolved is None:
        return PROBLEMS[args.problem](), None

    explicit = explicit_dests(p)
    if "problem" in explicit and args.problem != resolved["problem"]:
        sys.exit(f"--problem {args.problem} contradicts the configuration's "
                 f"problem {resolved['problem']!r}")
    for dest, value in resolved["settings"].items():
        if dest in explicit:
            print(f"[init] {dest}: command line {getattr(args, dest)!r} overrides "
                  f"configuration {value!r}")
        else:
            setattr(args, dest, value)
    args.problem = resolved["problem"]
    problem = PROBLEMS[resolved["problem"]]()
    init_agent.apply_patch(problem, resolved["patch"])
    print("[init] campaign plan\n  " + init_agent.describe(resolved).replace("\n", "\n  "))
    for w in resolved.get("warnings", []):
        print(f"[init] WARNING: {w}")
    return problem, resolved


if __name__ == "__main__":
    p = build_parser()
    args = p.parse_args()
    problem, resolved = configure(p, args)
    if args.corpus_dir:
        cdir = Path(args.corpus_dir)
        if not (cdir / "index.json").exists():
            sys.exit(f"--corpus-dir {cdir}: no index.json there")
        problem.corpus_dir = cdir           # instance attribute shadows the class default
    config = build_config(problem, args)
    if resolved is not None:
        config["init"] = resolved
        if args.init_only:
            out = Path("output") / f"init_plan_{datetime.now():%Y%m%d_%H%M%S}.json"
            out.parent.mkdir(exist_ok=True)
            out.write_text(json.dumps(resolved, indent=1))
            sys.exit(f"[init] --init-only: plan written to {out}")
        if not args.resume:
            config["campaign_dir"] = str(campaign_dir(
                "output", problem.name, campaign_stamp()))
            (Path(config["campaign_dir"]) / "init_plan.json").write_text(
                json.dumps(resolved, indent=1))
    final = run(problem, config)
    write_report(problem, final)
