"""
Problem-agnostic Co-Scientist orchestrator.

One round = librarian -> generate -> evaluate -> proximity -> reflect ->
evolve -> rank -> meta -> supervisor; the supervisor loops or terminates:

  START -> retrieve(corpus download + ingest) -> seed ─┐
                                                       ▼
        ┌──────── librarian(LLM, curate notebook passages)       ◀───┐
        │                    │                                       │
        │  generate(LLM, n differentiated slots)                     │
        │   -> evaluate(problem.evaluate, deterministic)             │
        │   -> proximity(dedup/cap) -> reflect(LLM, batched)         │
        │   -> evolve(LLM + evaluator tools: measure, then move)     │
        │   -> rank(score) -> meta_review(LLM) -> supervisor ────────┘
        │                                  │ (checkpoint each round;
        │                                  │  plateau detector -> pivot)
        └──────────────────── loop ◀───────┴── terminate -> END

Retrieve only downloads and ingests the corpus; the librarian rebuilds the
literature notebook every round from its own queries and last round's
citations, and the agents read it as `notebook.render(state["notebook"])`.
With --skip-retrieve the librarian is a pass-through and there is no notebook.

The evolution agent is where measurement lives: it runs the deterministic
evaluator on candidate variants of its parent before choosing its moves, and
its findings are carried to the meta-review and the next generation round as
measured evidence (`compute_findings`).

Deduplication runs before reflect so the LLM critique and the evolution slots
are never spent on a hypothesis that is already a known reparametrisation.

Everything physical is delegated to a Problem plugin (core/problem.py): the
engine owns only the tournament topology, the pool bookkeeping, checkpointing
and the LLM-call scaffolding. The LLM backend is pluggable (llm.py): NIM by
default, supports ollama and vllm as well.

Run via the problem registry CLI:
    python -m modular_MAS.run --problem headon --backend ollama --max-rounds 3
"""

from __future__ import annotations

import asyncio
import math
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, TypedDict

from dotenv import load_dotenv

load_dotenv()

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.graph import END, START, StateGraph

from . import notebook as litnb
from . import rag
from .agents import (_ruled_out, evolve, generate, meta_review, reflect_batch,
                     select_parents)
from .hypothesis import (
    active,
    campaign_dir,
    campaign_stamp,
    load_latest_round,
    make_hypothesis,
    retired,
    save_round,
    store_evaluation,
)
from .llm import make_backend, token_usage
from .problem import Problem
from .proximity import deduplicate, matches_any, tag_known
from .ranking import leaderboard, match_key
from .tools import best_edit_subset

_CORE_DIR = Path(__file__).resolve().parent

FINDINGS_LIMIT = 4000   # chars of a round's measured evidence carried in state
                        # (per parent: the re-run variant table + the local
                        # search note, so it holds k parents' worth)
PLATEAU_PATIENCE = 3    # flat rounds before the supervisor demands a pivot
PLATEAU_ATOL = 1e-2     # absolute score gain below which a round counts as flat
                        # (the score is tiered, so a relative tolerance would
                        # scale with the tier offset rather than with progress)
BARREN_PATIENCE = 2     # consecutive rounds admitting nothing before halting


def improved(cur: list, ref: list, atol: float) -> bool:
    """Did the champion's ranking key improve?

    The key is ranking.match_key without its tier slot, so it is whatever that
    function orders on — [gates missed, score], or [integrity missed, score,
    other gates missed] for a problem that declares integrity_gates. This
    function must not have its own opinion about which of those it is: the
    plateau detector deciding progress on a different quantity than the pool
    ranks on is how a round that drops the score by a whole PN tier gets recorded
    as flat, because the flat gate count went UP when the closed order exposed
    the order above it. Compare the key the ranker built, element by element.

    Lexicographic, with an ABSOLUTE tolerance on the score slot. The tolerance
    used to be RELATIVE (1% of the score) and the score is tiered by PN order:
    at a score of ~21 that demanded a 0.21 improvement, so a round that
    genuinely moved the 1PN residual by 0.05 was recorded as flat and the
    plateau detector fired a pivot away from a family that was converging. The
    score's units are fixed (an RMS residual plus a tier offset), so what counts
    as progress is an absolute quantity, ~1e-2. Slots either side of it are
    counts and decide on their own, in either direction."""
    if cur[0] != ref[0]:
        return cur[0] < ref[0]
    if math.isinf(ref[1]):
        return cur[1] < ref[1]
    if cur[1] < ref[1] - atol:
        return True
    if cur[1] > ref[1] - atol:
        return False
    return cur[2] < ref[2]


def selectable_parents(board: list[dict], problem: Problem) -> list[dict]:
    """The hypotheses an agent may spend an evolution slot on: ranking tier 0,
    i.e. admissible and not a reparametrisation of a reference yardstick.

    Demoting reference clones out of the evolution slots is a property of the
    rank order (ranking.match_key), so handing the choice of parents to an agent
    must not quietly undo it — free choice is over WHICH promising hypothesis to
    move, not over whether to spend the round re-deriving the textbook answer."""
    return [h for h in board if match_key(h, problem)[0] == 0]


def honour_choice(board: list[dict], pickable: list[dict], ids: list[str],
                  k: int) -> tuple[list[dict], int]:
    """Turn a selector's answer into exactly k parents. Returns (parents, n_used)
    where n_used counts the selector's ids that survived.

    Everything the engine cannot verify is repaired rather than trusted:
    unknown/duplicate/non-selectable ids are dropped, a short answer is topped
    up in rank order and a long one truncated, so a malformed answer costs the
    round its selection but never its evolution."""
    by_id = {h["id"]: h for h in pickable}
    chosen, taken = [], set()
    for hid in ids:
        if hid in by_id and hid not in taken:
            taken.add(hid)
            chosen.append(by_id[hid])
    chosen = chosen[:k]
    used = len(chosen)
    for hyp in board:                       # top up in rank order if under-filled
        if len(chosen) >= k:
            break
        if hyp["id"] not in taken:
            taken.add(hyp["id"])
            chosen.append(hyp)
    return chosen, used


def _ruled_out_view(pool: list[dict]) -> list[dict]:
    return _ruled_out(retired(pool))


# ── Graph state (JSON-serialisable; the Problem instance is NOT in it) ────────

class CampaignState(TypedDict, total=False):
    pool: list[dict]
    round: int
    next_id: int
    meta_insight: str
    compute_findings: str           # measured evidence from the evolution agents
    notebook: dict | None           # literature notebook (core/notebook.py); None = no literature
    champion: dict | None
    score_history: list[list]       # per PRODUCTIVE round: champion match_key[1:]
    pivot_note: str                 # nonempty while the plateau detector demands a pivot
    last_pivot_round: int
    round_telemetry: dict           # this round's call/accept/failure counts (checkpointed)
    barren_rounds: int              # rounds that admitted no hypothesis at all
    barren_streak: int              # ... of them back to back, right now
    tokens_offset: dict             # campaign tokens spent BEFORE this process (resume)
    tokens: dict                    # campaign-cumulative tokens, by model + totals
    terminate: bool
    terminate_reason: str
    config: dict[str, Any]


def _backends(cfg: dict):
    creative = make_backend("creative", cfg["provider"], cfg.get("creative_model"),
                            cfg.get("reasoning_effort"), cfg.get("provider_pin"),
                            thinking_budget=cfg.get("thinking_budget"),
                            seed=cfg.get("seed"))
    critique = make_backend("critique", cfg["provider"], cfg.get("critique_model"),
                            cfg.get("reasoning_effort"), cfg.get("provider_pin"),
                            thinking_budget=cfg.get("thinking_budget"),
                            seed=cfg.get("seed"))
    return creative, critique


_TOKEN_FIELDS = ("input_tokens", "output_tokens", "total_tokens")


def _merge_usage(a: dict, b: dict) -> dict:
    """Sum two {model: {token counts}} maps, adding nested int fields.

    Nested because a provider reports cache reads and reasoning tokens under
    *_token_details, and those are the ones that decide whether a cached system
    primer is paying for itself."""
    out = {k: dict(v) for k, v in a.items()}
    for model, counts in b.items():
        dst = out.setdefault(model, {})
        for field, val in counts.items():
            if isinstance(val, dict):
                sub = dst.setdefault(field, {})
                for k, v in val.items():
                    sub[k] = sub.get(k, 0) + v
            else:
                dst[field] = dst.get(field, 0) + val
    return out


def _round_tokens(state: CampaignState) -> tuple[dict, dict]:
    """(campaign-cumulative token usage, this round's delta).

    Cumulative spans a --resume: llm.USAGE only counts this process, so the
    checkpoint's total is carried in `tokens_offset` and added back on. Without
    that the deltas go negative on the first round after a resume, which is
    worse than no accounting at all — it would understate the campaign."""
    by_model = _merge_usage(state.get("tokens_offset") or {}, token_usage())
    cum = {f: sum(m.get(f, 0) for m in by_model.values()) for f in _TOKEN_FIELDS}
    prev = state.get("tokens") or {}
    delta = {f: cum[f] - prev.get(f, 0) for f in _TOKEN_FIELDS}
    return {"by_model": by_model, **cum}, delta


# ── Literature retrieval ──────────────────────────────────────────────────────

async def _download_literature(problem: Problem, cfg: dict) -> None:
    """LLM agent wired to the arXiv MCP server: search + download PDFs into the
    problem's corpus (ARXIV_CORPUS_DIR redirects the server's downloads)."""
    backend = make_backend("creative", cfg["provider"], cfg.get("creative_model"),
                           cfg.get("reasoning_effort"), cfg.get("provider_pin"),
                           thinking_budget=cfg.get("thinking_budget"),
                           seed=cfg.get("seed"))
    servers = {
        "arxiv": {
            "transport": "stdio",
            "command": sys.executable,
            "args": [str(_CORE_DIR / "arxiv_mcp_server.py")],
            "env": {**{k: v for k, v in os.environ.items() if not k.startswith("BASH_FUNC_")},
                    "ARXIV_CORPUS_DIR": str(problem.corpus_dir)},
        }
    }
    client = MultiServerMCPClient(servers)
    tools = await client.get_tools()
    agent = create_agent(backend.chat, tools=tools)
    n = cfg.get("papers_per_topic", 6)
    topics = "\n".join(f"- {t}" for t in problem.download_topics)
    prompt = (
        f"You are the literature retriever for {problem.retriever_mission} "
        f"For EACH topic below, call search_arxiv with a focused query, pick the {n} "
        "most relevant papers, and call download_paper with their arxiv_id so they "
        f"enter the RAG corpus.\n\nTopics:\n{topics}\n\n"
        "When done, reply with one line per downloaded paper (id + why relevant)."
    )
    result = await agent.ainvoke(
        {"messages": [HumanMessage(prompt)]},
        config={"recursion_limit": 60},
    )
    os.makedirs("output", exist_ok=True)
    with open(f"output/{problem.name}_retriever.txt", "a") as f:
        f.write(f"Prompt: {prompt}\nResponse: {result['messages'][-1].content}\n")
        f.write("-" * 40 + "\n")


# ── Build & run ───────────────────────────────────────────────────────────────

def build_graph(problem: Problem):
    """Build the orchestrator graph for a Problem plugin. The nodes close over
    the (non-serialisable) Problem instance; the state stays JSON-safe."""

    async def retrieve_node(state: CampaignState) -> dict:
        """Optionally grow the corpus via the arXiv MCP agent, then ingest it
        (the librarian reads it every round). --reuse-corpus skips the download
        when an index/PDFs exist; --skip-retrieve bypasses the node entirely
        (offline runs / testing what the model recalls on its own)."""
        cfg = state["config"]
        if cfg.get("skip_retrieve"):
            print("[retrieve] skipped (--skip-retrieve)")
            return {}
        try:
            store = rag.load_store(problem.corpus_dir)
            have_corpus = ((problem.corpus_dir / "index.json").exists()
                           or any(problem.corpus_dir.glob("*.pdf")))
            if not (cfg.get("reuse_corpus") and have_corpus):
                try:
                    await _download_literature(problem, cfg)
                except Exception as exc:    # a flaky download must NOT discard an existing corpus
                    print(f"[retrieve] download skipped ({type(exc).__name__}: {exc})")
            new_chunks = rag.ingest_corpus(store, problem.corpus_dir)
            print(f"[retrieve] corpus ingested ({new_chunks} new chunks): "
                  f"{problem.corpus_dir}, {len(store.store)} chunks")
        except Exception as exc:
            print(f"[retrieve] skipped ({type(exc).__name__}: {exc})")
        return {}

    _store: dict = {}               # the corpus store, loaded once per process

    def librarian_node(state: CampaignState) -> dict:
        """Credit last round's citations, retrieve candidates for the queries
        the librarian wrote last round, and let it curate the notebook under its
        capacity. A no-op with --skip-retrieve."""
        cfg, pool = state["config"], state["pool"]
        if cfg.get("skip_retrieve"):
            return {}
        nb = state.get("notebook") or litnb.empty()
        round_now = state["round"] + 1
        cap = cfg.get("notebook_size", 16)
        board = leaderboard(pool, problem)
        credited = litnb.credit(nb, pool, board, state["round"], problem,
                                cfg["exemplars"])
        if credited:
            print(f"[librarian] credited {', '.join(credited)}")
        bootstrap = not nb["queries"] and not nb["entries"]
        queries = nb["queries"] or [problem.retrieval_query]
        cands: list[dict] = []
        try:
            if "s" not in _store:
                _store["s"] = rag.load_store(problem.corpus_dir)
            cands = litnb.retrieve(_store["s"], nb, queries,
                                   cap if bootstrap else litnb.PER_QUERY)
        except Exception as exc:    # embeddings down: curate what is already there
            print(f"[librarian] retrieval failed ({type(exc).__name__}: {exc})")
        litnb.label_candidates(nb, cands)
        creative, _ = _backends(cfg)
        view = litnb.state_view(problem, board, _ruled_out_view(pool),
                                state.get("meta_insight", ""),
                                state.get("compute_findings", ""),
                                state.get("pivot_note", ""), cfg["exemplars"])
        dec = litnb.review(creative, problem, cfg["task"], nb, cands, view, cap,
                           round_now)
        row = litnb.apply(nb, cands, dec, cap, round_now, problem.retrieval_query)
        print(f"[librarian] round {round_now}: {len(row['notebook'])}/{cap} passages "
              f"(+{len(row['admitted'])} admitted, {len(row['recalled'])} recalled, "
              f"-{len(row['dropped'])} forgotten, {len(row['rejected'])} candidates "
              f"rejected){'' if row['ok'] else ' [call failed: fallback]'}")
        if row["protected_overrides"]:
            print(f"[librarian] kept protected despite the decision: "
                  f"{', '.join(row['protected_overrides'])}")
        print(f"[librarian] next queries: {row['queries_next']}")
        return {"notebook": nb}

    def seed_node(state: CampaignState) -> dict:
        """Round-0 pool from problem.seed_specs. No-op on resume."""
        if state.get("pool"):
            return {}                       # resumed campaign already has a pool
        cfg = state["config"]
        pool, nid = [], state.get("next_id", 0)
        for spec in problem.seed_specs(cfg["constants"]):
            ok, err = problem.probe(spec, cfg["constants"])
            if not ok:
                print(f"[seed] {spec.get('family', '?')} rejected ({err[:70]})")
                continue
            h = make_hypothesis(f"h{nid:04d}", "seed", spec, 0)
            nid += 1
            store_evaluation(h, problem.evaluate(h, cfg["constants"]))
            pool.append(h)
        print(f"[seed] {len(pool)} seed hypotheses evaluated")
        return {"pool": pool, "next_id": nid}

    def generate_node(state: CampaignState) -> dict:
        """LLM generation of new specs; validated before admission. The generator
        sees both the leaders and the retired tail (what is already ruled out,
        with the critic's reason), so a round does not repeat the last one; the
        n parallel slots get differentiated prompts (one slot contradicting a
        pool-wide assumption, the rest on disjoint search behaviours rotating
        with the round), so a round does not repeat itself."""
        cfg, pool = state["config"], state["pool"]
        nid = state["next_id"]
        creative, _ = _backends(cfg)
        exemplars = leaderboard(pool, problem)[: cfg["exemplars"]]
        nb = state.get("notebook")
        in_context = litnb.labels(nb) if nb else []
        specs, failures = generate(
            creative, problem, cfg["task"], litnb.render(nb) if nb else "",
            exemplars, retired(pool), state.get("meta_insight", ""),
            cfg["n_generate"], state.get("compute_findings", ""),
            state.get("pivot_note", ""), state["round"], pool, cite=nb is not None)
        accepted = 0
        for spec in specs:
            cites = spec.pop("literature_used", None)
            ok, err = problem.probe(spec, cfg["constants"])
            if not ok:
                print(f"[generate] rejected ({err[:70]})")
                failures.append(f"probe rejected: {err[:160]}")
                continue
            h = make_hypothesis(f"h{nid:04d}", "generation", spec, state["round"] + 1)
            if nb is not None:      # provenance: what it cited, and what it could see
                h["literature"] = [c for c in dict.fromkeys(cites or []) if c in in_context]
                h["literature_context"] = in_context
            pool.append(h)
            nid += 1
            accepted += 1
        print(f"[generate] {accepted}/{len(specs)} proposals accepted")
        # First node of the round, so a plain assignment RESETS the telemetry;
        # evolve_node merges into it (see the note on barren rounds in
        # supervisor_node for what reads this).
        return {"pool": pool, "next_id": nid, "round_telemetry": {
            "gen_requested": cfg["n_generate"],
            "gen_returned": len(specs),
            "gen_accepted": accepted,
            "gen_failures": failures,
        }}

    def evaluate_node(state: CampaignState) -> dict:
        """Deterministic physics gates + score for new hypotheses."""
        cfg, pool = state["config"], state["pool"]
        pending = [h for h in pool if h["status"] == "active" and h["evaluation"] is None]
        for h in pending:
            ev = problem.evaluate(h, cfg["constants"])
            store_evaluation(h, ev)
            gates = ev.get("gates") or {}
            tag = (f"score={ev['score']:.4g} gates={sum(gates.values())}/{len(gates)} "
                   f"passed={ev['passed']}"
                   if ev.get("ok") else f"FAIL {ev.get('error', '')[:50]}")
            print(f"[evaluate] {h['id']} {h['family']}: {tag}")
        tag_known(pool, problem)    # flag reference-equivalents before evolve picks parents
        return {"pool": pool}

    def reflect_node(state: CampaignState) -> dict:
        """LLM critique of every uncritiqued hypothesis — ADVISORY, not a filter.

        The critique (strengths + weaknesses) is what the next round's generator
        and the evolution agents read (agents._view attaches it to every view of
        a hypothesis); the critic's concern level is recorded on the hypothesis
        but does NOT retire it. What lives is decided by the deterministic score
        (ranking) and the pool cap (proximity), both of which the old keep=false
        veto pre-empted — it fired before `birth_immunity` could protect a
        newborn, and it discarded the best-scoring generated hypothesis in the
        pool in three of the five campaigns that used it."""
        cfg, pool = state["config"], state["pool"]
        _, critique = _backends(cfg)
        # Critiqued as one batch: the critiques are independent of each other,
        # so the round pays one critique latency instead of one per hypothesis.
        targets = [h for h in pool if h["status"] == "active"
                   and h["origin"] == "generation" and not h["critique"]]
        for h, (concern, crit) in zip(
                targets, reflect_batch(critique, problem, cfg["task"], targets)):
            h["critique"] = crit or "(no critique)"
            h["critic_flag"] = concern
            if concern != "none":
                print(f"[reflect] {h['id']} concern={concern}")
        return {"pool": pool}

    def _evolution_parents(state: CampaignState, board: list[dict]) -> list[dict]:
        """Which hypotheses get this round's evolution slots.

        An agent picks k parents from the whole selectable pool (by headroom,
        agents.select_parents); the engine constrains the menu
        (`selectable_parents`) and repairs the answer (`honour_choice`), so the
        top-K by rank is both the ablation arm (--no-parent-choice) and the
        fallback. The call is skipped when the menu is no larger than k — there
        is nothing to choose."""
        cfg, pool = state["config"], state["pool"]
        k = cfg["evolve_k"]
        pickable = selectable_parents(board, problem)
        if not cfg.get("parent_choice", True) or len(pickable) <= k:
            return board[:k]
        creative, _ = _backends(cfg)
        ids, why = select_parents(creative, problem, cfg["task"], pickable, k,
                                  pool, state["round"] + 1,
                                  state.get("pivot_note", ""))
        chosen, usable = honour_choice(board, pickable, ids, k)
        if usable < len(ids):
            print(f"[evolve] selector returned {len(ids) - usable} "
                  f"unusable id(s) — dropped")
        if not usable:
            print("[evolve] no usable parent choice — falling back to the top-K")
        ranks = {h["id"]: i + 1 for i, h in enumerate(board)}
        picked = ", ".join("{} (rank {})".format(h["id"], ranks[h["id"]])
                           for h in chosen)
        print(f"[evolve] parents chosen: {picked}")
        if why:
            print(f"[evolve] selection rationale: {why[:200]}")
        return chosen

    async def evolve_node(state: CampaignState) -> dict:
        """Measure, then mutate K chosen hypotheses; validate, evaluate, admit.

        Each parent gets an agent that first runs the deterministic evaluator on
        candidate variants of it (core.tools) and then emits its moves, so a
        refinement is chosen against measured sensitivities rather than against
        a guess; the k agents run concurrently and their findings become the
        round's measured evidence for meta and the next generation. WHICH k are
        evolved is itself a decision (_evolution_parents): the rank order says
        which hypothesis is best, not which one a move is most likely to
        improve."""
        cfg, pool = state["config"], state["pool"]
        nid = state["next_id"]
        creative, _ = _backends(cfg)
        board = leaderboard(pool, problem)
        parents = _evolution_parents(state, board)
        nb = state.get("notebook")
        literature = litnb.render(nb) if nb else ""
        results = await asyncio.gather(*[
            evolve(creative, problem, cfg["task"], parent,
                   [b for b in board if b["id"] != parent["id"]][:3],
                   board, cfg["constants"], state.get("pivot_note", ""),
                   cfg.get("evolve_calls", 6), cfg.get("evolve_tools", True),
                   literature)
            for parent in parents
        ], return_exceptions=True)

        findings, failures, admitted = [], [], 0
        for parent, result in zip(parents, results):
            if isinstance(result, Exception):   # a flaky agent must not sink the round
                print(f"[evolve] {parent['id']} failed "
                      f"({type(result).__name__}: {result})")
                failures.append(f"{parent['id']}: {type(result).__name__}: {result}"[:200])
                continue
            edits, report = result
            if report:
                findings.append(f"[{parent['id']} {parent['family']}] {report}")
            if edits is None or not edits.edits:
                print(f"[evolve] {parent['id']}: no edits returned")
                failures.append(f"{parent['id']}: no edits returned")
                continue
            # ENGINE-SIDE LOCAL SEARCH over the proposed moves. The agent
            # returns a SET of edits; which of its subsets is actually best is a
            # question an evaluation (milliseconds) answers by enumeration, and
            # the model answers by guessing. It matters because the score is
            # tiered: the moves that close a PN sector pay together and pay
            # nothing apart, so a proposal carrying the right combination plus
            # one harmful move is otherwise scored as the harmful move. A no-op
            # subset is never a candidate — an unchanged spec would score like
            # its parent and be read (by the critic, the ranking and the plateau
            # detector) as "this direction does not help" — but the parent IS the
            # bar, and the search returns nothing when no subset clears it.
            spec, cev, note = best_edit_subset(
                problem, parent, edits.edits, cfg["constants"])
            if note:
                print(f"[evolve] {parent['id']} {note}")
                findings.append(f"[{parent['id']} {parent['family']}] {note}")
            if not spec:
                # A searched-out direction is EVIDENCE, not a failure of the
                # agent: the note above carries it into the next round's measured
                # evidence, and admitting a damaged child instead would spend a
                # pool slot to hide it.
                failures.append(f"{parent['id']}: no subset beat the parent")
                continue
            spec["family"] = f"{parent['family']}+evo"
            spec["rationale"] = edits.rationale
            child = make_hypothesis(f"h{nid:04d}", "evolution", spec,
                                    state["round"] + 1, parent_id=parent["id"])
            if nb is not None:
                child["literature_context"] = litnb.labels(nb)
            nid += 1
            store_evaluation(child, cev)
            pev = parent["evaluation"]
            print(f"[evolve] {parent['id']} -> {child['id']} "
                  f"parent score={pev.get('score', float('nan')):.4g} "
                  f"child score={cev.get('score', float('nan')):.4g}")
            pool.append(child)
            admitted += 1
        tag_known(pool, problem)    # flag reference-equivalent children before rank/proximity
        measured = "\n".join(findings)[:FINDINGS_LIMIT]
        if measured:
            print(f"[evolve] measured evidence: {measured[:160]}")
        return {"pool": pool, "next_id": nid, "compute_findings": measured,
                "round_telemetry": {**(state.get("round_telemetry") or {}),
                                    "evo_parents": len(parents),
                                    "evo_admitted": admitted,
                                    "evo_failures": failures}}

    def rank_node(state: CampaignState) -> dict:
        """Rank by the deterministic score (ground truth); snapshot the running champion."""
        board = leaderboard(state["pool"], problem)
        return {"champion": (board[0] if board else None)}

    def proximity_node(state: CampaignState) -> dict:
        """Prune reparametrisation-duplicates and cap the pool to its top-K,
        reserving the overflow slots of the last proximity.BIRTH_IMMUNITY rounds for
        newborn hypotheses (a structurally new bet must survive long enough to
        be evolved, and a pivot is asked for "even at a temporary score cost").

        Sits directly after `evaluate`, so the reflect and evolve LLM calls are
        never spent on a hypothesis already known to be a reparametrisation.
        It needs the evaluation in hand — a fingerprint may be derived from it
        (spinchain reads the class label) and the top-K cap orders on the score —
        so it must never be moved ahead of `evaluate`. The evolution children
        are born after this pass and are deduplicated by the next round's,
        once their own evaluations exist.
        """
        cfg, pool = state["config"], state["pool"]
        pruned = deduplicate(pool, problem, cfg["pool_size"],
                             round_now=state["round"] + 1)
        print(f"[proximity] pruned {pruned}; active={len(active(pool))}")
        return {"pool": pool}

    def meta_node(state: CampaignState) -> dict:
        """Cross-cutting synthesis -> a sharper prior for the next generation round."""
        cfg, pool = state["config"], state["pool"]
        creative, _ = _backends(cfg)
        insight = meta_review(creative, problem, cfg["task"],
                              leaderboard(pool, problem)[: cfg["pool_size"]],
                              state.get("compute_findings", ""))
        if insight:
            print(f"[meta] {insight[:120]}")
        return {"meta_insight": insight}

    def supervisor_node(state: CampaignState) -> dict:
        """Checkpoint the round; terminate on a non-seed discovery, an exhausted
        budget, or a dead backend. A discovery must be genuinely NEW work: a
        passing non-seed hypothesis that is not a reparametrisation of a seed.

        Also the deterministic PLATEAU DETECTOR: if the champion's (gates
        missed, score) has not improved for PLATEAU_PATIENCE rounds, a pivot
        note is raised — the generate/evolve/compute prompts then demand a
        structurally disjoint bet instead of another prefactor nudge. The note
        clears itself the round progress resumes; detection is code, only the
        pivot DIRECTION is left to the agents.

        BARREN ROUNDS. A round that admitted no hypothesis at all is not
        evidence about the physics — it is evidence about the backend — and the
        two must not be confused: counted as ordinary rounds, a dead endpoint
        exhausts the budget and makes the plateau detector order a pivot away
        from a family that was still improving. So a barren round does not
        advance the score history or the plateau detector, does not consume the
        round budget, and halts the campaign outright once BARREN_PATIENCE of
        them arrive back to back. Better to stop and be restarted than to spend
        a paid model's budget talking to a dead endpoint."""
        cfg, pool = state["config"], state["pool"]
        rnd = state["round"] + 1
        board = leaderboard(pool, problem)

        tel = dict(state.get("round_telemetry") or {})
        admitted = tel.get("gen_accepted", 0) + tel.get("evo_admitted", 0)
        barren = admitted == 0
        tel["admitted"] = admitted
        tel["barren"] = barren
        tokens, tok_delta = _round_tokens(state)
        tel["tokens"] = tok_delta
        # A barren round that still burned tokens is the expensive failure: the
        # backend answered, was paid for, and produced nothing admissible. Say so
        # here rather than leaving it to be reconstructed from the checkpoints.
        print(f"[supervisor] tokens this round: {tok_delta['total_tokens']:,} "
              f"({tok_delta['input_tokens']:,} in / "
              f"{tok_delta['output_tokens']:,} out); "
              f"campaign {tokens['total_tokens']:,}")
        barren_rounds = state.get("barren_rounds", 0) + (1 if barren else 0)
        barren_streak = (state.get("barren_streak", 0) + 1) if barren else 0
        if barren:
            why = (tel.get("gen_failures") or []) + (tel.get("evo_failures") or [])
            print(f"[supervisor] BARREN round {rnd}: no hypothesis admitted "
                  f"({barren_streak} in a row). Reasons: "
                  f"{'; '.join(why[:4]) or 'none recorded'}")

        patience = PLATEAU_PATIENCE
        tev = (board[0].get("evaluation") if board else None) or {}
        missed = sum(1 for ok in (tev.get("gates") or {}).values() if not ok)
        # The champion's own ranking key, tier slot dropped: progress is measured
        # on exactly what the pool is ordered by (see improved), never on a
        # separate gate tally that can disagree with it.
        cur = (list(match_key(board[0], problem)[1:]) if board
               else [len(tev.get("gates") or {}), float("inf"), 0])

        def _better(a: list, b: list) -> bool:
            return improved(a, b, PLATEAU_ATOL)

        history = list(state.get("score_history") or [])
        pivot_note = state.get("pivot_note", "")
        last_pivot = state.get("last_pivot_round", 0)
        # A barren round is skipped entirely: it appends no history point (so it
        # cannot age the champion into a plateau) and triggers no pivot.
        if not barren:
            if history and _better(cur, history[-1]):
                pivot_note = ""                 # progress resumed
            history.append(cur)
            if (not pivot_note and len(history) > patience
                    and rnd - last_pivot > patience
                    and not _better(cur, history[-patience - 1])):
                leaders = ", ".join(dict.fromkeys(
                    h.get("family", "?") for h in board[: cfg["exemplars"]]))
                pivot_note = (
                    f"PLATEAU (deterministic detector): no champion improvement for "
                    f"{patience} rounds (score {cur[1]:.4g}, {missed} gates missed). "
                    f"The leading families ({leaders}) are an exhausted basin — do "
                    "NOT propose or evolve variants of their closure structure or "
                    "nudge their prefactors; bet on a structurally DISJOINT "
                    "mechanism (different source couplings, kernels, or operator/"
                    "monomial set), even at a temporary score cost."
                )
                last_pivot = rnd
                print(f"[supervisor] PIVOT: plateau of {patience} rounds at "
                      f"score {cur[1]:.4g} ({missed} gates missed)")

        save_round(Path(cfg["campaign_dir"]), {
            "round": rnd,
            "next_id": state["next_id"],
            "meta_insight": state.get("meta_insight", ""),
            "compute_findings": state.get("compute_findings", ""),
            "score_history": history,
            "pivot_note": pivot_note,
            "last_pivot_round": last_pivot,
            "telemetry": tel,
            "barren_rounds": barren_rounds,
            "barren_streak": barren_streak,
            "tokens": tokens,
            "champion": state.get("champion"),
            "notebook": state.get("notebook"),
            "config": cfg,
            "pool": pool,
        })
        seeds = [h for h in pool if h["origin"] == "seed"]
        discovery = next(
            (h for h in board
             if h["origin"] != "seed"
             and problem.is_discovery(h)
             and not matches_any(h, seeds, problem)),
            None,
        )
        # Barren rounds are retried for free (they bought nothing, so they cost
        # no budget), but the retries are bounded twice over: consecutively by
        # BARREN_PATIENCE, and in total by rnd — otherwise a backend that fails
        # every other round would loop until the recursion limit.
        stalled = barren_streak >= BARREN_PATIENCE
        productive = rnd - barren_rounds
        done = (discovery is not None or stalled
                or productive >= cfg["max_rounds"] or rnd >= 2 * cfg["max_rounds"])
        reason = (problem.discovery_note() if discovery
                  else f"stalled: {barren_streak} consecutive rounds admitted no "
                       "hypothesis — check the LLM backend (key, quota, model id) "
                       "and resume with --resume" if stalled
                  else "budget" if done else "")
        top = board[0] if board else None
        note = problem.champion_note(top) if top else ""
        print(f"[supervisor] round {rnd} ({productive}/{cfg['max_rounds']} productive): "
              f"champion={top['family'] if top else None} "
              f"score={(top.get('evaluation') or {}).get('score') if top else None}"
              f"{'; ' + note if note else ''}; "
              f"terminate={done} ({reason})")
        return {"round": rnd, "terminate": done, "terminate_reason": reason,
                "score_history": history, "pivot_note": pivot_note,
                "last_pivot_round": last_pivot, "tokens": tokens,
                "barren_rounds": barren_rounds, "barren_streak": barren_streak}

    def route_after_supervisor(state: CampaignState):
        return END if state.get("terminate") else "librarian"

    g = StateGraph(CampaignState)
    for name, fn in [
        ("retrieve", retrieve_node), ("seed", seed_node),
        ("librarian", librarian_node), ("generate", generate_node),
        ("evaluate", evaluate_node), ("proximity", proximity_node),
        ("reflect", reflect_node), ("evolve", evolve_node),
        ("rank", rank_node), ("meta", meta_node),
        ("supervisor", supervisor_node),
    ]:
        g.add_node(name, fn)
    g.add_edge(START, "retrieve")
    for a, b in [("retrieve", "seed"), ("seed", "librarian"),
                 ("librarian", "generate"), ("generate", "evaluate"), ("evaluate", "proximity"),
                 ("proximity", "reflect"), ("reflect", "evolve"),
                 ("evolve", "rank"), ("rank", "meta"),
                 ("meta", "supervisor")]:
        g.add_edge(a, b)
    g.add_conditional_edges("supervisor", route_after_supervisor, ["librarian", END])
    return g.compile()


def run(problem: Problem, config: dict) -> CampaignState:
    """Run the orchestrator graph for a Problem, optionally resuming a campaign."""
    os.makedirs("output", exist_ok=True)
    app = build_graph(problem)

    initial: CampaignState = {
        "pool": [], "round": 0, "next_id": 0, "meta_insight": "",
        "compute_findings": "", "notebook": None, "champion": None,
        "score_history": [], "pivot_note": "", "last_pivot_round": 0,
        "round_telemetry": {}, "barren_rounds": 0, "barren_streak": 0,
        "tokens_offset": {}, "tokens": {},
        "terminate": False, "terminate_reason": "", "config": config,
    }
    if config.get("resume"):
        config["campaign_dir"] = config["resume"]
        ckpt = load_latest_round(Path(config["resume"]))
        if ckpt:
            initial.update({
                "pool": ckpt["pool"], "round": ckpt["round"],
                "next_id": ckpt.get("next_id", len(ckpt["pool"])),
                "meta_insight": ckpt.get("meta_insight", ""),
                "compute_findings": ckpt.get("compute_findings", ""),
                "score_history": ckpt.get("score_history", []),
                "pivot_note": ckpt.get("pivot_note", ""),
                "last_pivot_round": ckpt.get("last_pivot_round", 0),
                # A resume after a stall must not inherit the streak that caused
                # it — the point of resuming is that the backend was fixed.
                "barren_rounds": ckpt.get("barren_rounds", 0),
                "barren_streak": 0,
                "champion": ckpt.get("champion"),
                "notebook": ckpt.get("notebook"),
                # Tokens already spent on this campaign, in a process whose
                # accumulator is gone. Carried as the offset so the campaign
                # total keeps counting from where the checkpoint left it.
                "tokens_offset": (ckpt.get("tokens") or {}).get("by_model", {}),
                "tokens": {f: (ckpt.get("tokens") or {}).get(f, 0)
                           for f in _TOKEN_FIELDS},
            })
            print(f"[resume] from round {ckpt['round']} ({len(ckpt['pool'])} hypotheses)")
    else:
        # run.py may already have made the directory (the init node writes
        # init_plan.json there); only create one when it has not. Not
        # setdefault: its argument would mkdir a second, empty directory.
        if not config.get("campaign_dir"):
            config["campaign_dir"] = str(
                campaign_dir("output", problem.name, campaign_stamp()))

    try:
        png = app.get_graph().draw_png()
        Path(f"output/{problem.name}_graph.png").write_bytes(png)
    except Exception:       # pygraphviz is optional
        print("[graph] PNG not written (pygraphviz not available)")

    # Barren rounds do not consume the round budget, so the graph may run up to
    # 2 * max_rounds supersteps' worth of rounds (the hard cap in supervisor_node),
    # at 9 nodes per round (librarian .. supervisor).
    recursion_limit = 20 * config["max_rounds"] + 25
    return asyncio.run(app.ainvoke(
        initial,
        config={"recursion_limit": recursion_limit,
                "run_name": f"{problem.name}_co_scientist"},
    ))


def write_report(problem: Problem, final: CampaignState) -> None:
    """Write a human-readable summary to output/<problem>_result_<stamp>.txt."""
    cfg = final["config"]
    board = leaderboard(final["pool"], problem)
    stamp = datetime.now().strftime("%Y-%m-%d_%H:%M:%S")
    path = f"output/{problem.name}_result_{stamp}.txt"
    with open(path, "w") as f:
        f.write(f"Task: {cfg['task']}\n")
        f.write(f"Backend: {cfg['provider']} (creative={cfg.get('creative_model')}, "
                f"critique={cfg.get('critique_model')}, "
                f"reasoning={cfg.get('reasoning_effort') or 'off'}, "
                f"upstream={cfg.get('provider_pin') or 'unpinned'})\n")
        if cfg.get("init"):
            # Prompt notes change what the agents are told: a configured campaign
            # is not comparable with a default one, so the report says how it
            # differs.
            from .init_agent import describe
            f.write(f"Configured from {cfg['init'].get('config_file', '(plan)')}:\n  "
                    + describe(cfg["init"]).replace("\n", "\n  ") + "\n")
        barren = final.get("barren_rounds", 0)
        f.write(f"Rounds: {final['round']} "
                f"({final['round'] - barren} productive, {barren} barren) "
                f"terminate_reason: {final.get('terminate_reason')}\n")
        # What the campaign cost, per model and per productive round — the
        # denominator a model comparison is reported against.
        tokens = final.get("tokens") or {}
        if tokens:
            productive = max(final["round"] - barren, 1)
            f.write(f"Tokens: {tokens.get('total_tokens', 0):,} total "
                    f"({tokens.get('input_tokens', 0):,} in / "
                    f"{tokens.get('output_tokens', 0):,} out), "
                    f"{tokens.get('total_tokens', 0) // productive:,} per "
                    f"productive round\n")
            for model, counts in (tokens.get("by_model") or {}).items():
                f.write(f"  {model}: {counts.get('total_tokens', 0):,} "
                        f"({counts.get('input_tokens', 0):,} in / "
                        f"{counts.get('output_tokens', 0):,} out)\n")
        f.write(f"Active hypotheses: {len(board)}\n\n")
        for i, h in enumerate(board[:10], 1):
            f.write(f"[#{i:02d}] {problem.board_line(h)}\n")
        champ = board[0] if board else None
        if champ:
            ev = champ.get("evaluation") or {}
            f.write(f"\nChampion: {champ['family']} ({champ['origin']})\n")
            f.write(f"Rationale: {champ.get('rationale')}\n")
            f.write(problem.report_champion(champ) + "\n")
            if ev.get("passed"):
                f.write(f"\nNOTE: {problem.discovery_note()}\n")
    print(f"Done — see {path}")
