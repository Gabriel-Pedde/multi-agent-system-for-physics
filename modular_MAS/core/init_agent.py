"""
Initialization agent: turn a researcher's free-form CONFIGURATION.md into a
validated campaign configuration, before the tournament graph is built.

It runs BEFORE the graph, not as a node inside it, because what it decides
shapes the graph itself: which Problem plugin the nodes close over, and
max_rounds, which sets the recursion limit the graph is compiled against.

Division of labour — the same as in the rest of the engine:

  * the LLM only TRANSLATES prose into a structured CampaignPlan. It is shown a
    catalogue generated from the code (registered problems, their seed families,
    their literature queries, and every CLI knob with its help text), so the
    menu cannot drift out of sync with what the engine actually accepts;
  * two plans are sampled and must agree (a third breaks a tie), because an
    omitted request leaves a plan that is still valid;
  * `resolve` VALIDATES the plan deterministically: the problem must be
    registered, seed families must exist, every knob value is converted by the
    very argparse action that the CLI uses. Errors are fed back to the LLM for a
    bounded number of repair attempts; whatever cannot be expressed is reported,
    never silently dropped.

The resolved plan is JSON (config["init"]), so it lands in every round
checkpoint: a campaign can be replayed without the LLM (--plan) and a --resume
re-applies the same prompt and seed patch.
"""

from __future__ import annotations

import argparse
import json
import re

from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field, field_validator, model_validator

from .llm import Backend
from .problem import Problem

# Argparse dests the configuration file may NOT set: identity/plumbing of the
# init stage itself, and --resume (a resume target is an operator decision about
# files on disk, not a research configuration).
NOT_CONFIGURABLE = {"help", "problem", "resume", "config", "plan", "init_only"}

# Prompt surfaces a researcher note can be appended to. `task` is the statement
# every agent sees; `primer` is the system prompt of every call; the rest are
# the per-role guidance strings of core.problem.Problem.
PROMPT_TARGETS = ("task", "primer", "generate", "reflect", "evolve", "meta", "compute")
_GUIDANCE_ATTR = {"primer": "system_primer", "generate": "generate_guidance",
                  "reflect": "reflect_guidance", "evolve": "evolve_guidance",
                  "meta": "meta_guidance", "compute": "compute_guidance"}
NOTE_HEADER = "RESEARCHER DIRECTIVE (from the campaign configuration):"

MAX_ATTEMPTS = 3


# ── Structured output ─────────────────────────────────────────────────────────
# Every field is REQUIRED (no Field(default=...)): a defaulted field drops out of
# the tool schema's `required` list and the model then never fills it.

class Setting(BaseModel):
    name: str = Field(description="a knob name exactly as listed in the catalogue, e.g. 'max_rounds'")
    # Not just str: models emit `2` and `true` as JSON scalars however the field
    # is described (gpt-oss-120b did on every attempt), and a parse failure there
    # throws away the whole plan. _convert re-types it through argparse anyway.
    value: str | int | float | bool = Field(description="its value; true/false for on/off switches")

    @model_validator(mode="before")
    @classmethod
    def _pair(cls, data):
        # gpt-oss-120b also sends a setting as ["max_rounds", 1]: unambiguous,
        # so accepted rather than spending a repair attempt on it.
        if isinstance(data, (list, tuple)) and len(data) == 2:
            return {"name": data[0], "value": data[1]}
        # ... as "max_rounds=1" ...
        if isinstance(data, str) and "=" in data:
            k, v = data.split("=", 1)
            return {"name": k.strip(), "value": v.strip()}
        # ... and as {"max_rounds": 1}.
        if isinstance(data, dict) and len(data) == 1 and "name" not in data:
            (k, v), = data.items()
            return {"name": k, "value": v}
        return data


class CampaignPlan(BaseModel):
    problem: str = Field(description="the registered problem name chosen by the researcher")
    settings: list[Setting] = Field(description="knobs the file asks to change; [] if none")
    seeds_include: list[str] = Field(description="seed families to KEEP, if the file restricts them to a list; [] = keep all")
    seeds_exclude: list[str] = Field(description="seed families to DROP; [] if none")
    @model_validator(mode="before")
    @classmethod
    def _omitted(cls, data):
        # Fields stay REQUIRED in the tool schema (so the model is asked for all
        # of them), but gpt-oss-120b still drops the empty ones from its answer;
        # an omitted field means exactly its empty value, so fill it in.
        if isinstance(data, dict):
            for name, field in cls.model_fields.items():
                if name not in data:
                    data[name] = [] if "list" in str(field.annotation) else ""
        return data

    @field_validator("settings", mode="before")
    @classmethod
    def _mapping(cls, v):
        return [{"name": k, "value": x} for k, x in v.items()] if isinstance(v, dict) else v

    custom_seeds: list[str] = Field(description="every NEW starting hypothesis the researcher describes, one string each, copied VERBATIM with its formulas; [] if none")
    download_topics: list[str] = Field(description="arXiv search topics requested by the file; [] = keep the problem's defaults")
    # A plain str, checked in resolve(): models send '' here when there are no
    # topics, and a Literal turned that into a schema failure of the WHOLE plan.
    topics_mode: str = Field(
        description="'replace' the problem's default topics with download_topics, or 'extend' them")
    retrieval_query: str = Field(description="RAG retrieval query requested by the file; '' = keep the problem's default")
    # One flat string per prompt target, not a list of {target, text} objects:
    # gpt-oss-120b re-invented that item shape on 3/3 attempts ({'generate': ..},
    # {'content': ..}), and a flat required string is the shape models fill.
    note_task: str = Field(description="instruction to append to the task statement every agent sees, VERBATIM from the file; '' if none")
    note_primer: str = Field(description="instruction to append to the system prompt of every agent, VERBATIM; '' if none")
    note_generate: str = Field(description="instruction for the generation agent (proposes new hypotheses), VERBATIM; '' if none")
    note_reflect: str = Field(description="instruction for the reflection critic (critiques hypotheses), VERBATIM; '' if none")
    note_evolve: str = Field(description="instruction for the evolution agent (edits the best hypotheses), VERBATIM; '' if none")
    note_meta: str = Field(description="instruction for the meta-reviewer (summarises each round), VERBATIM; '' if none")
    note_compute: str = Field(description="instruction about the evolution agent's evaluator tools, VERBATIM; '' if none")
    unmapped: list[str] = Field(description="every request in the file that NONE of the fields above can express; [] if none")
    summary: str = Field(description="two or three sentences: the campaign the researcher asked for")


# ── Catalogue (what the LLM may choose from) ──────────────────────────────────

def configurable_actions(parser: argparse.ArgumentParser) -> dict[str, argparse.Action]:
    return {a.dest: a for a in parser._actions if a.dest not in NOT_CONFIGURABLE}


def _first_sentence(text: str, limit: int = 160) -> str:
    text = " ".join((text or "").split())
    m = re.match(r"(.+?[.!?])(\s|$)", text)
    return (m.group(1) if m else text)[:limit]


def catalogue(problems: dict[str, Problem], parser: argparse.ArgumentParser) -> str:
    lines = ["REGISTERED PROBLEMS"]
    for name, pr in problems.items():
        lines.append(f"\n* {name} — {' '.join((pr.retriever_mission or '').split())}")
        lines.append("  seed families:")
        for s in pr.seed_specs(pr.default_constants()):
            lines.append(f"    - {s['family']}: {_first_sentence(s.get('rationale', ''))}")
        lines.append("  default arXiv topics:")
        lines.extend(f"    - {t}" for t in pr.download_topics)
        lines.append(f"  default retrieval query: {' '.join(pr.retrieval_query.split())}")
        if "tol" in pr.default_constants():
            lines.append(f"  default tol: {pr.default_constants()['tol']}")
    lines.append("\nKNOBS (name, kind, default, meaning)")
    for dest, a in configurable_actions(parser).items():
        if isinstance(a, argparse._StoreTrueAction):
            kind = "switch true/false"
        elif a.choices:
            kind = "one of " + "/".join(map(str, a.choices))
        else:
            kind = getattr(a.type, "__name__", "str")
        helptext = " ".join((a.help or "").split()).replace("%(default)s", str(a.default))
        lines.append(f"- {dest} [{kind}, default {a.default}]: {helptext[:300]}")
    return "\n".join(lines)


SYSTEM = (
    "You are the initialization agent of a multi-agent scientific search engine. "
    "A researcher wrote a configuration file in free prose. Your only job is to "
    "translate it faithfully into the structured campaign plan, using ONLY the "
    "problems, seed families, knobs and prompt targets in the catalogue. Never "
    "invent a setting the researcher did not ask for; leave everything else at its "
    "default by not mentioning it. Copy prompt instructions verbatim. Anything the "
    "researcher asks for that the catalogue cannot express goes in `unmapped` — do "
    "not approximate it with a different knob."
)


def _prompt(cat: str, md: str, errors: list[str]) -> str:
    out = (f"CATALOGUE\n=========\n{cat}\n\n"
           f"CONFIGURATION FILE\n==================\n{md}\n")
    if errors:
        out += ("\nYour previous plan was REJECTED by the validator. Fix exactly these "
                "problems and return the whole plan again:\n"
                + "\n".join(f"- {e}" for e in errors))
    return out


# ── Deterministic validation ──────────────────────────────────────────────────

def _convert(action: argparse.Action, raw):
    raw = str(raw).lower() if isinstance(raw, bool) else str(raw)
    if isinstance(action, argparse._StoreTrueAction):
        v = raw.strip().lower()
        if v in ("true", "yes", "on", "1"):
            return True
        if v in ("false", "no", "off", "0"):
            return False
        raise ValueError(f"expected true/false, got {raw!r}")
    if raw.strip().lower() in ("none", "null") and action.default is None:
        return None
    value = action.type(raw) if action.type else raw
    if action.choices and value not in action.choices:
        raise ValueError(f"must be one of {list(action.choices)}, got {raw!r}")
    return value


def _norm(s: str) -> str:
    return " ".join(s.split()).lower()


def resolve(plan: CampaignPlan, problems: dict[str, Problem],
            parser: argparse.ArgumentParser, md: str) -> tuple[dict, list[str], list[str]]:
    """plan -> (resolved JSON plan, errors, warnings). Errors block the campaign;
    warnings are printed and recorded."""
    errors, warnings = [], []
    if plan.problem not in problems:
        return {}, [f"problem {plan.problem!r} is not registered "
                    f"(choose from {sorted(problems)})"], []
    pr = problems[plan.problem]
    actions = configurable_actions(parser)

    settings = {}
    for s in plan.settings:
        name = s.name.strip().lstrip("-").replace("-", "_")
        if name not in actions:
            errors.append(f"setting {s.name!r} is not a knob in the catalogue "
                          f"(move it to `unmapped` if no knob expresses it)")
            continue
        if name == "tol" and "tol" not in pr.default_constants():
            # Moved here, not bounced back: gpt-oss-120b kept re-sending it on
            # every repair attempt, and the move is fully determined anyway.
            plan.unmapped.append(f"tol={s.value} (problem {plan.problem!r} has no "
                                 "single tol; its tolerances are per-gate constants)")
            continue
        try:
            settings[name] = _convert(actions[name], s.value)
        except (ValueError, TypeError) as exc:
            errors.append(f"setting {name}={s.value!r}: {exc}")

    families = [s["family"] for s in pr.seed_specs(pr.default_constants())]
    for f in plan.seeds_include + plan.seeds_exclude:
        if f not in families:
            errors.append(f"seed family {f!r} does not exist in problem "
                          f"{plan.problem!r} (families: {families})")
    keep = [f for f in (plan.seeds_include or families) if f not in plan.seeds_exclude]

    notes = {}
    for target in PROMPT_TARGETS:
        text = getattr(plan, f"note_{target}").strip()
        if not text:
            continue
        if _norm(text) not in _norm(md):
            warnings.append(f"prompt note for {target!r} is not verbatim from the "
                            f"file (paraphrased by the init agent): {text[:100]!r}")
        notes[target] = [text]

    topics = [t.strip() for t in plan.download_topics if t.strip()]
    mode = plan.topics_mode.strip().lower()
    if topics and mode not in ("replace", "extend"):
        errors.append(f"topics_mode must be 'replace' or 'extend', got {plan.topics_mode!r}")
    if topics and mode == "extend":
        topics = list(pr.download_topics) + topics
    for u in plan.unmapped:
        warnings.append(f"not applied (no matching configuration): {u}")

    resolved = {
        "problem": plan.problem,
        "settings": settings,
        "patch": {
            "seeds": keep if keep != families else None,
            "download_topics": topics or None,
            "retrieval_query": plan.retrieval_query.strip() or None,
            "prompt_notes": notes,
        },
        "unmapped": list(plan.unmapped),
        "summary": plan.summary,
    }
    return resolved, errors, warnings


# ── The agent ─────────────────────────────────────────────────────────────────

def _plan_from_content(raw) -> CampaignPlan | None:
    """The plan written as JSON in the message text instead of a tool call — a
    shape gpt-oss-120b produces — is still the plan."""
    text = str(getattr(raw, "content", "") or "")
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return CampaignPlan.model_validate(json.loads(m.group(0)))
    except ValueError:
        return None


def _sample_plan(chain, backend: Backend, cat: str, md: str, problems: dict[str, Problem],
                 parser: argparse.ArgumentParser):
    """One validated plan: LLM translate -> validate -> (repair)*.
    Returns (plan, resolved, warnings); RuntimeError after MAX_ATTEMPTS."""
    errors: list[str] = []
    for attempt in range(1, MAX_ATTEMPTS + 1):
        out = chain.invoke([backend.system(SYSTEM), HumanMessage(_prompt(cat, md, errors))])
        plan = out.get("parsed") or _plan_from_content(out.get("raw"))
        if plan is None:
            why = str(out.get("parsing_error") or "no tool call was made")
            errors = [f"the plan did not match the CampaignPlan schema: {why[:1500]}"]
            print(f"[init] attempt {attempt}: no valid plan ({why.splitlines()[0][:120]})")
            continue
        resolved, errors, warnings = resolve(plan, problems, parser, md)
        if not errors:
            return plan, resolved, warnings
        print(f"[init] attempt {attempt}: plan rejected — " + "; ".join(errors))
    raise RuntimeError("init agent produced no valid plan after "
                       f"{MAX_ATTEMPTS} attempts: {errors}")


def _vote_key(plan: CampaignPlan, resolved: dict) -> str:
    """What two samples must agree on: everything that changes the campaign.
    The summary and the unmapped wording are prose, and a seed description is
    compared by count — the models quote and trim it differently."""
    def norm(x):
        if isinstance(x, str):
            return _norm(x)
        if isinstance(x, list):
            return [norm(v) for v in x]
        if isinstance(x, dict):
            return {k: norm(v) for k, v in x.items()}
        return x
    return json.dumps({"problem": resolved["problem"], "settings": resolved["settings"],
                       "patch": norm(resolved["patch"]),
                       "custom_seeds": len([d for d in plan.custom_seeds if d.strip()])},
                      sort_keys=True)


def plan_campaign(backend: Backend, md: str, problems: dict[str, Problem],
                  parser: argparse.ArgumentParser) -> tuple[dict, list[str]]:
    """Two independent validated samples that must agree, a third to break a
    tie, then the researcher's seeds are translated once on the winner.
    Returns (resolved plan, warnings); RuntimeError when no majority exists.

    The vote exists because the validator cannot see an OMISSION: a plan that
    silently leaves out a request is still a valid plan. Measured on
    gpt-oss-120b: 1 of ~9 translations of CONFIGURATION.md dropped "skip the
    arXiv retrieval" while every field it did fill was correct. Omissions are
    sampling noise, so two samples rarely drop the same request."""
    cat = catalogue(problems, parser)
    # Raw function-calling rather than backend.structured: its _diagnose prints
    # the schema-validation error and returns None, and the error is exactly
    # what the repair attempt has to be shown.
    chain = backend.chat.with_structured_output(
        CampaignPlan, method="function_calling", include_raw=True)
    samples, keys = [], []
    for _ in range(3):
        samples.append(_sample_plan(chain, backend, cat, md, problems, parser))
        keys.append(_vote_key(samples[-1][0], samples[-1][1]))
        winner = next((k for k in keys if keys.count(k) >= 2), None)
        if winner:
            break
        if len(keys) == 2:
            print("[init] the two plan samples disagree — drawing a third")
    if winner is None:
        diff = sorted({f for f in json.loads(keys[0])
                       if len({json.dumps(json.loads(k)[f], sort_keys=True) for k in keys}) > 1})
        raise RuntimeError("init agent gave three different plans (they differ in "
                           f"{diff}); the configuration is probably ambiguous there — "
                           "rewrite it, and check the result with --init-only")
    plan, resolved, warnings = samples[keys.index(winner)]
    pr = problems[plan.problem]
    constants = pr.default_constants()
    if resolved["settings"].get("tol") is not None:
        constants["tol"] = resolved["settings"]["tol"]
    seeds, seed_warnings = translate_seeds(backend, pr, plan.custom_seeds, constants)
    resolved["patch"]["custom_seeds"] = seeds
    warnings += seed_warnings
    if resolved["patch"]["seeds"] == [] and not seeds:
        warnings.append("every seed is excluded: round 0 starts from an empty pool")
    resolved["raw_plan"] = plan.model_dump()
    resolved["plan_samples"] = len(samples)
    return resolved, warnings


# ── Researcher seeds ──────────────────────────────────────────────────────────

def _seed_prompt(problem: Problem, constants: dict, description: str) -> str:
    return (f"{problem.task(constants)}\n\n"
            "A researcher described the following STARTING HYPOTHESIS (a seed for the "
            "pool). Write it as a proposal in the required format, as FAITHFULLY as the "
            "format allows: do not improve, extend or correct it — a seed is the "
            "researcher's bet, and the tournament will judge it. Use the family label "
            "the researcher gives, or a short descriptive one.\n\n"
            f"SEED DESCRIPTION:\n{description}")


def translate_seeds(backend: Backend, problem: Problem, descriptions: list[str],
                    constants: dict) -> tuple[list[dict], list[str]]:
    """Each prose seed -> ONE structured call on the problem's own proposal schema
    -> spec_from_proposal -> probe. A seed failing any step is dropped and
    reported; one attempt only, so a malformed seed cannot stall the campaign.

    Returned specs are plain JSON, so a replayed plan (--plan, --resume) adds
    exactly the same seeds without calling the LLM again."""
    chain = backend.structured(problem.proposal_model)
    builtin = {s["family"] for s in problem.seed_specs(constants)}
    seeds, warnings = [], []
    for desc in (d.strip() for d in descriptions):
        if not desc:
            continue
        label = " ".join(desc.split())[:80]
        try:
            proposal = chain.invoke([backend.system(problem.system_primer),
                                     HumanMessage(_seed_prompt(problem, constants, desc))])
            spec = problem.spec_from_proposal(proposal) if proposal is not None else None
            why = ("no valid proposal returned" if proposal is None else
                   f"nothing survived parsing: {' '.join(str(proposal.model_dump()).split())[:200]}")
        except Exception as exc:          # a malformed seed is dropped, never fatal
            spec, why = None, f"{type(exc).__name__}: {exc}"[:200]
        if spec is None:
            warnings.append(f"custom seed DROPPED ({why}): {label!r}")
            continue
        ok, err = problem.probe(spec, constants)
        if not ok:
            warnings.append(f"custom seed DROPPED (probe failed: {err[:100]}): {label!r}")
            continue
        # A name shared with a built-in seed would inherit its identity — e.g.
        # be demoted as a reference yardstick by problem.is_reference.
        taken = builtin | {s["family"] for s in seeds}
        while spec["family"] in taken:
            spec["family"] += "_custom"
        spec["description"] = desc
        seeds.append(spec)
        print(f"[init] custom seed accepted: {spec['family']}")
    return seeds, warnings


# ── Applying the plan ─────────────────────────────────────────────────────────

def apply_patch(problem: Problem, patch: dict) -> None:
    """Shadow the Problem's LLM-facing surface on THIS instance (class attributes
    and the plugin's code are untouched)."""
    keep = set(patch["seeds"]) if patch.get("seeds") is not None else None
    custom = patch.get("custom_seeds") or []
    if keep is not None or custom:
        orig = problem.seed_specs
        problem.seed_specs = lambda c: (
            [s for s in orig(c) if keep is None or s["family"] in keep]
            + [{k: v for k, v in s.items() if k != "description"} for s in custom])
    if patch.get("download_topics"):
        problem.download_topics = list(patch["download_topics"])
    if patch.get("retrieval_query"):
        problem.retrieval_query = patch["retrieval_query"]
    for target, texts in (patch.get("prompt_notes") or {}).items():
        block = "\n\n" + "\n".join(f"{NOTE_HEADER} {t}" for t in texts)
        if target == "task":
            orig_task = problem.task
            problem.task = lambda c, _o=orig_task, _b=block: _o(c) + _b
        else:
            attr = _GUIDANCE_ATTR[target]
            setattr(problem, attr, getattr(problem, attr) + block)


def describe(resolved: dict) -> str:
    p = resolved["patch"]
    lines = [f"problem: {resolved['problem']}",
             f"summary: {resolved.get('summary', '')}",
             f"settings: {json.dumps(resolved['settings']) if resolved['settings'] else '(defaults)'}",
             f"built-in seeds: {p['seeds'] if p['seeds'] is not None else '(all)'}",
             f"download topics: {p['download_topics'] or '(problem defaults)'}",
             f"retrieval query: {p['retrieval_query'] or '(problem default)'}"]
    for s in p.get("custom_seeds") or []:
        lines.append(f"custom seed {s['family']}: {json.dumps(s['spec'])}")
    for target, texts in (p.get("prompt_notes") or {}).items():
        lines.extend(f"prompt note [{target}]: {t}" for t in texts)
    lines.extend(f"UNMAPPED: {u}" for u in resolved.get("unmapped", []))
    return "\n".join(lines)
