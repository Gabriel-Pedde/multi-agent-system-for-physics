"""
Creative agents (LLM-backed; see llm.Backend for provider plumbing) — generic.

Roles map one-to-one onto Co-Scientist:
  • generate    — propose NEW hypothesis specs (schema: problem.proposal_model),
                  one differentiated prompt per parallel slot
  • reflect     — per-hypothesis physics critique (strengths/weaknesses),
                  advisory: it never discards a hypothesis
  • select_parents — choose which pool members get the evolution slots
  • evolve      — MEASURE candidate moves with the deterministic evaluator
                  (core.tools), then mutate a top hypothesis via structured
                  moves (problem.edits_model)
  • meta_review — synthesise the ranked pool into a prior for the next round

All problem knowledge (system primer, schemas, guidance, prompt views of a
hypothesis) comes from the Problem plugin; this module only owns the prompting
scaffold and the graceful-degradation wrappers, so a flaky model response skips
a proposal / keeps a hypothesis / returns no edits instead of crashing a
multi-day campaign. Correctness is judged by the deterministic evaluator,
never by the LLM — including in `reflect`, whose critique is fuel for the next
round's generation and evolution, not a filter on the pool.
"""

from __future__ import annotations

from langchain.agents import create_agent
from langchain.agents.middleware import (ModelCallLimitMiddleware,
                                         ToolCallLimitMiddleware)
from functools import lru_cache

from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field, create_model

from .llm import Backend
from .problem import Problem
from .tools import build_tools, measurement_trail, verified_findings


class Reflection(BaseModel):
    strengths: str = Field(description="1-2 sentences: what this hypothesis gets right, and which part of it is worth carrying forward")
    weaknesses: str = Field(description="1-2 sentences: what is physically wrong or unearned about it, and the move that would fix it")
    concern: str = Field(description="'none', 'minor' or 'fatal' — how serious the weaknesses are. Advisory: it is recorded, it does not discard the hypothesis")


class MetaInsight(BaseModel):
    insight: str = Field(description="one or two sentences: the pattern in the best hypotheses + a prior for next round")


# ── Prompt views ──────────────────────────────────────────────────────────────
# The Problem plugin owns the physics view of a hypothesis; the engine owns the
# CRITIQUE, which the reflection agent writes and every other agent needs to see.

RULED_OUT_LIMIT = 5      # retired families shown to the generator per round


def _view(problem: Problem, hyp: dict, detail: bool = False) -> dict:
    """A hypothesis as an agent sees it: the problem's view plus the critic's text."""
    view = problem.eval_summary(hyp) if detail else problem.brief(hyp)
    critique = hyp.get("critique")
    return {**view, "critique": critique} if critique else view


def _ruled_out(retired: list[dict], limit: int = RULED_OUT_LIMIT) -> list[dict]:
    """Negative evidence for the generator: the most recently retired families,
    one per family, each with why it was retired and what the critic said."""
    out, seen = [], set()
    for hyp in retired:
        family = hyp.get("family")
        if family in seen:
            continue
        seen.add(family)
        ev = hyp.get("evaluation") or {}
        out.append({"family": family,
                    "retired_because": hyp.get("pruned_by", "(unrecorded)"),
                    "score": ev.get("score"),
                    "critique": hyp.get("critique") or "(none)"})
        if len(out) >= limit:
            break
    return out


CONSENSUS_LIMIT = 6      # shared commitments shown to the consensus-break slot


def _consensus(problem: Problem, pool: list[dict],
               limit: int = CONSENSUS_LIMIT) -> list[tuple[str, int, int]]:
    """The pool's most widely shared structural commitments, as
    (commitment, n_holding, n_pool), most-shared first.

    A commitment held by every active hypothesis is not a result — it is an
    assumption that entered with the seeds and was never contradicted, so no
    evaluation in the pool is evidence about it. The previous campaign froze on
    exactly this: 33 of 44 proposals sourced the one unclosed operator as
    `1*newton*Kd`, all 44 kept |prefactor| <= 2, and fifteen rounds of scores
    said nothing about either, because nothing ever varied them."""
    active = [h for h in pool if h.get("status") == "active"]
    if len(active) < 2:
        return []
    holders: dict[tuple[str, str], set[int]] = {}
    for i, hyp in enumerate(active):
        for subject, statement in problem.commitments(hyp):
            holders.setdefault((subject, statement), set()).add(i)

    # A subject may be described at several granularities (an exact term and the
    # pattern it instantiates). Where two descriptions OF THE SAME SUBJECT are
    # held by exactly the same schemes they are one fact written twice, and
    # printing both halves the brief's information; keep the first, which is the
    # more specific one under the emission order commitments() is required to
    # use. A coarser description survives when strictly more schemes hold it,
    # which is precisely when it says something the specific one does not. The
    # collapse is per-subject: two unrelated choices that happen to be held by
    # the same schemes are two facts, and dropping either would hide one.
    seen: set[tuple[str, frozenset[int]]] = set()
    shared = []
    for (subject, statement), who in holders.items():
        if len(who) < 2 or (subject, frozenset(who)) in seen:
            continue
        seen.add((subject, frozenset(who)))
        shared.append((statement, len(who), len(active)))
    shared.sort(key=lambda t: (-t[1], t[0]))
    return shared[:limit]


def _consensus_brief(shared: list[tuple[str, int, int]]) -> str:
    """The computed slot brief. It reports what the pool agrees on and asks for
    a contradiction; it never says which agreement is the wrong one, because
    that judgement is the thing under search."""
    rows = "\n".join(f"  - {k}/{n} active schemes: {c}" for c, k, n in shared)
    return (
        "CONSENSUS BREAK. Your differentiation is COMPUTED from the current "
        "pool rather than assigned. These are the structural commitments the "
        "pool most widely shares:\n"
        f"{rows}\n"
        "Every one of them is an ASSUMPTION, not a result: no evaluation in "
        "the pool varies it, so no score anyone has seen is evidence for it. "
        "Your proposal must CONTRADICT at least one — pick whichever you judge "
        "least justified, contradict it deliberately (not by a nudge), and name "
        "it in the rationale. The rest of the scheme should stay close enough "
        "to the pool that the contradiction is what the evaluation measures."
    )


def _slot_briefs(problem: Problem, n: int, rnd: int,
                 pool: list[dict] | None = None) -> list[str]:
    """One differentiation brief per parallel generation slot.

    Identical prompts + temperature is a weak diversity mechanism: the n draws
    collapse onto whatever the shared context makes most salient. So slot 1 is
    always CONSENSUS BREAK (computed from the pool: contradict what everything
    currently agrees on) and the remaining slots take DISJOINT axes from
    problem.diversity_axes, each shown the others' assignments. That turns the
    batch into a partition of the hypothesis space instead of n samples of one
    mode. The static assignment rotates with the round, so axes beyond the n-th
    are not starved when n < len(axes).

    Slot 1 is reserved for the computed brief because the static axes cannot
    see the pool: they partition the search a priori and stay fixed while the
    population drifts, so once every hypothesis shares a backbone the axes go
    on subdividing the part of the space that backbone still allows. Only a
    brief derived from the pool can name the frozen part. It degrades to a
    static axis when the pool is too small or declares no commitments."""
    axes = list(problem.diversity_axes)
    shared = _consensus(problem, pool or [])
    if not axes:
        fallback = [
            f"PROPOSER {i + 1} of {n}, drawn in PARALLEL: the other proposers "
            "see this exact context, so the scheme that is the "
            "'obvious' response to it will be proposed several times and "
            "deduplicated down to one. Bet on a mechanism the others are "
            "unlikely to pick."
            for i in range(n)
        ]
        if shared:
            fallback[0] = _consensus_brief(shared)
        return fallback

    n_static = n - 1 if shared else n
    picks = [axes[(rnd * n_static + i) % len(axes)] for i in range(n_static)]
    labels = ([_consensus_brief(shared)] if shared else []) + picks
    briefs = []
    for i, mine in enumerate(labels):
        others = "\n".join(
            f"  - proposer {j + 1}: "
            + ("CONSENSUS BREAK (contradicting a pool-wide assumption)"
               if shared and j == 0 else a)
            for j, a in enumerate(labels) if j != i) or "  (none)"
        head = (mine if shared and i == 0 else
                f"YOUR ASSIGNED SEARCH BEHAVIOUR — the proposal must be an "
                f"instance of it:\n  {mine}")
        briefs.append(
            f"PROPOSER {i + 1} of {n}, drawn in PARALLEL. {head}\n"
            f"The other proposers this round are covering:\n{others}\n"
            "Do NOT return a scheme that another proposer would plausibly "
            "return from their assignment: the round's value is n structurally "
            "disjoint bets, and a collision is deduplicated down to one."
        )
    return briefs


@lru_cache(maxsize=None)
def _citing(model: type[BaseModel]) -> type[BaseModel]:
    """The problem's proposal schema plus a `literature_used` field: the
    proposer names the notebook passages it used, which is what the notebook's
    measured utility is credited on (core.notebook.credit)."""
    return create_model(
        model.__name__, __base__=model,
        literature_used=(list[str], Field(
            default_factory=list,
            description="labels (e.g. L007) of the literature-notebook passages this "
                        "proposal actually builds on; empty if it uses none")))


def generate(backend: Backend, problem: Problem, task: str, context: str,
             exemplars: list[dict], retired: list[dict], meta_insight: str,
             n: int, compute_findings: str = "", pivot_note: str = "",
             rnd: int = 0, pool: list[dict] | None = None, cite: bool = False
             ) -> tuple[list[dict], list[str]]:
    """Propose n NEW specs as ONE PARALLEL batch of structured calls.

    Each proposal is an independent flat call, so the n calls fan out
    concurrently via Runnable.batch — a round pays a single generation latency,
    not n. The prompts share their context but DIFFER by slot (_slot_briefs):
    each slot explores a disjoint mechanism, so diversity is a constraint on
    the batch rather than a hope about temperature. Failures degrade per-item.

    `retired` is the pool's pruned tail: without it every round re-proposes the
    families the previous round already ruled out. `pool` is the full
    population, from which the consensus-break slot's brief is computed.

    Returns (specs, failures). The failures are RETURNED, not just printed,
    because the supervisor has to be able to tell "the models proposed nothing
    usable" from "the backend was down" (see BARREN ROUNDS in
    orchestrator.supervisor_node).

    `cite=True` (a notebook exists) asks for the labels of the notebook passages a
    proposal builds on; they come back on the spec as `literature_used`."""
    literature = (
        f"Literature notebook (curated each round by the librarian; cite in "
        f"`literature_used` the labels of the passages your proposal builds on):\n"
        f"{context or '(empty)'}\n\n" if cite else "")
    shared = (
        f"{task}\n\n"
        + (f"!! {pivot_note}\n\n" if pivot_note else "")
        + f"Cross-round insight (a prior to push on):\n{meta_insight or '(none yet)'}\n\n"
        f"Measured evidence from the evolution agent's evaluator runs (trust "
        f"these numbers over intuition):\n{compute_findings or '(none)'}\n\n"
        f"Current leading hypotheses (be structurally DIFFERENT from these):\n"
        f"{[_view(problem, h) for h in exemplars] or '(none yet)'}\n\n"
        f"ALREADY RULED OUT — do not re-propose these; 'critique' says what was "
        f"wrong and often how to fix it:\n{_ruled_out(retired) or '(nothing yet)'}\n\n"
        f"{literature}"
        f"{problem.generate_guidance}"
    )
    batch = [[backend.system(problem.system_primer),
              HumanMessage(f"{shared}\n\n{brief}")]
             for brief in _slot_briefs(problem, n, rnd, pool)]
    failures: list[str] = []
    try:
        # Chain construction is INSIDE the try: a provider that validates the
        # model id or the credentials eagerly raises here, and that has to
        # degrade to a barren round like any other backend failure — not take
        # the whole campaign down between checkpoints.
        chain = backend.structured(_citing(problem.proposal_model) if cite
                                   else problem.proposal_model)
        outs = chain.batch(batch, config={"max_concurrency": n},
                           return_exceptions=True)
    except Exception as exc:                # whole-batch failure (e.g. transport down)
        print(f"[generate] batch error: {type(exc).__name__}: {exc}")
        return [], [f"batch error: {type(exc).__name__}: {exc}"[:200]] * n
    specs: list[dict] = []
    for out in outs:
        if isinstance(out, Exception):
            print(f"[generate] LLM error: {type(out).__name__}: {out}")
            failures.append(f"LLM error: {type(out).__name__}: {out}"[:200])
            continue
        if out is None:                    # model emitted no valid tool call this turn
            print("[generate] no structured output returned")
            failures.append("no structured output returned")
            continue
        spec = problem.spec_from_proposal(out)
        if spec is None:
            print("[generate] malformed proposal (skipped)")
            failures.append("malformed proposal")
            continue
        if cite:
            spec["literature_used"] = [str(x).strip() for x in
                                       (getattr(out, "literature_used", None) or [])]
        specs.append(spec)
    return specs, failures


CONCERN_LEVELS = ("none", "minor", "fatal")


def _reflect_prompt(problem: Problem, task: str, hyp: dict) -> str:
    """The critique ask for one hypothesis."""
    return (
        f"{task}\n\nCritique this single hypothesis for physical validity and promise:\n"
        f"{problem.eval_summary(hyp)}\n\n"
        f"{problem.reflect_guidance}\n"
        "Give its strengths and its weaknesses, and grade the weaknesses with "
        "concern='none' | 'minor' | 'fatal'. You are NOT deciding whether it "
        "survives — it is kept and may be evolved whatever you say — so write "
        "the critique the agent refining it needs, not a verdict."
    )


def _reflection(out) -> tuple[str, str]:
    """One Reflection (or None) -> (concern, critique text). Fail-open."""
    if out is None:
        return "none", ""
    concern = (out.concern or "").strip().lower()
    text = f"strengths: {out.strengths.strip()} weaknesses: {out.weaknesses.strip()}"
    return (concern if concern in CONCERN_LEVELS else "none"), text


def reflect_batch(backend: Backend, problem: Problem, task: str,
                  hyps: list[dict]) -> list[tuple[str, str]]:
    """Critique n hypotheses as ONE PARALLEL batch. Returns one (concern, text)
    per input, in order.

    ADVISORY BY CONSTRUCTION. The critic writes the text that every other agent
    reads (via `_view`) and grades how serious its objection is, but it does not
    decide what lives: correctness is the deterministic evaluator's call, and the
    pool cap is the capacity control. Measured across past campaigns, the old
    keep=false veto discarded the best-scoring generated hypothesis in the pool
    in three campaigns out of five that used it — an LLM prior rejecting the
    structurally-new proposals a rediscovery benchmark exists to find. The
    concern level is still recorded (`critic_flag`) so "would the critic have
    killed the winner?" is answerable after the fact.

    BATCHED for the same reason generate() is: the critiques are independent, so
    a round should pay one critique latency rather than n. Serially this was the
    second-largest LLM cost of a round and it scaled with the pool, which only
    became load-bearing once thinking was turned on — at a 8192-token reasoning
    budget a serial pass over a full pool is minutes of pure queueing on a node
    that was already idle-waiting on one request at a time.

    Failures degrade PER ITEM and fail open: a hypothesis whose critique call
    dies keeps an empty critique and concern 'none', exactly as the serial
    version did, because a missing critique must never be read as an objection."""
    if not hyps:
        return []
    batch = [[backend.system(problem.system_primer),
              HumanMessage(_reflect_prompt(problem, task, h))] for h in hyps]
    try:
        # Chain construction inside the try, as in generate(): a provider that
        # validates the model id or credentials eagerly raises here, and that
        # must degrade to an uncritiqued round rather than kill the campaign.
        chain = backend.structured(Reflection)
        outs = chain.batch(batch, config={"max_concurrency": len(batch)},
                           return_exceptions=True)
    except Exception as exc:            # whole-batch failure (e.g. transport down)
        print(f"[reflect] batch error: {type(exc).__name__}: {exc}")
        return [("none", "")] * len(hyps)
    results: list[tuple[str, str]] = []
    for hyp, out in zip(hyps, outs):
        if isinstance(out, Exception):
            print(f"[reflect] {hyp['id']} LLM error: {type(out).__name__}: {out}")
            results.append(("none", ""))
            continue
        results.append(_reflection(out))
    return results


class ParentChoice(BaseModel):
    ids: list[str] = Field(description="ids of the hypotheses to spend this round's evolution slots on, most promising first")
    rationale: str = Field(description="one or two sentences: what each pick is expected to fix, and why a higher-ranked hypothesis was passed over")


def _parent_card(problem: Problem, hyp: dict, pool: list[dict],
                 round_now: int) -> dict:
    """A candidate parent as the selector sees it: the usual brief plus the
    three facts the rank order does not carry — how young it is, how often it
    has already been evolved, and what evolving it bought last time."""
    children = [c for c in pool if c.get("parent_id") == hyp["id"]]
    scores = [s for s in ((c.get("evaluation") or {}).get("score") for c in children)
              if isinstance(s, (int, float))]
    return {
        "id": hyp["id"],
        **_view(problem, hyp),
        "score": (hyp.get("evaluation") or {}).get("score"),
        "age_rounds": round_now - hyp.get("round_created", 0),
        "times_evolved": len(children),
        "best_child_score": min(scores) if scores else None,
    }


def select_parents(backend: Backend, problem: Problem, task: str,
                   candidates: list[dict], k: int, pool: list[dict],
                   round_now: int, pivot_note: str = "") -> tuple[list[str], str]:
    """Choose which k hypotheses get this round's evolution slots.

    The rank order answers "which hypothesis is best NOW"; this asks the
    different question "which one is a move most likely to improve", and those
    two are not the same hypothesis. A leader that has been evolved three
    rounds running with no gain is spent; a structurally new bet that ranks
    below the pool cap and is only alive because of its birth immunity has had
    no move spent on it at all, and immunity exists precisely so that such a
    bet survives long enough to be evolved — which never happens while the
    slots are handed out by rank.

    Returns (ids, rationale), or ([], "") on any failure, which the caller
    reads as "fall back to the top-K"."""
    cards = [_parent_card(problem, h, pool, round_now) for h in candidates]
    human = (
        f"{task}\n\n"
        + (f"!! {pivot_note}\n\n" if pivot_note else "")
        + f"Pick the {k} hypotheses to spend this round's evolution slots on. "
        "Each pick gets an agent that measures candidate moves with the "
        "deterministic evaluator and then mutates it; the other candidates are "
        "left untouched this round.\n\n"
        "Candidates, in RANK order (best first; the rank key is missed gates, "
        "then score — lower is better on both):\n"
        f"{cards}\n\n"
        "Rank is not the criterion — HEADROOM is. Weigh, per candidate:\n"
        "  - `times_evolved` and `best_child_score` against its own `score`: a "
        "hypothesis whose children never beat it is a worked-out basin, and "
        "another move on it buys the round nothing.\n"
        "  - `age_rounds` == 0-1: a newborn is kept in the pool by birth "
        "immunity rather than by its score, so it is UNDER-measured, not bad. "
        "Its score reflects an unrefined first guess of its prefactors.\n"
        "  - which gates are missed: a candidate missing a gate no leader has "
        "ever closed is worth a move even at a worse score, because the leaders "
        "cannot reach it.\n"
        "Do not simply return the first "
        f"{k} rows — do that only if you actually judge them the {k} with the "
        "most headroom.\n\n"
        f"Return exactly {k} distinct ids from the list above."
    )
    try:
        out: ParentChoice | None = backend.structured(ParentChoice).invoke(
            [backend.system(problem.system_primer), HumanMessage(human)]
        )
        if out is None:
            return [], ""
        return list(out.ids), out.rationale
    except Exception as exc:
        print(f"[select_parents] LLM error: {type(exc).__name__}: {exc}")
        return [], ""


REPORT_LIMIT = 1200      # chars of per-parent findings carried to meta/generate


def _evolve_brief(problem: Problem, task: str, hyp: dict, competitors: list[dict],
                  pivot_note: str, literature: str = "") -> str:
    """The shared statement of the evolution job: parent, move library, rivals
    (and the literature notebook, if any)."""
    return (
        f"{task}\n\n"
        + (f"!! {pivot_note}\n\n" if pivot_note else "")
        + "Improve this top hypothesis with a few structured moves.\n\n"
        f"Move library (target: meaning):\n{problem.moves_doc()}\n\n"
        f"Current hypothesis (id {hyp['id']}):\n{_view(problem, hyp, detail=True)}\n\n"
        f"Other strong families (for ideas only — edit ONLY the hypothesis above):\n"
        f"{[_view(problem, c) for c in competitors] or '(none)'}\n\n"
        + (f"Literature notebook (curated by the librarian):\n{literature}\n\n"
           if literature else "")
        + f"{problem.evolve_guidance}"
    )


async def _edits(backend: Backend, problem: Problem, human: str):
    """The structured edits call every path ends in (async so the k parents of a
    round overlap instead of serialising)."""
    return await backend.structured(problem.edits_model).ainvoke(
        [backend.system(problem.system_primer), HumanMessage(human)]
    )


async def evolve(backend: Backend, problem: Problem, task: str, hyp: dict,
                 competitors: list[dict], board: list[dict], constants: dict,
                 pivot_note: str = "", max_calls: int = 6,
                 use_tools: bool = True, literature: str = ""
                 ) -> tuple[object | None, str]:
    """MEASURE, then mutate. Returns (problem.edits_model instance or None,
    findings report).

    The agent first runs the deterministic evaluator on candidate variants of
    its parent through core.tools (`scan` a target over a value range,
    `try_edits` a structural what-if), then emits its edits against the numbers
    it measured rather than against its intuition about them. This is the old
    computation agent folded into the role that acts on it: measurement now
    happens where the moves are chosen, on the parent that is about to be
    edited, and its trail is returned so the meta-review and the next
    generation round still see the measured evidence.

    The findings report is built by tools.verified_findings from that trail —
    every variant the agent evaluated, RE-RUN, best first — not from the
    model's prose about it. The prose is still shown back to the model in its
    own final call (it is the agent's reading of its numbers), but what
    propagates to the meta-review and the next round is measurement.

    `use_tools=False` skips the measurement loop (the --no-evolve-tools
    ablation arm): the edits are asked for from the brief alone."""
    brief = _evolve_brief(problem, task, hyp, competitors, pivot_note, literature)
    tail = "\nIf nothing clearly helps, return an empty edits list."
    if use_tools:
        # The verify-your-edit-set step needs a call to spend on it, and the
        # budget is now hard: at max_calls=1 asking for it only wastes the one
        # measurement the agent gets.
        verify = ("3. Verify your intended edit set with one final `try_edits` "
                  "and keep it only if it beats the parent.\n"
                  if max_calls > 1 else "")
        budget = (f"Budget: at most {max_calls} tool calls." if max_calls > 1 else
                  "Budget: ONE tool call — spend it on the single measurement "
                  "that most changes which move you pick; further calls are "
                  "refused.")
        instructions = (
            f"{brief}\n\n"
            "RANKING KEY: variants are ordered on (missed_gates, score), in that "
            "order — a variant that misses fewer gates ALWAYS beats one with a "
            "lower score, and the score only separates variants missing the same "
            "gates. Every tool result leads with those two numbers; read them in "
            "that order.\n\n"
            "Before you commit to any move, MEASURE it — each tool call is cheap "
            f"and deterministic, and hypothesis id {hyp['id']} is your parent:\n"
            "1. Name the dominant failing gate and the 1-3 moves that plausibly "
            "close it.\n"
            "2. `scan` one target of the parent over a value range to read off "
            "its reachable range and its movement per unit; `try_edits` a "
            "structural variant a single-knob scan cannot express. A direction "
            "whose whole reachable range falls short of the target is DEAD — "
            "measure that before spending the edit on it.\n"
            f"{verify}"
            f"{problem.compute_guidance}\n"
            f"{budget} Then reply with a compact "
            "report (<= 8 lines) of MEASURED FACTS ONLY, with numbers: what is "
            "dead and over what range, what moves the failing gates and by how "
            "much per unit, and the best variant you found (edits + score)."
        )
        # `record` is filled by the tools AS THEY RUN, so it holds every
        # measurement the agent actually took even if the loop later throws.
        record: list[dict] = []
        trail = report = ""
        try:
            # The budget is enforced, not merely stated: a model that ignores the
            # prompt (or emits several parallel calls in one turn) would otherwise
            # run the loop up to the recursion limit, and k parents do that at
            # once. Past the budget the tools are blocked rather than the run
            # killed, so the agent still writes its report on what it measured;
            # the model-call cap then stops a model that keeps calling blocked
            # tools, whose GraphRecursionError would cost the whole tool pass.
            agent = create_agent(
                backend.chat,
                tools=build_tools(problem, board, constants, record),
                middleware=[
                    ToolCallLimitMiddleware(run_limit=max_calls,
                                            exit_behavior="continue"),
                    ModelCallLimitMiddleware(run_limit=max_calls + 2,
                                             exit_behavior="end"),
                ],
            )
            result = await agent.ainvoke(
                {"messages": [backend.system(problem.system_primer),
                              HumanMessage(instructions)]},
                config={"recursion_limit": 6 * max_calls + 20},
            )
            messages = result["messages"]
            trail = measurement_trail(messages)
            report = messages[-1].content
            if not isinstance(report, str):
                report = str(report)
            # A run stopped by the model-call cap ends on the middleware's notice
            # rather than on a report; the measurement trail below is the ground
            # truth either way, so drop the notice instead of passing it off as
            # the agent's reading of its numbers.
            if report.startswith("Model call limits exceeded"):
                report = ""
        except Exception as exc:    # a flaky agent loop must not cost the slot
            print(f"[evolve] {hyp['id']} measurement loop failed "
                  f"({type(exc).__name__}: {exc}); keeping the "
                  f"{len(record)} measurement(s) it did take")

        # The findings are rebuilt from `record` by RE-RUNNING it, so they are
        # valid whatever the model did afterwards, and they must survive every
        # path below: they are the round's only measured evidence, and the
        # meta-review and the next generation round are what consume them.
        findings = (verified_findings(problem, hyp, record, constants,
                                      limit=REPORT_LIMIT) if record else "")
        if trail or report:
            brief = (
                f"{brief}\n\n"
                f"Evaluator calls you just ran (deterministic ground truth — the "
                f"edits must follow these numbers, not your prior):\n"
                f"{trail or '(none)'}\n\n"
                f"Your own reading of them:\n{report or '(none)'}\n\n"
                "Now emit the moves. Every move must be one you measured, or one "
                "those measurements directly support."
            )
    else:
        findings = ""
    # One retry. Observed live: right after the tool loop the model answered the
    # structured edits call with a stray `try_edits` tool call (OutputParserException
    # "Unknown tool type"); that is a sampling artefact, so the retry says the
    # quiet part out loud rather than dropping the measured prompt.
    for attempt in (1, 2):
        nudge = ("\n\nReply with the structured edits ONLY — do not call any tool."
                 if attempt == 2 else "")
        try:
            return await _edits(backend, problem, brief + tail + nudge), findings
        except Exception as exc:
            print(f"[evolve] {hyp['id']} edits call failed "
                  f"(attempt {attempt}/2, {type(exc).__name__}: {exc})")
    return None, findings


def meta_review(backend: Backend, problem: Problem, task: str, board: list[dict],
                compute_findings: str = "") -> str:
    """Synthesise the ranked pool into a one/two-sentence prior for next generation."""
    summary = [{"rank": i, **_view(problem, h)} for i, h in enumerate(board, 1)]
    human = (
        f"{task}\n\nRanked pool (best first):\n{summary}\n\n"
        f"Measured evidence from this round's evolution agents (a direction "
        f"they measured as dead must NOT become the prior):\n"
        f"{compute_findings or '(none)'}\n\n"
        f"{problem.meta_guidance}\n"
        "Synthesise ONE cross-cutting insight: what structure is closing the "
        "gates fastest, and what should the next generation round try? One or "
        "two sentences."
    )
    try:
        out: MetaInsight | None = backend.structured(MetaInsight).invoke(
            [backend.system(problem.system_primer), HumanMessage(human)]
        )
        return out.insight if out is not None else ""
    except Exception as exc:
        print(f"[meta_review] LLM error: {type(exc).__name__}: {exc}")
        return ""
