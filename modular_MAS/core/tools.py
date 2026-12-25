"""
Evaluator tools for the tool-augmented evolution agent (problem-agnostic).

The evolution agent no longer guesses which move will help: before it emits its
structured edits it may CALL the deterministic evaluator on candidate variants
of its parent, through the two tools built here. The point is sensitivity —
before a round is spent on a refinement, a 10-point scan measures whether the
direction can move the failing gates at all; a family geometrically incapable of
reaching a target, or a knob with a prefactor orders of magnitude too weak, dies
to twenty cheap evaluator calls instead of being chased for rounds.

This module owns the tool surface (apply moves -> probe -> evaluate ->
Problem.scan_view) and the two things that must be done to its output before it
is believed: `best_edit_subset` searches the small subsets of the moves the
agent finally proposes (an evaluation is milliseconds, so which combination is
best is enumerable rather than guessable), and `verified_findings` rebuilds the
round's measured evidence by RE-RUNNING the recorded variants, so what reaches
the meta-review and the next generation round is what the evaluator returned
and not what the model said about it. The prompting scaffold lives in
agents.evolve. The LLM never grades correctness.
"""

from __future__ import annotations

import json
from itertools import combinations

from langchain_core.tools import tool

from .problem import Problem
from .ranking import match_key

MAX_SCAN_VALUES = 10     # evaluator calls per scan tool call
MAX_EDITS = 12           # moves per try_edits tool call
TRAIL_LIMIT = 3000       # chars of measurement trail shown back to the agent
RESULT_LIMIT = 500       # chars kept per tool result in the trail
SUBSET_MAX = 3           # local search: every subset of the proposed moves up to here
SUBSET_BUDGET = 400      # ... and at most this many evaluator calls
VERIFIED_ROWS = 4        # verified variants written into the findings report


def _dumps(obj) -> str:
    return json.dumps(obj, default=str)


def _rank_key(problem: Problem, spec: dict, ev: dict) -> tuple:
    """The pool's own ordering (ranking.match_key) applied to a probe variant:
    (tier, missed gates, score). Lower is better."""
    return match_key({"spec": spec.get("spec", spec), "evaluation": ev}, problem)


def _missed(ev: dict) -> int:
    """Gates missed by an evaluation. Read off the evaluation rather than off
    the rank key, whose gate slot is 0 for the inadmissible/failed tiers."""
    return sum(1 for ok in (ev.get("gates") or {}).values() if not ok)


def build_tools(problem: Problem, board: list[dict], constants: dict,
                record: list | None = None) -> list:
    """The agent's two evaluator tools, closing over the current leaderboard.

    Every variant the agent evaluates is appended to `record` as
    {"hypothesis_id", "edits", "spec", "evaluation"} — the tool trail as DATA
    rather than as text, so the round's findings can be rebuilt from what was
    measured instead of from the model's prose about it (see verified_findings).
    """
    by_id = {h["id"]: h for h in board}

    def _variant(hid: str, edit_dicts: list[dict]) -> tuple[dict | None, str, dict]:
        """Apply moves to a pool hypothesis and evaluate the variant.

        Returns (evaluation, error, clamped). A variant that evaluates is not
        necessarily the variant that was ASKED for: apply_moves clamps, so a move
        the clamp refused leaves the channel it targeted at its old value or at
        zero. Plugins that report the refusal (the optional "dropped" key on the
        returned spec) have it forwarded to the agent alongside the numbers — a
        silent clamp reads to the model as "that edit did nothing to the score",
        which is the wrong lesson and a repeatable one."""
        hyp = by_id.get(hid)
        if hyp is None:
            return None, f"unknown hypothesis_id {hid!r} (use an id from the pool listing)", {}
        try:
            edits = problem.edits_model(rationale="(sensitivity probe)",
                                        edits=edit_dicts).edits
            spec = problem.apply_moves(hyp, edits, constants)
        except Exception as exc:
            return None, f"edits rejected ({type(exc).__name__}: {exc})", {}
        clamped = spec.get("dropped") or {}
        ok, err = problem.probe(spec, constants)
        if not ok:
            return None, f"probe rejected ({err})", clamped
        ev = problem.evaluate({"spec": spec["spec"]}, constants)
        if record is not None:
            record.append({"hypothesis_id": hid, "edits": list(edit_dicts),
                           "spec": spec, "evaluation": ev})
        return ev, "", clamped

    @tool
    def scan(hypothesis_id: str, target: str, values: list[str]) -> str:
        """Sensitivity scan: set ONE target of an existing pool hypothesis to each
        value in turn (op='set', same syntax as the move library) and evaluate every
        variant deterministically. Returns one result row per value, led by the
        computed BRACKET: the range this target can physically reach, so a
        direction is judged dead against its actual reach rather than against the
        values you happened to try. Rows are ordered on (missed_gates, score) —
        fewer missed gates always wins. A row carrying "NOT_APPLIED" is a value
        the clamp refused: its numbers are not a measurement of that value."""
        bracket = {}
        try:
            hyp = by_id.get(hypothesis_id)
            if hyp is not None:
                bracket = problem.scan_bracket(hyp, target, constants) or {}
        except Exception as exc:            # a diagnostic must not cost the scan
            bracket = {"error": f"{type(exc).__name__}: {exc}"}
        rows = [{"bracket": bracket}] if bracket else []
        for v in values[:MAX_SCAN_VALUES]:
            ev, err, clamped = _variant(
                hypothesis_id, [{"target": target, "op": "set", "value": str(v)}])
            row = {"value": v, **(problem.scan_view(ev) if ev else {"error": err})}
            if clamped:
                row["NOT_APPLIED"] = clamped
            rows.append(row)
        return _dumps(rows)

    @tool
    def try_edits(hypothesis_id: str, edits: list[dict]) -> str:
        """Evaluate ONE structural variant: apply a list of moves
        [{"target": ..., "op": "include"|"exclude"|"set", "value": ...}] (the move
        library syntax) to an existing pool hypothesis and run the deterministic
        evaluator once. Use it for structural what-ifs a single-knob scan cannot
        express, and to check a candidate edit set before you emit it. The result
        leads with (missed_gates, score), the key the pool is ranked on. A
        "NOT_APPLIED" field means the clamp refused part of what you sent and the
        numbers are for a DIFFERENT variant than the one you asked for — fix the
        move it names before reading anything into the score."""
        ev, err, clamped = _variant(hypothesis_id, edits[:MAX_EDITS])
        out = problem.scan_view(ev) if ev else {"error": err}
        if clamped:
            out["NOT_APPLIED"] = clamped
        return _dumps(out)

    return [scan, try_edits]


# ── Engine-side local search over a proposed edit set ────────────────────────

def best_edit_subset(problem: Problem, parent: dict, edits: list,
                     constants: dict, max_subset: int = SUBSET_MAX,
                     budget: int = SUBSET_BUDGET) -> tuple[dict, dict, str]:
    """Exhaustively evaluate the SMALL SUBSETS of a proposed edit list and
    return the best (spec, evaluation, note).

    An evaluation is milliseconds, so which combination of the agent's own moves
    is best is a question the engine can answer by enumeration instead of asking
    the model to guess it. It matters because the score is tiered: the moves
    that close a whole PN sector pay ~-10 TOGETHER and ~0 (or worse) one at a
    time, so a proposal that contains the right combination plus one harmful
    move is scored as the harmful move. Candidates are the full edit list and
    every subset of size 1..max_subset with the original order preserved, ranked
    by the pool's own key (ranking.match_key), ties going to the smaller edit
    set. Candidates that fail to probe, or that reproduce the parent spec
    exactly, are skipped.

    IT MAY RETURN NOTHING. The parent is the bar: a subset is admitted only if it
    STRICTLY beats the parent's own key, and if none does this returns ({}, {},
    note) and the caller admits no child. That is the point of the search — a
    local search that cannot decline is not a search. The no-op subset stays out
    of the CANDIDATES (a clone of the parent in the pool would be read by the
    critic, the proximity tagger and the plateau detector as a real direction
    that did not help) but the parent is now the BASELINE, which is the thing it
    was missing: excluding it from both roles forced this function to return the
    least-bad damage whenever every proposed move hurt. In one campaign run that
    way, 12 of 30 evolution children were strictly worse than their parent.

    A declined parent is not a barren round (the orchestrator counts admissions
    across generation and evolution both) — it is an honest one, and the note
    goes into the round's measured evidence so the next round is told that this
    direction was searched and found empty.
    """
    n = len(edits)
    sizes = [k for k in range(1, min(max_subset, n) + 1)]
    picks: list[tuple[int, ...]] = [tuple(range(n))]
    for k in sizes:
        picks += [c for c in combinations(range(n), k) if len(c) != n]
    picks = list(dict.fromkeys(picks))[:budget]

    best: tuple | None = None
    for idx in picks:
        subset = [edits[i] for i in idx]
        try:
            spec = problem.apply_moves(parent, subset, constants)
        except Exception:
            continue
        if spec["spec"] == parent["spec"]:      # a no-op is not a candidate
            continue
        ok, _ = problem.probe(spec, constants)
        if not ok:
            continue
        ev = problem.evaluate({"spec": spec["spec"]}, constants)
        key = (*_rank_key(problem, spec, ev), len(idx))
        if best is None or key < best[0]:
            best = (key, idx, spec, ev)
    if best is None:
        return {}, {}, (f"local search: none of the {len(picks)} subsets of the "
                        f"{n} proposed moves probes admissibly — nothing admitted")

    key, idx, spec, ev = best
    # The bar. Keyed the same way the candidates are (no `known` flag), so the
    # comparison is the pool's own order and not a tier artefact of the parent's
    # tagging — verified_findings compares the same way, and the two must agree.
    parent_key = _rank_key(problem, {"spec": parent.get("spec")},
                           parent.get("evaluation") or {})
    if key[:len(parent_key)] >= parent_key:
        return {}, {}, (
            f"local search: {len(picks)} subsets of the {n} proposed moves "
            f"evaluated; NONE beat the parent (best was "
            f"{'all' if idx == tuple(range(n)) else f'{len(idx)}/{n}'} moves "
            f"{list(idx)} at missed={_missed(ev)} score={key[2]:.4g}, parent at "
            f"missed={_missed(parent.get('evaluation') or {})} "
            f"score={(parent.get('evaluation') or {}).get('score')}) — "
            "nothing admitted, this direction is searched out")

    full = tuple(range(n))
    note = (f"local search: {len(picks)} subsets of the {n} proposed moves "
            f"evaluated; kept {'all' if idx == full else f'{len(idx)}/{n}'} "
            f"(moves {list(idx)}) at missed={_missed(ev)} score={key[2]:.4g}"
            + ("" if key[0] < 2 else " — INADMISSIBLE, the best available"))
    # "kept all moves" is not "all moves landed": the clamp can refuse one and
    # still leave the subset the winner, and then the note credits the child to
    # an edit that never applied. Naming it here puts it in the round's measured
    # evidence, which is what the next round is briefed from.
    if spec.get("dropped"):
        note += ("; but the clamp REFUSED part of it, so these channels are not "
                 "what the moves asked for: "
                 + "; ".join(f"{k}: {v}" for k, v in spec["dropped"].items()))
    return spec, ev, note


# ── Findings: measured numbers, not the model's prose ────────────────────────

def verified_findings(problem: Problem, parent: dict, record: list,
                      constants: dict, rows: int = VERIFIED_ROWS,
                      limit: int = TRAIL_LIMIT) -> str:
    """Rebuild a parent's findings report from the TOOL TRAIL, re-running each
    variant kept.

    The findings are carried to the meta-review and to the next generation round
    as "measured evidence", so they must be measurements: a model that reports a
    variant as an improvement when its own tool call said otherwise would
    otherwise write that claim into the prior for every later round. Every row
    here is re-evaluated from the recorded edits at report time, and the numbers
    printed are the re-evaluation's.
    """
    pev = parent.get("evaluation") or {}
    p_missed = sum(1 for ok in (pev.get("gates") or {}).values() if not ok)
    lines = [f"parent {parent['id']} ({parent.get('family')}): "
             f"missed={p_missed} score={pev.get('score')}"]
    scored = []
    for item in record:
        try:
            spec = problem.apply_moves(parent, problem.edits_model(
                rationale="(re-run)", edits=item["edits"]).edits, constants)
            ok, _ = problem.probe(spec, constants)
            if not ok:
                continue
            ev = problem.evaluate({"spec": spec["spec"]}, constants)
        except Exception:
            continue
        scored.append(((*_rank_key(problem, spec, ev),), item["edits"], ev))
    if not scored:
        lines.append("no variant was measured (or none survived re-running).")
        return "\n".join(lines)[:limit]

    scored.sort(key=lambda r: r[0])
    lines.append(f"{len(scored)} variants measured and RE-RUN; best first "
                 f"(on the pool's ranking key):")
    for key, edit_dicts, ev in scored[:rows]:
        moves = "; ".join(
            f"{e.get('target')}:{e.get('op', 'set')}={str(e.get('value', ''))[:40]}"
            for e in edit_dicts)
        lines.append(f"  missed={_missed(ev)} score={ev.get('score')} <- {moves}")
    # Keyed the same way the variants are (no `known` flag), so the comparison
    # is the pool's own order and not a tier artefact of the parent's tagging.
    parent_key = _rank_key(problem, {"spec": parent.get("spec")}, pev)
    if scored[0][0] >= parent_key:
        lines.append("NOTHING measured beat the parent on the ranking key.")
    return "\n".join(lines)[:limit]


def measurement_trail(messages: list, limit: int = TRAIL_LIMIT) -> str:
    """Render an agent run's tool calls and their results as compact text.

    Fed back into the final structured call (so the edits are written against
    numbers the agent actually measured, not against its recollection of them)
    and, per parent, into the round's measured-evidence report."""
    lines: list[str] = []
    for m in messages:
        for call in getattr(m, "tool_calls", None) or []:
            lines.append(f"> {call.get('name')}({_dumps(call.get('args'))[:300]})")
        if getattr(m, "type", "") == "tool":
            text = m.content if isinstance(m.content, str) else str(m.content)
            lines.append(f"  = {text[:RESULT_LIMIT]}")
    return "\n".join(lines)[:limit]
