"""
The Problem plugin contract: everything the orchestration engine needs to know
about a specific physical search problem.

The engine (orchestrator/agents/ranking/proximity) is problem-agnostic: it runs
a Co-Scientist tournament (generate -> evaluate -> proximity -> reflect ->
evolve -> rank -> meta -> supervisor) over a pool of hypotheses, where a
hypothesis is a JSON-serialisable dict whose problem-specific payload lives
under "spec".

A Problem instance supplies:

  * the LLM-facing surface — the system primer, per-role guidance strings, and
    the pydantic schemas for structured generation (proposal_model) and
    structured evolution (edits_model, which must expose .rationale: str and
    .edits: list);
  * the deterministic ground truth — probe (cheap validity), evaluate (the
    physics gates + score; the LLM never grades correctness), fingerprint
    (numerical equivalence for deduplication) and admissibility/ranking hooks;
  * the literature surface — corpus dir, arXiv download topics and the RAG
    retrieval query;
  * seeds and reporting.

EVALUATION CONTRACT — problem.evaluate(hyp, cfg) returns a dict with at least:
    ok:     bool            evaluation ran to completion
    error:  str             set when ok is False
    score:  float           lower is better; an exact total order on hypotheses
    passed: bool            all physics gates hold — a candidate discovery
    gates:  dict[str,bool]  named gates (for prompts/logs)
Optionally "spec_optimized": a refined spec the pool should adopt (used by the
spinchain ansatz mode). Everything must be JSON-serialisable (checkpoints).

To port the engine to a new physical problem, implement this class and register
a factory in run.PROBLEMS — no engine file should need editing.
turb/problem.py is the most compact example of an implementation.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
from pydantic import BaseModel


class Problem(ABC):
    # ── Identity & LLM-facing surface ────────────────────────────────────────
    name: str
    system_primer: str
    proposal_model: type[BaseModel]
    edits_model: type[BaseModel]
    generate_guidance: str = ""
    reflect_guidance: str = ""
    evolve_guidance: str = ""
    meta_guidance: str = ""
    compute_guidance: str = ""      # hints for the evolution agent's evaluator tools

    # ── Diversity ─────────────────────────────────────────────────────────────
    diversity_axes: list[str] = []

    def commitments(self, hyp: dict) -> list[tuple[str, str]]:
        """The structural choices this hypothesis makes, as (subject, statement)
        pairs — e.g. ("g2", "g2 <- 1*newton*Kd"). Used to compute the
        consensus-break slot brief: whatever the pool agrees on unanimously is
        the assumption nobody is testing, and one slot per round is spent
        contradicting it.

        A subject may carry several statements at different granularities (an
        exact term and the pattern it instantiates); co-extensive ones are
        collapsed to the first, so emit most-specific first. Subjects are what
        keeps that collapse honest — two unrelated choices held by the same
        schemes are two facts, not one.

        This is a projection of the spec, not a judgement about it — it must not
        encode which commitments are good, or the brief becomes a hint channel.
        Default: no commitments, and the consensus slot degrades to a plain
        differentiation brief."""
        return []

    # ── Literature surface ───────────────────────────────────────────────────
    corpus_dir: Path
    download_topics: list[str] = []
    retrieval_query: str = ""
    retriever_mission: str = ""     # one line: what the corpus is for

    # ── Proximity tuning ─────────────────────────────────────────────────────
    fingerprint_rtol: float = 1e-4

    # ── Task & constants ─────────────────────────────────────────────────────
    @abstractmethod
    def default_constants(self) -> dict:
        """Problem constants stored in the (JSON-serialisable) campaign config."""

    @abstractmethod
    def task(self, constants: dict) -> str:
        """The task statement shown to every agent."""

    @abstractmethod
    def seed_specs(self, constants: dict) -> list[dict]:
        """Round-0 hypothesis specs: {"family": ..., "spec": ..., "rationale": ...}."""

    # ── Structured-output plumbing ───────────────────────────────────────────
    @abstractmethod
    def spec_from_proposal(self, proposal: BaseModel) -> dict | None:
        """Convert a proposal_model instance to a hypothesis spec dict
        ({"family", "spec", "rationale"}), or None if malformed."""

    @abstractmethod
    def apply_moves(self, hyp: dict, edits: list, constants: dict) -> dict:
        """Apply structured evolution edits to a parent hypothesis; return a new
        spec dict ({"spec": ...}, family/rationale added by the engine). Must
        clamp into admissibility so a wild edit degrades instead of crashing."""

    @abstractmethod
    def moves_doc(self) -> str:
        """One line per editable target, for the evolution prompt."""

    # ── Deterministic ground truth ───────────────────────────────────────────
    @abstractmethod
    def probe(self, spec: dict, constants: dict) -> tuple[bool, str]:
        """Cheap validity/finiteness check before a spec enters the pool."""

    @abstractmethod
    def evaluate(self, hyp: dict, constants: dict) -> dict:
        """Full deterministic evaluation (see EVALUATION CONTRACT above)."""

    @abstractmethod
    def fingerprint(self, hyp: dict) -> np.ndarray | None:
        """Numerical equivalence vector: two hypotheses realising the same
        physics must produce allclose fingerprints. None on failure."""

    def admissible(self, hyp: dict) -> bool:
        """Hypotheses violating hard physics (ranking tier 2). Default: ok."""
        return bool((hyp.get("evaluation") or {}).get("ok"))

    def is_reference(self, hyp: dict) -> bool:
        """Known-champion yardstick seeds: kept in the pool but demoted so they
        yield the exemplar/evolution slots to genuinely new work."""
        return False

    def integrity_gates(self) -> frozenset[str]:
        """Gates that are predicates on the CONSTRUCTION rather than distances
        to a target — declare them here and ranking.match_key puts them ahead of
        the score, with the remaining gates demoted to a tie-break.

        ONLY DECLARE THESE IF YOUR SCORE IS TIER-LEXICOGRAPHIC. The default flat
        missed-gate count exists because a weighted-sum score can be gamed by
        trading one condition back over its tolerance to buy another, and the
        count is the guardrail against that; with such a score this must stay
        empty. A score whose orders are already lexicographic (a fixed offset per
        open order that no residual can climb over) needs no such guardrail for
        the gates it encodes, and counting them again on top of it is a double
        count that the flat step function wins: a champion can then buy
        higher-order gates that fire by cancellation while the order its score
        is tiered on stays open.

        The split is by SIGNATURE, not by importance. An achievement gate reads
        the evaluation output and thresholds a distance to a known or held-out
        target, so it is a binarised slice of what the score already measures
        continuously, and the set of them that can fire at all changes with the
        order the score is tiered at — which makes their count incomparable
        across tiers and unsafe ahead of the score. An integrity gate reads only
        the spec, or compares the scheme to itself under a changed convention;
        it never sees a target, is evaluable identically at every tier, and the
        score has no term for it. That is what makes it safe to lead on.

        Out-of-sample anti-fit gates (a held-out coefficient nothing is fitted
        against, held-out data points) are anti-fit by being out of sample, not
        by being structural, and they are still tier-dependent — they belong in
        the verdict on a finished champion, not in this set.
        """
        return frozenset()

    # ── Prompt views & reporting ─────────────────────────────────────────────
    @abstractmethod
    def brief(self, hyp: dict) -> dict:
        """Compact exemplar/competitor view of a hypothesis for prompts."""

    def eval_summary(self, hyp: dict) -> dict:
        """Per-hypothesis view for the reflect/evolve prompts (default: brief)."""
        return self.brief(hyp)

    def scan_view(self, evaluation: dict) -> dict:
        """Compact numeric view of one evaluation for the evolution agent's
        scan tables — small enough that a 10-point scan fits in one tool result.

        It LEADS with the ranking key (missed_gates, score) because that is what
        ranking.match_key orders on: a row with fewer missed gates beats a row
        with a lower score, and an agent shown the score first optimises the
        tiebreak instead of the key."""
        ev = evaluation or {}
        gates = ev.get("gates") or {}
        missed = [g for g, ok in gates.items() if not ok]
        return {"missed_gates": len(missed),
                "score": ev.get("score"),
                "gates_missed": missed,
                "passed": ev.get("passed")}

    def scan_bracket(self, hyp: dict, target: str, constants: dict) -> dict:
        """AUTO-BRACKET for a scan: the range of `target` that is physically
        reachable at all, computed from the parent hypothesis rather than
        inferred from the scanned points. Shown as the first row of a `scan`
        result so a direction is called dead against its actual reach, not
        against whatever range the agent happened to try. Default: no bracket."""
        return {}

    def board_line(self, hyp: dict) -> str:
        """One leaderboard line for logs and the final report."""
        ev = hyp.get("evaluation") or {}
        gates = ev.get("gates") or {}
        return (f"{hyp.get('family', '?'):28s} origin={hyp.get('origin', '?'):10s} "
                f"score={ev.get('score')} gates={sum(gates.values())}/{len(gates) or 1} "
                f"passed={ev.get('passed')}")

    def report_champion(self, hyp: dict) -> str:
        """Detailed champion section for the final report."""
        return str(hyp.get("spec"))

    def is_discovery(self, hyp: dict) -> bool:
        """Does this hypothesis meet the bar the campaign terminates on?

        Separate from `passed` because the two answer different questions.
        `passed` is "every scored gate holds", and it is AGENT-VISIBLE through
        `scan_view`, so it can only ever depend on quantities the search is
        allowed to optimise. The discovery bar may be stricter and may rest on
        held-out data the agents never see — which is exactly why the decision
        lives here, outside the ranking, and is taken once per round by the
        supervisor rather than by anything the pool can steer.

        Default: the two coincide."""
        return bool((hyp.get("evaluation") or {}).get("passed"))

    def champion_note(self, hyp: dict) -> str:
        """Optional extra clause on the supervisor's per-round console line, for
        anything the human should watch that the score deliberately excludes.
        Console and report only — never rendered into a prompt. Default: none."""
        return ""

    def discovery_note(self) -> str:
        """Caveat printed when the supervisor terminates on a discovery."""
        return "candidate discovery — scrutinise before any claim"
