"""
Hypothesis pool: the unit of competition and the checkpoint format.

A hypothesis is a plain JSON-serialisable dict (it flows through LangGraph state
and is written verbatim to per-round checkpoints, so a long campaign can resume
after a node/HPC failure). The problem-specific payload lives under "spec" —
the engine never looks inside it; only the Problem plugin does.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, TypedDict


class Hypothesis(TypedDict, total=False):
    id: str
    round_created: int
    parent_id: str | None
    origin: str                       # "seed" | "generation" | "evolution"
    family: str
    spec: dict                        # problem-specific payload (opaque to the engine)
    rationale: str
    critique: str                     # reflection agent's text (added later)
    critic_flag: str                  # "none" | "minor" | "fatal" — advisory, never retires
    evaluation: dict[str, Any] | None # Problem.evaluate output (see problem.py contract)
    status: str                       # "active" | "pruned"
    pruned_by: str                    # why it was retired (shown to the generator)
    known: bool                       # reparametrises a reference seed (proximity.tag_known)


def make_hypothesis(
    hid: str,
    origin: str,
    spec: dict,
    round_created: int,
    parent_id: str | None = None,
) -> Hypothesis:
    """Build a fresh hypothesis from a constructor/agent spec dict
    ({"family", "spec", "rationale"})."""
    return {
        "id": hid,
        "round_created": round_created,
        "parent_id": parent_id,
        "origin": origin,
        "family": spec.get("family", origin),
        "spec": dict(spec.get("spec", {})),
        "rationale": spec.get("rationale", ""),
        "critique": "",
        "critic_flag": "",
        "evaluation": None,
        "status": "active",
    }


def active(pool: list[Hypothesis]) -> list[Hypothesis]:
    return [h for h in pool if h.get("status") == "active"]


def retired(pool: list[Hypothesis]) -> list[Hypothesis]:
    """Pruned hypotheses, most recent first — the round's negative evidence."""
    return sorted((h for h in pool if h.get("status") == "pruned"),
                  key=lambda h: h.get("round_created", 0), reverse=True)


def prune(hyp: Hypothesis, reason: str) -> None:
    """Retire a hypothesis and record WHY: the reason is fed back to the
    generator so a round does not re-propose what has already been ruled out."""
    hyp["status"] = "pruned"
    hyp["pruned_by"] = reason


def store_evaluation(hyp: Hypothesis, evaluation: dict) -> None:
    """Attach an evaluation; adopt a refined spec if the evaluator produced one."""
    hyp["evaluation"] = dict(evaluation)
    if evaluation.get("spec_optimized"):
        hyp["spec"] = dict(evaluation["spec_optimized"])


# ── Checkpointing (resumable campaigns) ───────────────────────────────────────

def campaign_stamp() -> str:
    """Timestamp + job tag naming a new campaign directory.

    Second-resolution stamps collide when SLURM starts two jobs of a batch in
    the same second, and the second campaign then overwrites the first's
    round_*.json. Disambiguate with the job id, or the pid outside SLURM. Set
    MAS_RUN_TAG to override: several nodes of one multi-node job share
    SLURM_JOB_ID."""
    tag = (os.environ.get("MAS_RUN_TAG") or os.environ.get("SLURM_JOB_ID")
           or f"p{os.getpid()}")
    return f"{datetime.now():%Y%m%d_%H%M%S}_{tag}"


def campaign_dir(root: str | Path, problem_name: str, stamp: str) -> Path:
    d = Path(root) / problem_name / f"campaign_{stamp}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_round(directory: Path, payload: dict) -> Path:
    """Write one round's full state (pool + meta) as JSON. Returns the file path."""
    path = directory / f"round_{payload['round']:03d}.json"
    path.write_text(json.dumps(payload, indent=1))
    return path


def load_latest_round(directory: Path) -> dict | None:
    """Load the highest-numbered round checkpoint, or None if the campaign is fresh."""
    files = sorted(Path(directory).glob("round_*.json"))
    if not files:
        return None
    return json.loads(files[-1].read_text())
