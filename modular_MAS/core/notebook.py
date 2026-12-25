"""
Literature notebook: a bounded, curated working memory of corpus passages.

A single retrieval at the start of a campaign, from one fixed query, would give
every round the same k chunks. Measured on the spinchain corpus, the top 8 for the problem's query are
abstracts, tables of contents and conclusions: the passage that would actually
help a round (a construction, a test, a table) never reaches an agent, and
nothing the campaign learns changes what it reads.

A LIBRARIAN agent runs at the start of every round:

  1. the queries it wrote LAST round are run against the corpus (the problem's
     retrieval_query bootstraps round 1), skipping passages already in the
     notebook or deliberately forgotten;
  2. it sees the search state (leaders, ruled-out families, measured evidence,
     meta insight, pivot note), the notebook with each passage's record, and
     the new candidates, and returns which passages to keep (most useful
     first), which forgotten ones to recall, and the queries for next round;
  3. the engine applies it under a hard capacity.

One call per round, so a query pays off one round later: the alternative (an
agent with a search tool) costs a model turn per search at xhigh.

FORGETTING IS NOT DELETION. A dropped passage moves to `forgotten` with the
reason, is never re-retrieved by a query, and comes back only if the librarian
recalls it by id: a round does not re-read the same abstract, but an idea can be
revisited.

UTILITY. The judge of what to keep is the model that has not yet learnt what the
passages are for, which biases the notebook towards what it already knows. So
each passage also carries MEASURED utility: proposers cite the passages they
used (`literature_used`, validated against the notebook), and a citation is
credited when the citing hypothesis ends its round in the top `exemplars` of the
leaderboard or is a discovery. A passage credited within the last
PROTECT_ROUNDS rounds, or admitted at the previous review, cannot be dropped.

Every passage in context when a hypothesis was born is recorded on it
(`literature_context`), next to what it cited (`literature`): that is the
provenance that tells an extraction from the literature apart from a
derivation.
"""

from __future__ import annotations

import re

from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

from .llm import Backend
from .problem import Problem

PROTECT_ROUNDS = 2        # a credited passage is protected this many rounds
FORGOTTEN_SHOWN = 20      # forgotten passages listed to the librarian (most recent)
CANDIDATE_POOL = 40       # nearest chunks scanned per query before exclusions
TEXT_SHOWN = 2000         # chars of a passage shown (CHUNK_SIZE is 2000)
QUERIES = 3               # search queries the librarian writes per round
PER_QUERY = 4             # new candidate passages retrieved per query


class Dropped(BaseModel):
    id: str = Field(description="label of a passage you are NOT keeping (e.g. L07)")
    reason: str = Field(description="one line: why it does not help the search now")


class LibrarianDecision(BaseModel):
    keep: list[str] = Field(
        description="labels of the passages to hold in the notebook next round, MOST "
                    "useful first: current notebook passages you keep, new candidates "
                    "you admit, and forgotten passages you recall. Anything not listed "
                    "is forgotten.")
    dropped: list[Dropped] = Field(
        default_factory=list,
        description="the passages you are forgetting, each with its reason")
    queries: list[str] = Field(
        description="search queries for the passages the search needs NEXT round: "
                    "specific technical content (a construction, an equation, a test, "
                    "a table), not topics")
    rationale: str = Field(description="one or two sentences: what the notebook is "
                                       "now for, given the state of the search")


def empty() -> dict:
    return {"entries": [], "forgotten": [], "queries": [], "next_label": 1, "log": []}


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def render(nb: dict) -> str:
    """The notebook as the proposers and evolution agents see it."""
    if not nb["entries"]:
        return "(the literature notebook is empty)"
    return "\n\n".join(f"[{e['label']} | {e['source']} p.{e['page']}] {e['text']}"
                       for e in nb["entries"])


def labels(nb: dict) -> list[str]:
    return [e["label"] for e in nb["entries"]]


# ── Retrieval ────────────────────────────────────────────────────────────────

def retrieve(store, nb: dict, queries: list[str], per_query: int) -> list[dict]:
    """New candidate passages: the nearest chunks per query, minus everything in
    the notebook, forgotten, or already a candidate from an earlier query."""
    seen = ({e["cid"] for e in nb["entries"]} | {f["cid"] for f in nb["forgotten"]})
    out = []
    for q in queries:
        taken = 0
        for doc in store.similarity_search(q, k=CANDIDATE_POOL):
            if taken >= per_query:
                break
            if doc.id in seen:
                continue
            seen.add(doc.id)
            taken += 1
            out.append({"cid": doc.id, "source": doc.metadata.get("source", "?"),
                        "page": doc.metadata.get("page", "?"),
                        "text": _clean(doc.page_content)[:TEXT_SHOWN], "query": q})
    return out


# ── Utility ──────────────────────────────────────────────────────────────────

def credit(nb: dict, pool: list[dict], board: list[dict], round_born: int,
           problem: Problem, top: int) -> list[str]:
    """Credit the passages cited by the hypotheses born in `round_born` that paid
    off: in the top `top` of the leaderboard, or a discovery. Returns the
    credited labels."""
    good = {h["id"] for h in board[:top]}
    by_label = {e["label"]: e for e in nb["entries"]}
    credited = []
    for h in pool:
        if h.get("round_created") != round_born or not h.get("literature"):
            continue
        paid = h["id"] in good or (h.get("evaluation") and problem.is_discovery(h))
        for lab in h["literature"]:
            e = by_label.get(lab)
            if e is None:
                continue
            e["cited"] += 1
            if paid:
                e["credited"] += 1
                e["last_credited"] = round_born
                credited.append(lab)
    return sorted(set(credited))


def protected(e: dict, round_now: int) -> bool:
    if e["admitted"] == round_now - 1:                  # newborn: one review of grace
        return True
    lc = e.get("last_credited")
    return lc is not None and round_now - lc <= PROTECT_ROUNDS


# ── The librarian ────────────────────────────────────────────────────────────

def _card(e: dict, round_now: int, with_text: bool = True) -> str:
    rec = (f"age {round_now - e['admitted']} rounds, cited {e['cited']}x, "
           f"credited {e['credited']}x"
           + (f" (last round {e['last_credited']})" if e.get("last_credited") else "")
           + (", PROTECTED" if protected(e, round_now) else ""))
    head = f"[{e['label']} | {e['source']} p.{e['page']} | {rec}]"
    return f"{head} {e['text']}" if with_text else head


def _prompt(problem: Problem, task: str, nb: dict, cands: list[dict], state_view: str,
            cap: int, round_now: int) -> str:
    entries = "\n\n".join(_card(e, round_now) for e in nb["entries"]) or "(empty)"
    new = "\n\n".join(f"[{c['label']} | {c['source']} p.{c['page']} | from query "
                      f"{c['query']!r}] {c['text']}" for c in cands) or "(none)"
    forg = "\n".join(f"  {f['label']} | {f['source']} p.{f['page']} | forgotten round "
                     f"{f['round']}: {f['reason']}"
                     for f in nb["forgotten"][-FORGOTTEN_SHOWN:]) or "  (none)"
    return (
        f"{task}\n\n"
        "You are the LIBRARIAN of this campaign. The literature notebook below is the "
        "ONLY literature the proposers and the evolution agents will see next round, "
        f"and it holds at most {cap} passages. Curate it for the CURRENT state of the "
        "search, not for the topic in general.\n\n"
        f"STATE OF THE SEARCH\n{state_view}\n\n"
        f"NOTEBOOK NOW ('cited' = proposers said they used it; 'credited' = a citing "
        f"hypothesis ended its round among the leaders):\n{entries}\n\n"
        f"NEW CANDIDATES (retrieved by your last queries):\n{new}\n\n"
        f"FORGOTTEN (not re-retrieved; list a label in `keep` to recall it):\n{forg}\n\n"
        "HOW TO CURATE\n"
        "  - Keep a passage if it carries content an agent can USE next round: a "
        "construction, an equation, a test, a counter-example, a table. Abstracts, "
        "tables of contents, acknowledgements and reference lists rarely do.\n"
        "  - Forget what the search has moved past, or what only restates what the "
        "agents already know. Forgetting frees a slot; it is not permanent.\n"
        "  - Prefer passages that bear on the gates the leaders still miss and on "
        "the direction the measured evidence and the meta insight point to.\n"
        "  - Passages marked PROTECTED (measured utility, or admitted at the last "
        "review) are kept by the engine whatever you decide; rank them in `keep` "
        "anyway.\n"
        f"  - Write up to {QUERIES} queries for what is MISSING: name the specific "
        "technical content you want found, in the vocabulary a paper would use.\n\n"
        f"Return `keep` (at most {cap} labels, most useful first), `dropped` with a "
        "reason for each passage you forget, and `queries`."
    )


def review(backend: Backend, problem: Problem, task: str, nb: dict, cands: list[dict],
           state_view: str, cap: int, round_now: int) -> LibrarianDecision | None:
    human = _prompt(problem, task, nb, cands, state_view, cap, round_now)
    try:
        return backend.structured(LibrarianDecision).invoke(
            [backend.system(problem.system_primer), HumanMessage(human)])
    except Exception as exc:
        print(f"[librarian] LLM error: {type(exc).__name__}: {exc}")
        return None


def apply(nb: dict, cands: list[dict], dec: LibrarianDecision | None, cap: int,
          round_now: int, fallback_query: str) -> dict:
    """Apply a decision under the capacity. Order of the new notebook: protected
    passages, then the librarian's ranking, then (on a failed call only) the
    current passages and the candidates in retrieval order. Returns this round's
    log row."""
    current = {e["label"]: e for e in nb["entries"]}
    cand = {c["label"]: c for c in cands}
    forg = {f["label"]: f for f in nb["forgotten"]}
    ranked = list(dict.fromkeys(dec.keep)) if dec else (list(current) + list(cand))
    unknown = [lab for lab in ranked if lab not in current and lab not in cand
               and lab not in forg]
    ranked = [lab for lab in ranked if lab not in unknown]

    order = [lab for lab in current if protected(current[lab], round_now)]
    order += [lab for lab in ranked if lab not in order]
    overridden = ([lab for lab in current if protected(current[lab], round_now)
                   and lab not in dec.keep] if dec else [])
    keep = order[:cap]

    reasons = {d.id: d.reason for d in (dec.dropped if dec else [])}
    entries, recalled = [], []
    for lab in keep:
        if lab in current:
            entries.append(current[lab])
        elif lab in cand:
            c = cand[lab]
            entries.append({**c, "admitted": round_now, "cited": 0, "credited": 0,
                            "last_credited": None})
        else:                                       # recalled from forgotten
            f = forg.pop(lab)
            recalled.append(lab)
            entries.append({k: v for k, v in f.items() if k not in ("round", "reason")}
                           | {"admitted": round_now})
    kept = set(keep)
    dropped = []
    for lab, e in current.items():
        if lab not in kept:
            why = reasons.get(lab) or ("over capacity" if lab in ranked else "not kept")
            dropped.append(lab)
            nb["forgotten"].append({**e, "round": round_now, "reason": why[:200]})
    rejected = [lab for lab in cand if lab not in kept]
    for lab in rejected:                            # judged once: do not re-retrieve
        c = cand[lab]
        nb["forgotten"].append({**c, "admitted": None, "cited": 0, "credited": 0,
                                "last_credited": None, "round": round_now,
                                "reason": (reasons.get(lab) or "not admitted")[:200]})
    nb["forgotten"] = [f for f in nb["forgotten"] if f["label"] not in kept]
    nb["entries"] = entries
    queries = [q.strip() for q in (dec.queries if dec else []) if q and q.strip()]
    nb["queries"] = queries[:QUERIES] or [fallback_query]
    row = {"round": round_now, "ok": dec is not None,
           "notebook": labels(nb),
           "admitted": [lab for lab in keep if lab in cand],
           "recalled": recalled, "dropped": dropped, "rejected": rejected,
           "protected_overrides": overridden, "unknown_labels": unknown,
           "queries_next": nb["queries"],
           "rationale": (dec.rationale if dec else "")[:400]}
    nb["log"].append(row)
    return row


def label_candidates(nb: dict, cands: list[dict]) -> None:
    for c in cands:
        c["label"] = f"L{nb['next_label']:03d}"
        nb["next_label"] += 1


def state_view(problem: Problem, board: list[dict], retired_view: list[dict],
               meta_insight: str, findings: str, pivot: str, top: int) -> str:
    from .agents import _view                       # local: agents imports nothing from here
    leaders = [_view(problem, h) for h in board[:top]]
    return ((f"!! {pivot}\n" if pivot else "")
            + f"Leading hypotheses:\n{leaders or '(none yet)'}\n"
            f"Recently ruled out:\n{retired_view or '(nothing yet)'}\n"
            f"Meta insight: {meta_insight or '(none yet)'}\n"
            f"Measured evidence:\n{findings or '(none)'}")
