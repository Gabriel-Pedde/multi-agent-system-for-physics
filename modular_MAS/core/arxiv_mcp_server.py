"""
Minimal arXiv MCP server (stdio transport) for the retriever agent.

Exposes two tools:
  - search_arxiv(query, max_results): paper metadata from the arXiv Atom API.
  - download_paper(arxiv_id): fetch the PDF into the corpus dir for RAG ingestion.

The spawning orchestrator sets ARXIV_CORPUS_DIR to the active problem's corpus.
Run standalone:
    python modular_MAS/core/arxiv_mcp_server.py
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from pathlib import Path

import requests
from mcp.server.fastmcp import FastMCP

_ARXIV_API = "http://export.arxiv.org/api/query"
_ATOM = "{http://www.w3.org/2005/Atom}"

# Default to the package corpus; the spawning orchestrator overrides via ARXIV_CORPUS_DIR.
CORPUS_DIR = Path(os.environ.get("ARXIV_CORPUS_DIR")
                  or (Path(__file__).resolve().parent.parent / "corpus"))

mcp = FastMCP("arxiv")


@mcp.tool()
def search_arxiv(query: str, max_results: int = 5) -> dict:
    """
    Search arXiv for papers matching a query and return their metadata.

    Args:
        query: arXiv search string, e.g. "post-Newtonian two-body metric".
        max_results: number of results to return (default 5, capped at 20).

    Returns:
        Dict with keys: query, count, results (each result has title, authors,
        summary, published, arxiv_id, pdf_url). On failure: {"error": "..."}.
    """
    params = {
        "search_query": f"all:{query}",
        "start": 0,
        "max_results": max(1, min(int(max_results), 20)),
        "sortBy": "relevance",
    }
    try:
        resp = requests.get(_ARXIV_API, params=params, timeout=30)
        resp.raise_for_status()
        root = ET.fromstring(resp.content)
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}

    results = []
    for entry in root.findall(f"{_ATOM}entry"):
        arxiv_id = (entry.findtext(f"{_ATOM}id") or "").rsplit("/", 1)[-1]
        pdf_url = next(
            (
                link.get("href")
                for link in entry.findall(f"{_ATOM}link")
                if link.get("title") == "pdf"
            ),
            "",
        )
        results.append(
            {
                "title": " ".join((entry.findtext(f"{_ATOM}title") or "").split()),
                "authors": [
                    a.findtext(f"{_ATOM}name")
                    for a in entry.findall(f"{_ATOM}author")
                ],
                "summary": " ".join((entry.findtext(f"{_ATOM}summary") or "").split()),
                "published": entry.findtext(f"{_ATOM}published") or "",
                "arxiv_id": arxiv_id,
                "pdf_url": pdf_url,
            }
        )
    return {"query": query, "count": len(results), "results": results}


@mcp.tool()
def download_paper(arxiv_id: str) -> dict:
    """
    Download an arXiv paper's PDF into the local RAG corpus.

    Args:
        arxiv_id: the id returned by search_arxiv, e.g. "2104.11912v2"
            or "gr-qc/0306120".

    Returns:
        {"saved": "<path>"} on success, {"error": "..."} on failure.
        Already-downloaded papers are not re-fetched.
    """
    arxiv_id = arxiv_id.strip()
    fname = arxiv_id.replace("/", "_") + ".pdf"
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    target = CORPUS_DIR / fname
    if target.exists():
        return {"saved": str(target), "note": "already in corpus"}
    try:
        resp = requests.get(f"https://arxiv.org/pdf/{arxiv_id}", timeout=60)
        resp.raise_for_status()
        if not resp.content.startswith(b"%PDF"):
            return {"error": f"arXiv did not return a PDF for id '{arxiv_id}'"}
        target.write_bytes(resp.content)
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}
    return {"saved": str(target)}


if __name__ == "__main__":
    mcp.run(transport="stdio")
