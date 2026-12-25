"""
RAG pipeline over a downloaded arXiv corpus (problem-agnostic).

Flow: PDFs in the problem's corpus dir (fetched by the MCP retriever agent)
      → pypdf text extraction → RecursiveCharacterTextSplitter chunks
      → Ollama embeddings (nomic-embed-text, local)
      → InMemoryVectorStore persisted to <corpus>/index.json.

Ingestion is incremental: already-embedded PDFs (tracked in ingested.json)
are skipped, so repeated runs only pay for new papers.
"""

from __future__ import annotations

import json
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

EMBED_MODEL = "nomic-embed-text"
CHUNK_SIZE = 2000
CHUNK_OVERLAP = 300


class _PrefixedEmbeddings(OllamaEmbeddings):
    """nomic-embed-text is asymmetric: it expects a task prefix on every input,
    and embeds a `search_query:` question into the same region as the
    `search_document:` passages that answer it. langchain_ollama sends the raw
    text and routes embed_query through embed_documents, so without this both
    sides go through an identical symmetric path and retrieval degrades.

    Changing the prefixes changes every vector — an index built by one variant
    is not comparable with another, so re-embed the corpus after touching them.
    """

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return super().embed_documents([f"search_document: {t}" for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return super().embed_documents([f"search_query: {text}"])[0]


def _paths(corpus_dir: Path | str):
    """Resolve (corpus, index.json, ingested.json) for a problem's corpus dir."""
    cdir = Path(corpus_dir)
    return cdir, cdir / "index.json", cdir / "ingested.json"


def load_store(corpus_dir: Path | str) -> InMemoryVectorStore:
    """Load the persisted vector store for a corpus dir, or create an empty one."""
    _, index_path, _ = _paths(corpus_dir)
    embeddings = _PrefixedEmbeddings(model=EMBED_MODEL)
    if index_path.exists():
        return InMemoryVectorStore.load(str(index_path), embeddings)
    return InMemoryVectorStore(embeddings)


def ingest_corpus(store: InMemoryVectorStore, corpus_dir: Path | str) -> int:
    """Chunk + embed any corpus PDFs not yet in the store. Returns new chunk count."""
    corpus_path, index_path, manifest_path = _paths(corpus_dir)
    corpus_path.mkdir(parents=True, exist_ok=True)
    ingested: list[str] = (
        json.loads(manifest_path.read_text()) if manifest_path.exists() else []
    )
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    new_chunks = 0
    for pdf_path in sorted(corpus_path.glob("*.pdf")):
        if pdf_path.name in ingested:
            continue
        try:
            reader = PdfReader(pdf_path)
            docs = [
                Document(
                    page_content=chunk,
                    metadata={"source": pdf_path.name, "page": page_no},
                )
                for page_no, page in enumerate(reader.pages, start=1)
                if (text := page.extract_text() or "").strip()
                for chunk in splitter.split_text(text)
            ]
        except Exception as exc:
            print(f"[rag] skipping {pdf_path.name}: {type(exc).__name__}: {exc}")
            ingested.append(pdf_path.name)  # don't retry a broken PDF every run
            continue
        if docs:
            store.add_documents(docs)
            new_chunks += len(docs)
        ingested.append(pdf_path.name)
    if new_chunks:
        store.dump(str(index_path))
    manifest_path.write_text(json.dumps(ingested, indent=1))
    return new_chunks

