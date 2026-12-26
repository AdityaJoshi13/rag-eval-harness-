"""Retrievers: BM25, dense (FAISS), hybrid (reciprocal rank fusion) and reranked hybrid.

Every retriever returns a ranked list of (Document, score). `RAGRetriever` wraps any of them
as a LangChain BaseRetriever so it can sit inside an LCEL chain.
"""
from __future__ import annotations

import json
import pickle
import time
from pathlib import Path
from typing import Protocol

import faiss
import numpy as np
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from rank_bm25 import BM25Okapi

from . import config
from .embeddings import LSAEmbeddings
from .text import tokens

Ranked = list[tuple[Document, float]]


class Searcher(Protocol):
    name: str

    def search(self, query: str, k: int) -> Ranked: ...


class BM25Search:
    name = "bm25"

    def __init__(self, docs: list[Document]):
        self.docs = docs
        self.bm25 = BM25Okapi([tokens(d.metadata.get("title", "") + " " + d.page_content) for d in docs])

    def search(self, query: str, k: int) -> Ranked:
        scores = self.bm25.get_scores(tokens(query))
        top = np.argsort(-scores)[:k]
        return [(self.docs[i], float(scores[i])) for i in top]


class DenseSearch:
    """Exact inner-product search over unit vectors (cosine similarity) with FAISS."""

    def __init__(self, docs: list[Document], embeddings, index: faiss.Index | None = None):
        self.docs, self.embeddings = docs, embeddings
        self.name = f"dense:{getattr(embeddings, 'name', 'embeddings')}"
        if index is None:
            vecs = np.asarray(embeddings.embed_documents([d.page_content for d in docs]), dtype="float32")
            index = faiss.IndexFlatIP(vecs.shape[1])
            index.add(vecs)
        self.index = index

    def search(self, query: str, k: int) -> Ranked:
        q = np.asarray([self.embeddings.embed_query(query)], dtype="float32")
        scores, ids = self.index.search(q, k)
        return [(self.docs[i], float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]


def rrf(rankings: list[Ranked], k: int = config.RRF_K) -> Ranked:
    """Reciprocal rank fusion: score(d) = sum over lists of 1 / (k + rank)."""
    scores: dict[str, float] = {}
    docs: dict[str, Document] = {}
    for ranking in rankings:
        for rank, (doc, _) in enumerate(ranking, start=1):
            cid = doc.metadata["chunk_id"]
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
            docs[cid] = doc
    order = sorted(scores, key=scores.get, reverse=True)
    return [(docs[c], scores[c]) for c in order]


class HybridSearch:
    def __init__(self, searchers: list[Searcher], candidates: int = config.CANDIDATES):
        self.searchers, self.candidates = searchers, candidates
        self.name = "hybrid(" + "+".join(s.name for s in searchers) + ")"

    def candidates_for(self, query: str) -> tuple[Ranked, dict[str, list[Ranked]]]:
        per = {s.name: s.search(query, self.candidates) for s in self.searchers}
        return rrf(list(per.values())), per

    def search(self, query: str, k: int) -> Ranked:
        return self.candidates_for(query)[0][:k]


class RerankedSearch:
    """Hybrid candidates, re-ordered by a reranker that scores (query, chunk) pairs."""

    def __init__(self, hybrid: HybridSearch, reranker, pool: int = 20):
        self.hybrid, self.reranker, self.pool = hybrid, reranker, pool
        self.name = f"{hybrid.name}+rerank:{reranker.name}"

    def search(self, query: str, k: int) -> Ranked:
        fused, per = self.hybrid.candidates_for(query)
        pool = fused[: self.pool]
        scores = self.reranker.score(query, pool, per)
        order = np.argsort(-np.asarray(scores))
        return [(pool[i][0], float(scores[i])) for i in order[:k]]


class RAGRetriever(BaseRetriever):
    """LangChain retriever over any Searcher; puts the score in each Document's metadata."""

    searcher: object
    k: int = config.TOP_K

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        out = []
        for doc, score in self.searcher.search(query, self.k):
            d = Document(page_content=doc.page_content, metadata={**doc.metadata, "score": score})
            out.append(d)
        return out


# ---- persistence ---------------------------------------------------------------------------

def save_index(directory: Path, docs: list[Document], embeddings: LSAEmbeddings, dense: DenseSearch) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "docs.json").write_text(json.dumps(
        [{"page_content": d.page_content, "metadata": d.metadata} for d in docs]))
    embeddings.save(directory / "lsa.pkl")
    faiss.write_index(dense.index, str(directory / "dense.faiss"))


def load_index(directory: Path) -> tuple[list[Document], BM25Search, DenseSearch]:
    raw = json.loads((directory / "docs.json").read_text())
    docs = [Document(page_content=r["page_content"], metadata=r["metadata"], id=r["metadata"]["chunk_id"]) for r in raw]
    emb = LSAEmbeddings.load(directory / "lsa.pkl")
    dense = DenseSearch(docs, emb, faiss.read_index(str(directory / "dense.faiss")))
    return docs, BM25Search(docs), dense


def timed_search(searcher: Searcher, query: str, k: int) -> tuple[Ranked, float]:
    t = time.perf_counter()
    res = searcher.search(query, k)
    return res, (time.perf_counter() - t) * 1000
