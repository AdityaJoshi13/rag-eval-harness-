"""Build (or load) the index and assemble the retrieval configurations that are compared.

Always available (no downloads beyond the dataset):
  bm25, dense (LSA vectors), hybrid (BM25 + LSA, RRF), hybrid+rerank (learned GBDT reranker)
With RAG_NEURAL=1 and sentence-transformers installed (models from Hugging Face):
  dense-neural (bge-small-en-v1.5), hybrid-neural (BM25 + bge), hybrid-neural+ce (cross-encoder)
"""
from __future__ import annotations

import os
from functools import lru_cache

import faiss
import numpy as np

from . import config, data
from .embeddings import LSAEmbeddings
from .rerank import LearnedReranker
from .retrieval import BM25Search, DenseSearch, HybridSearch, RerankedSearch, load_index, save_index

NEURAL_EMBEDDER = os.environ.get("RAG_EMBEDDER", "BAAI/bge-small-en-v1.5")
NEURAL_RERANKER = os.environ.get("RAG_RERANKER", "cross-encoder/ms-marco-MiniLM-L-6-v2")


def build_index(split: str = "dev"):
    docs, questions = data.load(split)
    emb = LSAEmbeddings().fit([d.page_content for d in docs])
    dense = DenseSearch(docs, emb)
    return docs, questions, BM25Search(docs), dense, emb


def _neural_dense(docs):
    from .embeddings import SentenceTransformerEmbeddings
    emb = SentenceTransformerEmbeddings(NEURAL_EMBEDDER)
    cache = config.INDEX_DIR / f"{NEURAL_EMBEDDER.replace('/', '_')}.faiss"
    if cache.exists():
        return DenseSearch(docs, emb, faiss.read_index(str(cache)))
    dense = DenseSearch(docs, emb)
    faiss.write_index(dense.index, str(cache))
    return dense


@lru_cache(maxsize=1)
def configurations(neural: bool | None = None) -> dict:
    docs, bm25, dense = load_index(config.INDEX_DIR)
    hybrid = HybridSearch([bm25, dense])
    confs = {"bm25": bm25, "dense": dense, "hybrid": hybrid}
    if (config.INDEX_DIR / "reranker.pkl").exists():
        confs["hybrid+rerank"] = RerankedSearch(hybrid, LearnedReranker.load(config.INDEX_DIR / "reranker.pkl"))
    if neural if neural is not None else os.environ.get("RAG_NEURAL") == "1":
        from .rerank import CrossEncoderReranker
        nd = _neural_dense(docs)
        nh = HybridSearch([bm25, nd])
        confs |= {"dense-neural": nd, "hybrid-neural": nh,
                  "hybrid-neural+ce": RerankedSearch(nh, CrossEncoderReranker(NEURAL_RERANKER))}
    return confs


def ensure_index() -> None:
    if (config.INDEX_DIR / "docs.json").exists():
        return
    docs, _, _, dense, emb = build_index("dev")
    save_index(config.INDEX_DIR, docs, emb, dense)
    print(f"Indexed {len(docs)} chunks -> {config.INDEX_DIR}")
