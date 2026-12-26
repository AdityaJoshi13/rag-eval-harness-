"""Rerankers score (query, chunk) pairs to re-order the hybrid candidates.

- LearnedReranker: a gradient-boosted model trained on the SQuAD 2.0 *train* split (different
  Wikipedia articles from the dev split we evaluate on, so nothing leaks). Features combine both
  retrievers' scores and ranks with query/chunk overlap and answer-type cues.
- CrossEncoderReranker: a pretrained cross-encoder (default ms-marco-MiniLM-L-6-v2) when the
  sentence-transformers package and model weights are available.
"""
from __future__ import annotations

import pickle
import re
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from . import config
from .text import tokens

YEAR_RE = re.compile(r"\b(1[0-9]{3}|20[0-9]{2})\b")
NUM_RE = re.compile(r"\b\d[\d,.]*\b")
CAP_RE = re.compile(r"\b[A-Z][a-z]+(?: [A-Z][a-z]+)+\b")

FEATURES = ["bm25_norm", "bm25_rank_rr", "dense_score", "dense_rank_rr", "rrf_rank_rr", "in_both",
            "q_coverage", "q_bigram_overlap", "title_overlap", "len_tokens",
            "when_has_year", "howmany_has_num", "who_has_name", "q_len"]


def _bigrams(toks):
    return set(zip(toks, toks[1:]))


def features(query: str, pool, per: dict) -> np.ndarray:
    q_all = tokens(query, drop_stop=False)
    q = set(tokens(query))
    q_bi = _bigrams(tokens(query))
    ql = query.lower()
    ranks = {}
    scores = {}
    for name, ranking in per.items():
        ranks[name] = {d.metadata["chunk_id"]: r for r, (d, _) in enumerate(ranking, start=1)}
        scores[name] = {d.metadata["chunk_id"]: s for d, s in ranking}
    bm25_name = "bm25"
    dense_name = next(n for n in per if n != "bm25")
    bm25_max = max(scores[bm25_name].values()) or 1.0
    rows = []
    for rrf_rank, (doc, _) in enumerate(pool, start=1):
        cid = doc.metadata["chunk_id"]
        text = doc.page_content
        c_toks = tokens(text)
        c_set = set(c_toks)
        b_rank, d_rank = ranks[bm25_name].get(cid), ranks[dense_name].get(cid)
        rows.append([
            scores[bm25_name].get(cid, 0.0) / bm25_max,
            1.0 / b_rank if b_rank else 0.0,
            scores[dense_name].get(cid, 0.0),
            1.0 / d_rank if d_rank else 0.0,
            1.0 / rrf_rank,
            float(bool(b_rank and d_rank)),
            len(q & c_set) / max(1, len(q)),
            len(q_bi & _bigrams(c_toks)),
            len(q & set(tokens(doc.metadata.get("title", "")))) / max(1, len(q)),
            len(c_toks),
            float(ql.startswith("when") or "what year" in ql) * float(bool(YEAR_RE.search(text))),
            float("how many" in ql or "how much" in ql) * float(bool(NUM_RE.search(text))),
            float(ql.startswith("who")) * float(bool(CAP_RE.search(text))),
            len(q_all),
        ])
    return np.asarray(rows, dtype="float32")


class LearnedReranker:
    name = "learned-gbdt"

    def __init__(self, model: HistGradientBoostingClassifier | None = None):
        self.model = model

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LearnedReranker":
        self.model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                                    max_leaf_nodes=31, random_state=config.SEED)
        self.model.fit(X, y)
        return self

    def score(self, query: str, pool, per) -> np.ndarray:
        return self.model.predict_proba(features(query, pool, per))[:, 1]

    def save(self, path: Path) -> None:
        path.write_bytes(pickle.dumps(self.model))

    @classmethod
    def load(cls, path: Path) -> "LearnedReranker":
        return cls(pickle.loads(path.read_bytes()))


class CrossEncoderReranker:
    def __init__(self, model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        from sentence_transformers import CrossEncoder  # optional dependency
        self.model = CrossEncoder(model)
        self.name = model

    def score(self, query: str, pool, per) -> np.ndarray:
        return np.asarray(self.model.predict([(query, d.page_content) for d, _ in pool]))
