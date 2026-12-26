"""Train the learned reranker on SQuAD 2.0 *train* (articles disjoint from the dev split)."""
from __future__ import annotations

import random
import time

import numpy as np

from . import config
from .pipeline import build_index
from .rerank import FEATURES, LearnedReranker, features
from .retrieval import HybridSearch


def main(n_questions: int = 4000, pool: int = 20) -> None:
    t0 = time.time()
    docs, questions, bm25, dense, _ = build_index("train")
    hybrid = HybridSearch([bm25, dense])
    rng = random.Random(config.SEED)
    qs = rng.sample([q for q in questions if q.answerable and q.gold_chunk_ids], n_questions)
    X, y = [], []
    found = 0
    for q in qs:
        fused, per = hybrid.candidates_for(q.question)
        cand = fused[:pool]
        labels = [int(d.metadata["chunk_id"] in q.gold_chunk_ids) for d, _ in cand]
        found += any(labels)
        X.append(features(q.question, cand, per))
        y.extend(labels)
    X, y = np.vstack(X), np.asarray(y)
    model = LearnedReranker().fit(X, y)
    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    model.save(config.INDEX_DIR / "reranker.pkl")
    print(f"Trained on {len(qs)} train questions ({len(docs)} train chunks), {len(y)} pairs, "
          f"{y.mean():.3f} positive; gold in top-{pool} pool for {found / len(qs):.1%}. "
          f"{time.time() - t0:.0f}s. Features: {', '.join(FEATURES)}")


if __name__ == "__main__":
    main()
