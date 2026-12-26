"""Tune the abstention thresholds on dev questions outside the evaluation sample.

For each tuning question, retrieve the top 5 chunks with the best retriever, score them with
both gates, then pick each gate's threshold that maximises balanced accuracy (the mean of the
answerable and unanswerable hit rates), so neither class dominates.
"""
from __future__ import annotations

import json
import random

import numpy as np

from . import config, data
from .abstain import GATE_FILE, AnswerabilityGate, RerankScoreGate
from .pipeline import configurations
from .retrieval import RAGRetriever


def best_threshold(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    best_t, best_ba = 0.0, 0.0
    for t in np.unique(scores):
        pred = scores >= t
        ba = (pred[labels == 1].mean() + (~pred[labels == 0]).mean()) / 2
        if ba > best_ba:
            best_t, best_ba = float(t), float(ba)
    return best_t, best_ba


def main(n_each: int = 300, retriever: str = "hybrid-neural+ce") -> None:
    _, questions = data.load("dev")
    n_una = round(150 * 0.2)
    held = {q.qid for q in data.sample(questions, 150 - n_una, n_una)}
    pool = [q for q in questions if q.qid not in held]
    rng = random.Random(config.SEED + 1)
    tune = (rng.sample([q for q in pool if q.answerable], n_each)
            + rng.sample([q for q in pool if not q.answerable], n_each))
    ret = RAGRetriever(searcher=configurations(neural=True)[retriever])
    reader, rerank = AnswerabilityGate(0.0), RerankScoreGate(0.0)
    rs, rr, y = [], [], []
    for i, q in enumerate(tune, 1):
        docs = ret.invoke(q.question)
        rs.append(reader.score(q.question, docs))
        rr.append(rerank.score(q.question, docs))
        y.append(int(q.answerable))
        if i % 100 == 0:
            print(f"  {i}/{len(tune)}")
    y = np.asarray(y)
    out = {"tuning_questions": len(tune), "answerable": n_each, "unanswerable": n_each,
           "retriever": retriever, "excluded": "the 150-question evaluation sample"}
    for name, s in (("reader", np.asarray(rs)), ("rerank", np.asarray(rr))):
        t, ba = best_threshold(s, y)
        pred = s >= t
        out[name] = {"threshold": round(t, 4), "balanced_accuracy": round(ba, 4),
                     "keeps_answerable": round(float(pred[y == 1].mean()), 4),
                     "abstains_unanswerable": round(float((~pred[y == 0]).mean()), 4)}
        print(name, out[name])
    GATE_FILE.write_text(json.dumps(out, indent=2))
    (config.RESULTS / "gate_tuning.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
