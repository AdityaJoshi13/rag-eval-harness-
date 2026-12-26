"""Answerability gate: decide whether the retrieved context can answer the question at all,
and reply "I don't know" before calling the LLM when it can't.

Two gates are compared:
- RerankScoreGate: abstain when the best reranker score is below a threshold. Cheap, but
  SQuAD 2.0's unanswerable questions are written against the same paragraph, so retrieval
  scores barely separate them.
- AnswerabilityGate: a reader model trained on SQuAD 2.0 *train* (deepset/roberta-base-squad2)
  scores, for each retrieved chunk, its best answer span against its "no answer" option. The
  margin (best span minus no-answer, best over the chunks) is high when some chunk holds an
  answer. Abstain when the margin is below a threshold.

Thresholds are tuned on dev questions that are NOT in the 150-question evaluation sample
(see tune_gate.py), never on the sample itself.
"""
from __future__ import annotations

import json
from functools import lru_cache

from . import config

ABSTAIN = "I don't know"
GATE_FILE = config.INDEX_DIR / "gate.json"


@lru_cache(maxsize=1)
def _reader(model: str):
    import torch
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model)
    mdl = AutoModelForQuestionAnswering.from_pretrained(model).eval()
    return tok, mdl, torch


def answer_margin(question: str, chunks: list[str], model: str = "deepset/roberta-base-squad2") -> float:
    """max over chunks of (best span score - no-answer score)."""
    if not chunks:
        return float("-inf")
    tok, mdl, torch = _reader(model)
    enc = tok([question] * len(chunks), chunks, truncation="only_second", max_length=384,
              padding=True, return_tensors="pt")
    with torch.no_grad():
        out = mdl(**enc)
    best = float("-inf")
    for i in range(len(chunks)):
        ctx = torch.tensor([s == 1 for s in enc.sequence_ids(i)])
        s = out.start_logits[i].masked_fill(~ctx, -1e9)
        e = out.end_logits[i].masked_fill(~ctx, -1e9)
        null = float(out.start_logits[i, 0] + out.end_logits[i, 0])
        # best valid span: start <= end, length <= 30 tokens
        top_s = torch.topk(s, 20).indices.tolist()
        top_e = torch.topk(e, 20).indices.tolist()
        span = max((float(s[a] + e[b]) for a in top_s for b in top_e if a <= b < a + 30), default=-1e9)
        best = max(best, span - null)
    return best


class AnswerabilityGate:
    name = "reader-gate"

    def __init__(self, threshold: float, model: str = "deepset/roberta-base-squad2"):
        self.threshold, self.model = threshold, model

    def score(self, question: str, docs) -> float:
        return answer_margin(question, [d.page_content for d in docs], self.model)

    def answerable(self, question: str, docs) -> tuple[bool, float]:
        s = self.score(question, docs)
        return s >= self.threshold, s


class RerankScoreGate:
    name = "rerank-score-gate"

    def __init__(self, threshold: float):
        self.threshold = threshold

    def score(self, question: str, docs) -> float:
        return max((d.metadata.get("score", float("-inf")) for d in docs), default=float("-inf"))

    def answerable(self, question: str, docs) -> tuple[bool, float]:
        s = self.score(question, docs)
        return s >= self.threshold, s


def load_gate(kind: str = "reader"):
    path = GATE_FILE if GATE_FILE.exists() else config.RESULTS / "gate_tuning.json"
    cfg = json.loads(path.read_text())
    if kind == "reader":
        return AnswerabilityGate(cfg["reader"]["threshold"])
    return RerankScoreGate(cfg["rerank"]["threshold"])
