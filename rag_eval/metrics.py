"""Evaluation metrics.

Retrieval (exact labels from SQuAD: the chunk that contains the gold answer):
  hit@k           share of questions whose gold chunk is in the top k (= context recall@k,
                  since each question has one gold chunk)
  MRR@10          mean of 1/rank of the gold chunk (0 if outside the top 10); with a single
                  relevant chunk this equals RAGAS's rank-weighted context precision@10
Generation:
  EM / F1         SQuAD's official exact-match and token-F1 against the gold answers
  abstention      on unanswerable questions, share answered "I don't know"; on answerable ones,
                  share wrongly refused
  faithfulness    share of the answer's content words found in the retrieved context (a lexical
                  check; an NLI or LLM judge replaces it when one is configured)
  overall_f1      SQuAD 2.0's combined score over every question: F1 on answerable ones, and 1 or 0
                  on unanswerable ones for abstaining or not
  answer_in_context  share of answerable questions whose gold answer string appears in the
                  context handed to the generator (an upper bound for an extractive answer)
"""
from __future__ import annotations

from statistics import mean

from .text import exact_match, f1_score, is_abstention, normalize_answer, tokens


def rank_of_gold(ranked_ids: list[str], gold: set[str]) -> int | None:
    for i, cid in enumerate(ranked_ids, start=1):
        if cid in gold:
            return i
    return None


def retrieval_metrics(ranks: list[int | None], ks=(1, 3, 5, 10)) -> dict:
    out = {f"hit@{k}": mean(1.0 if r and r <= k else 0.0 for r in ranks) for k in ks}
    out["mrr@10"] = mean(1.0 / r if r and r <= 10 else 0.0 for r in ranks)
    return {k: round(v, 4) for k, v in out.items()}


def lexical_faithfulness(answer: str, context: str) -> float:
    a = set(tokens(answer))
    if not a:
        return 1.0
    return len(a & set(tokens(context))) / len(a)


def generation_metrics(rows: list[dict]) -> dict:
    """rows: {answers, prediction, context, answerable}"""
    ans = [r for r in rows if r["answerable"]]
    una = [r for r in rows if not r["answerable"]]
    answered = [r for r in rows if not is_abstention(r["prediction"])]
    out = {
        "n_answerable": len(ans), "n_unanswerable": len(una),
        "exact_match": mean(max(exact_match(r["prediction"], a) for a in r["answers"]) for r in ans) if ans else 0,
        "f1": mean(max(f1_score(r["prediction"], a) for a in r["answers"]) for r in ans) if ans else 0,
        "abstain_on_unanswerable": mean(is_abstention(r["prediction"]) for r in una) if una else 0,
        "false_abstain_on_answerable": mean(is_abstention(r["prediction"]) for r in ans) if ans else 0,
        "faithfulness": mean(lexical_faithfulness(r["prediction"], r["context"]) for r in answered) if answered else 1.0,
        # SQuAD 2.0 overall: an unanswerable question scores 1 if the system abstains, else 0
        "overall_f1": mean([max(f1_score(r["prediction"], a) for a in r["answers"]) for r in ans]
                           + [float(is_abstention(r["prediction"])) for r in una]) if rows else 0,
        "answer_in_context": mean(any(normalize_answer(a) in normalize_answer(r["context"]) for a in r["answers"]) for r in ans) if ans else 0,
    }
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}
