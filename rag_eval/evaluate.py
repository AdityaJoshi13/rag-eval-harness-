"""Run the evaluation ("backtest") and write results/ and the GitHub Pages data in docs/data/.

    python -m rag_eval.evaluate retrieval            # all configs, every answerable dev question
    python -m rag_eval.evaluate generation --n 150   # LLM answers on a fixed sample
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import date
from statistics import mean, median

from . import config, data
from .abstain import load_gate
from .generate import closed_book_chain, format_docs, make_llm, rag_chain
from .metrics import generation_metrics, rank_of_gold, retrieval_metrics
from .pipeline import configurations, ensure_index
from .retrieval import RAGRetriever, timed_search


def _write(name: str, payload: dict) -> None:
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    (config.RESULTS / f"{name}.json").write_text(json.dumps(payload, indent=2))
    site = config.DOCS / "data"
    site.mkdir(parents=True, exist_ok=True)
    (site / f"{name}.json").write_text(json.dumps(payload, indent=2))


def run_retrieval(limit: int | None = None) -> dict:
    ensure_index()
    _, questions = data.load("dev")
    qs = [q for q in questions if q.answerable]
    if limit:
        qs = qs[:limit]
    out = {"date": str(date.today()), "dataset": "SQuAD 2.0 dev", "questions": len(qs),
           "chunks": None, "configs": {}}
    for name, searcher in configurations().items():
        ranks, lat = [], []
        for q in qs:
            res, ms = timed_search(searcher, q.question, 10)
            ranks.append(rank_of_gold([d.metadata["chunk_id"] for d, _ in res], q.gold_chunk_ids))
            lat.append(ms)
        m = retrieval_metrics(ranks)
        m["median_latency_ms"] = round(median(lat), 2)
        out["configs"][name] = {"searcher": searcher.name, **m}
        print(f"{name:15s} " + "  ".join(f"{k} {v}" for k, v in m.items()))
    out["chunks"] = len(configurations()["bm25"].docs)
    _write("retrieval", out)
    return out


def run_generation(n: int = 150, unanswerable_share: float = 0.2, llm_spec: str | None = None,
                   configs: tuple[str, ...] = ("closed-book", "bm25", "hybrid+rerank")) -> dict:
    ensure_index()
    _, questions = data.load("dev")
    n_una = round(n * unanswerable_share)
    qs = data.sample(questions, n - n_una, n_una)
    llm = make_llm(llm_spec)
    if llm.name == "extractive":  # a closed-book run means nothing without a language model
        configs = tuple(c for c in configs if c != "closed-book")
    searchers = configurations()
    out = {"date": str(date.today()), "dataset": "SQuAD 2.0 dev", "llm": llm.name,
           "questions": len(qs), "answerable": n - n_una, "unanswerable": n_una,
           "machine": f"{platform.processor() or platform.machine()} CPU", "configs": {}, "samples": []}
    samples = {q.qid: {"question": q.question, "answers": q.answers, "title": q.title, "outputs": {}} for q in qs}
    for name in configs:
        rows, lat = [], []
        base, _, gate_kind = name.partition("+gate:")
        gate = load_gate(gate_kind) if gate_kind else None
        chain = closed_book_chain(llm) if name == "closed-book" else rag_chain(RAGRetriever(searcher=searchers[base]), llm, gate)
        for i, q in enumerate(qs, 1):
            t = time.perf_counter()
            res = chain.invoke(q.question)
            lat.append(time.perf_counter() - t)
            answer = res if isinstance(res, str) else res["answer"]
            docs = [] if isinstance(res, str) else res["docs"]
            ctx = format_docs(docs)
            rows.append({"answers": q.answers, "prediction": answer, "context": ctx, "answerable": q.answerable})
            samples[q.qid]["outputs"][name] = {"answer": answer,
                                               "sources": [d.metadata["chunk_id"] for d in docs],
                                               "gold_retrieved": bool(q.gold_chunk_ids & {d.metadata["chunk_id"] for d in docs})}
            if i % 25 == 0:
                print(f"  {name}: {i}/{len(qs)}")
        m = generation_metrics(rows)
        if name == "closed-book":
            m.pop("faithfulness"); m.pop("answer_in_context")
        m["mean_latency_s"] = round(mean(lat), 2)
        out["configs"][name] = m
        print(f"{name:15s} " + "  ".join(f"{k} {v}" for k, v in m.items()))
    out["samples"] = list(samples.values())
    _write("generation", out)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["retrieval", "generation", "all"])
    p.add_argument("--n", type=int, default=150)
    p.add_argument("--limit", type=int)
    p.add_argument("--llm")
    p.add_argument("--configs", default="closed-book,bm25,hybrid+rerank",
                   help="comma-separated set-ups for the answer evaluation")
    a = p.parse_args()
    if a.what in ("retrieval", "all"):
        run_retrieval(a.limit)
    if a.what in ("generation", "all"):
        run_generation(a.n, llm_spec=a.llm, configs=tuple(a.configs.split(",")))


if __name__ == "__main__":
    main()
