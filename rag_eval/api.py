"""FastAPI service: ask a question, get an answer with its sources.

    uvicorn rag_eval.api:app --port 8000
    curl -X POST localhost:8000/query -H 'content-type: application/json' \
         -d '{"question": "What is the capital of Normandy?"}'
"""
from __future__ import annotations

import os
import time
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import __version__, config
from .abstain import load_gate
from .generate import make_llm, rag_chain
from .pipeline import configurations, ensure_index
from .retrieval import RAGRetriever

app = FastAPI(title="RAG evaluation harness", version=__version__)


class Query(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    retriever: str = Field("hybrid+rerank", description="bm25 | dense | hybrid | hybrid+rerank")
    k: int = Field(config.TOP_K, ge=1, le=20)


class Source(BaseModel):
    chunk_id: str
    title: str
    score: float
    text: str


class Answer(BaseModel):
    answer: str
    retriever: str
    llm: str
    latency_ms: float
    sources: list[Source]


@lru_cache(maxsize=1)
def _state():
    ensure_index()
    return configurations(), make_llm()


@lru_cache(maxsize=1)
def _gate():
    """RAG_GATE=reader (needs requirements-models.txt) or rerank turns on the "I don't know" gate."""
    kind = os.environ.get("RAG_GATE")
    return load_gate(kind) if kind else None


@app.get("/health")
def health():
    confs, llm = _state()
    return {"status": "ok", "retrievers": list(confs), "llm": llm.name}


@app.post("/query", response_model=Answer)
def query(q: Query):
    confs, llm = _state()
    if q.retriever not in confs:
        raise HTTPException(400, f"unknown retriever {q.retriever!r}; choose from {list(confs)}")
    t = time.perf_counter()
    res = rag_chain(RAGRetriever(searcher=confs[q.retriever], k=q.k), llm, _gate()).invoke(q.question)
    return Answer(
        answer=res["answer"], retriever=confs[q.retriever].name, llm=llm.name,
        latency_ms=round((time.perf_counter() - t) * 1000, 1),
        sources=[Source(chunk_id=d.metadata["chunk_id"], title=d.metadata.get("title", ""),
                        score=round(d.metadata["score"], 4), text=d.page_content) for d in res["docs"]],
    )
