"""API test against a tiny in-memory index (no downloads, no model)."""
import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from rag_eval import api
from rag_eval.generate import extractive_llm
from rag_eval.retrieval import BM25Search


@pytest.fixture()
def client(monkeypatch):
    d = [Document(page_content="Norman rule in England began after the Battle of Hastings in 1066.",
                  metadata={"chunk_id": "d#0", "title": "Normans"})]
    monkeypatch.setattr(api, "_state", lambda: ({"bm25": BM25Search(d)}, extractive_llm()))
    return TestClient(api.app)


def test_health(client):
    assert client.get("/health").json()["retrievers"] == ["bm25"]


def test_query(client):
    r = client.post("/query", json={"question": "When did Norman rule in England begin?", "retriever": "bm25"})
    assert r.status_code == 200
    body = r.json()
    assert "1066" in body["answer"] and body["sources"][0]["chunk_id"] == "d#0"


def test_unknown_retriever(client):
    assert client.post("/query", json={"question": "anything here?", "retriever": "nope"}).status_code == 400
