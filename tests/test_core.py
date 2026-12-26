from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from rag_eval.embeddings import LSAEmbeddings
from rag_eval.generate import extractive_llm, rag_chain
from rag_eval.metrics import generation_metrics, rank_of_gold, retrieval_metrics
from rag_eval.retrieval import BM25Search, DenseSearch, HybridSearch, RAGRetriever, rrf
from rag_eval.text import exact_match, f1_score, is_abstention, normalize_answer


def docs():
    texts = {
        "a#0": ("Normans", "The Normans gave their name to Normandy, a region in France."),
        "b#0": ("Python", "Python is a programming language created by Guido van Rossum in 1991."),
        "c#0": ("Amazon", "The Amazon rainforest covers much of the Amazon basin of South America."),
        "d#0": ("Normans", "Norman rule in England began after the Battle of Hastings in 1066."),
    }
    return [Document(page_content=t, metadata={"chunk_id": cid, "title": title}) for cid, (title, t) in texts.items()]


def test_squad_normalisation_and_f1():
    assert normalize_answer("The  Normans!") == "normans"
    assert exact_match("the Normans", "Normans") == 1.0
    assert 0 < f1_score("Guido van Rossum", "van Rossum") < 1


def test_abstention_detection():
    assert is_abstention("I don't know")
    assert is_abstention("")
    assert not is_abstention("1066")


def test_rrf_rewards_agreement():
    d = docs()
    fused = rrf([[(d[0], 1), (d[1], 1)], [(d[1], 1), (d[2], 1)]])
    assert fused[0][0].metadata["chunk_id"] == "b#0"  # ranked by both lists


def test_bm25_dense_hybrid_find_the_right_chunk():
    d = docs()
    emb = LSAEmbeddings(dims=3).fit([x.page_content for x in d] * 2)
    bm25, dense = BM25Search(d), DenseSearch(d, emb)
    hybrid = HybridSearch([bm25, dense], candidates=4)
    for s in (bm25, hybrid):
        top = s.search("Who created the Python programming language?", 2)
        assert top[0][0].metadata["chunk_id"] == "b#0"


def test_retrieval_metrics():
    assert rank_of_gold(["x", "y", "z"], {"z"}) == 3
    m = retrieval_metrics([1, 2, None, 11])
    assert m["hit@1"] == 0.25 and m["hit@3"] == 0.5 and m["mrr@10"] == round((1 + 0.5) / 4, 4)


def test_generation_metrics():
    rows = [
        {"answers": ["1066"], "prediction": "1066", "context": "in 1066", "answerable": True},
        {"answers": ["France"], "prediction": "I don't know", "context": "", "answerable": True},
        {"answers": [], "prediction": "I don't know", "context": "", "answerable": False},
    ]
    m = generation_metrics(rows)
    assert m["exact_match"] == 0.5 and m["abstain_on_unanswerable"] == 1.0
    assert m["false_abstain_on_answerable"] == 0.5 and m["faithfulness"] == 1.0


def test_langchain_rag_chain_returns_answer_and_sources():
    d = docs()
    retriever = RAGRetriever(searcher=BM25Search(d), k=2)
    out = rag_chain(retriever, extractive_llm()).invoke("When did Norman rule in England begin?")
    assert "1066" in out["answer"]
    assert out["docs"][0].metadata["chunk_id"] == "d#0" and "score" in out["docs"][0].metadata


def test_gate_branches_to_abstain_without_calling_llm():
    from rag_eval.abstain import RerankScoreGate
    calls = []
    llm = RunnableLambda(lambda pv: calls.append(1) or "1066")
    retriever = RAGRetriever(searcher=BM25Search(docs()), k=2)
    out = rag_chain(retriever, llm, RerankScoreGate(threshold=1e9)).invoke("When did Norman rule in England begin?")
    assert out["answer"] == "I don't know" and calls == []
    out = rag_chain(retriever, llm, RerankScoreGate(threshold=-1e9)).invoke("When did Norman rule in England begin?")
    assert out["answer"] == "1066" and calls == [1]


def test_overall_f1_counts_abstention_on_unanswerable():
    rows = [{"answers": ["1066"], "prediction": "1066", "context": "1066", "answerable": True},
            {"answers": [], "prediction": "I don't know", "context": "", "answerable": False},
            {"answers": [], "prediction": "Paris", "context": "", "answerable": False}]
    assert round(generation_metrics(rows)["overall_f1"], 4) == round(2 / 3, 4)
