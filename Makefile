.PHONY: install test index reranker eval-retrieval eval-generation serve docker

install:
	pip install -r requirements-dev.txt

test:
	python -m pytest -q

index:            ## download SQuAD 2.0 dev and build the BM25 + FAISS index
	python -c "from rag_eval.pipeline import ensure_index; ensure_index()"

reranker:         ## train the learned reranker on SQuAD 2.0 train (~15 min on a laptop CPU)
	python -m rag_eval.train_reranker

eval-retrieval:   ## every answerable dev question, all four retrieval set-ups
	python -m rag_eval.evaluate retrieval

eval-generation:  ## LLM answers on a fixed 150-question sample (set RAG_LLM, see README)
	python -m rag_eval.evaluate generation --n 150

serve:
	uvicorn rag_eval.api:app --port 8000

docker: index reranker
	docker build -t rag-eval-harness .
