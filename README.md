# RAG evaluation harness

Retrieval-augmented question answering over Wikipedia, with an evaluation harness that
measures every part of the pipeline against labelled data instead of eyeballing a few answers.

- **Retrieval:** BM25, dense vectors in **FAISS**, **hybrid search** with reciprocal rank
  fusion, and **reranking** (a learned gradient-boosted reranker, plus an optional
  cross-encoder)
- **Generation:** a **LangChain** (LCEL) chain: retriever → prompt → LLM → parser, with
  pluggable LLMs (local Hugging Face model, any OpenAI-compatible endpoint such as Ollama, or a
  no-LLM extractive baseline)
- **Evaluation:** retrieval hit@k and MRR on 5,928 questions; answer exact match and F1,
  abstention on unanswerable questions, SQuAD 2.0's overall score, and RAGAS-style
  faithfulness and context metrics
- **Abstention:** an answerability gate that replies "I don't know" before the LLM runs
- **Serving:** **FastAPI** service in **Docker**; static results page for GitHub Pages in `docs/`

## Data

[SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) dev set (Rajpurkar et al., 2018,
CC BY-SA 4.0): 35 Wikipedia articles, 1,204 paragraphs, 5,928 answerable and 5,945
unanswerable questions. The paragraphs are split with LangChain's
`RecursiveCharacterTextSplitter` (800 characters, 100 overlap) into **1,724 chunks**. Because
SQuAD records where each answer sits in its paragraph, every answerable question has an exact
gold chunk, which makes the retrieval metrics exact rather than judged.

The unanswerable questions are the useful twist: a good RAG system should say "I don't know"
to them instead of inventing an answer.

The learned reranker is trained on the SQuAD 2.0 **train** split, whose articles do not
overlap with dev, so nothing leaks into the evaluation.

## Results

All numbers below were measured by this code on a 4-core CPU with no GPU
(Dec 26, 2026). Raw outputs are in `results/`.

### Retrieval (all 5,928 answerable dev questions)

| Set-up | hit@1 | hit@5 | hit@10 | MRR@10 | median latency |
|---|---|---|---|---|---|
| BM25 | 78.4% | 92.7% | 95.0% | 0.847 | 1.2 ms |
| Dense, LSA vectors (no pretrained model) | 54.0% | 79.9% | 86.9% | 0.650 | 21 ms |
| Hybrid: BM25 + LSA (RRF) | 65.9% | 87.0% | 92.7% | 0.751 | 26 ms |
| Hybrid BM25 + LSA, learned reranker | 78.2% | 91.6% | 94.0% | 0.841 | 31 ms |
| Dense, bge-small-en-v1.5 | 68.9% | 90.4% | 94.4% | 0.781 | 16 ms |
| Hybrid: BM25 + bge-small (RRF) | 78.9% | 94.8% | 97.4% | 0.857 | 19 ms |
| Hybrid BM25 + bge-small, cross-encoder rerank | **89.5%** | **97.7%** | **98.4%** | **0.931** | 365 ms |

- **BM25 is a strong baseline on SQuAD.** Crowd workers wrote the questions while reading
  the paragraph, so questions reuse its words.
- **Hybrid search only helps when the dense side is good.** Fusing weak LSA vectors lowered
  hit@5 from 92.7% to 87.0%; fusing bge-small raised it to 94.8%.
- **The cross-encoder is the biggest single gain** (hit@1 78.9% → 89.5%), at about 19× the
  latency, because it reads each question-passage pair together.
- **The learned reranker** (no pretrained model, trained on SQuAD train) recovers most of
  the loss from weak fusion: MRR 0.751 → 0.841.

### Answers (Qwen2.5-1.5B-Instruct, 150-question fixed sample: 120 answerable, 30 unanswerable)

**Overall score** is SQuAD 2.0's combined metric: F1 on answerable questions, and 1 or 0 on
unanswerable ones for saying "I don't know" or not.

| Set-up | Overall score | F1 (answerable) | Exact match | Says "I don't know" on unanswerable | Wrongly refuses answerable | Seconds / question |
|---|---|---|---|---|---|---|
| No retrieval (closed book) | 12.7% | 15.8% | 10.0% | 0.0% | 4.2% | 1.9 |
| RAG with BM25 | 58.5% | 72.3% | 61.7% | 3.3% | 2.5% | 6.8 |
| RAG with hybrid bge-small + cross-encoder | 61.9% | **77.3%** | **68.3%** | 0.0% | 0.8% | 6.7 |
| + reranker-score gate | 48.6% | 46.6% | 40.0% | 56.7% | 40.0% | 4.4 |
| + **answerability gate** (SQuAD 2.0 reader) | **70.4%** | 69.7% | 62.5% | **73.3%** | 10.8% | 5.3 |

- **Retrieval is what makes the small model useful:** F1 goes from 15.8% with no context to
  77.3% with the best retriever.
- **Without a gate the model never says "I don't know".** SQuAD 2.0's unanswerable questions
  were written to look answerable from a nearby passage, and the 1.5B model answers every one,
  even though the prompt tells it to abstain.
- **An answerability gate fixes most of that.** Before calling the LLM, a reader model trained
  on SQuAD 2.0 *train* (`deepset/roberta-base-squad2`) compares each chunk's best answer span
  with its "no answer" option. Below a threshold the chain replies "I don't know" without
  calling the LLM (a LangChain `RunnableBranch`). It now abstains on 73.3% of unanswerable
  questions, and the overall score rises from 61.9% to 70.4%. The cost: it wrongly refuses
  10.8% of answerable questions, so answerable F1 drops from 77.3% to 69.7%.
- **A retrieval-score threshold doesn't work here:** the unanswerable questions sit next to
  very relevant passages, so the reranker score can't tell them apart (63% balanced accuracy
  in tuning, against 84% for the reader).
- Both thresholds were tuned on 600 other dev questions (300 answerable, 300 unanswerable),
  never on the 150-question sample: `results/gate_tuning.json`.

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
make test                 # 12 unit and API tests, no downloads
make index                # download SQuAD 2.0 dev, build BM25 + FAISS index
make reranker             # train the learned reranker on SQuAD train (~15 min on a laptop CPU)
make eval-retrieval       # writes results/retrieval.json and docs/data/retrieval.json
```

With the neural models (free, downloaded from Hugging Face, no API key):

```bash
pip install -r requirements-models.txt
RAG_NEURAL=1 make eval-retrieval      # adds bge-small and the cross-encoder (~1 h on a CPU)
RAG_NEURAL=1 python -m rag_eval.evaluate generation --n 150 \
    --llm hf:Qwen/Qwen2.5-1.5B-Instruct --configs closed-book,bm25,hybrid-neural+ce
RAG_NEURAL=1 python -m rag_eval.tune_gate            # tune the "I don't know" thresholds
RAG_NEURAL=1 python -m rag_eval.evaluate generation --n 150 \
    --llm hf:Qwen/Qwen2.5-1.5B-Instruct --configs hybrid-neural+ce+gate:reader
```

The API uses the gate when `RAG_GATE=reader` (or `rerank`) is set.

Or with Ollama: `ollama pull llama3.2`, then `RAG_LLM=openai:llama3.2 make eval-generation`
(any OpenAI-compatible endpoint works via `OPENAI_BASE_URL` and `OPENAI_API_KEY`).

### API

```bash
make serve
curl -X POST localhost:8000/query -H 'content-type: application/json' \
     -d '{"question": "When did the Normans conquer England?", "retriever": "hybrid+rerank"}'
```

Returns the answer, the retriever and LLM used, latency, and the source chunks with scores.

### Docker

```bash
make docker               # builds the index and reranker first, then the image
docker run -p 8000:8000 -e RAG_LLM=extractive rag-eval-harness
```

The index is baked into the image, so the container starts with no network access.

### Results page

`docs/index.html` is a static page (no server needed) that reads `docs/data/*.json` and shows
the tables, a chart and an answer browser. To publish it, make the repository public, then in
**Settings → Pages** choose "Deploy from a branch", branch `main`, folder `/docs`.

## Metrics

| Metric | Definition |
|---|---|
| hit@k | share of questions whose gold chunk is in the top k; equals context recall@k, since each question has one gold chunk |
| MRR@10 | mean of 1/rank of the gold chunk; with one relevant chunk this equals RAGAS's rank-weighted context precision |
| Exact match, F1 | SQuAD's official answer normalisation and token F1, best over the gold answers |
| Abstention | on unanswerable questions, share answered "I don't know"; on answerable ones, share wrongly refused |
| Overall score | SQuAD 2.0's combined metric: F1 on answerable questions, 1 or 0 on unanswerable ones for abstaining |
| Faithfulness | share of the answer's content words that appear in the retrieved context |
| Answer in context | share of answerable questions whose gold answer string is in the context given to the LLM: the ceiling for any reader |

These follow the ideas of RAGAS (faithfulness, context precision and recall) but are computed
against SQuAD's gold labels, so they need no LLM judge and are fully reproducible.

## Project layout

```
rag_eval/
  data.py            SQuAD loading, chunking, gold-chunk labels
  embeddings.py      LSA embeddings (LangChain Embeddings interface), optional sentence-transformers
  retrieval.py       BM25, FAISS dense search, RRF hybrid, reranked hybrid, LangChain BaseRetriever
  rerank.py          learned GBDT reranker (14 features), optional cross-encoder
  train_reranker.py  trains the reranker on SQuAD train
  generate.py        LCEL RAG chain (with optional gate), closed-book chain, LLM back-ends
  abstain.py         answerability gates (SQuAD 2.0 reader, reranker score)
  tune_gate.py       tunes the gate thresholds on held-out dev questions
  metrics.py         retrieval and answer metrics
  evaluate.py        runs the benchmark, writes results/ and docs/data/
  api.py             FastAPI service
docs/                GitHub Pages results page
tests/               pytest suite
```

## Limitations

- SQuAD questions overlap lexically with their passages, which favours BM25; a dataset of
  real user questions (for example Natural Questions) would reward dense retrieval more.
- One gold chunk per question: a different chunk that also contains the answer counts as a miss.
- Faithfulness here is a lexical check; an NLI model or LLM judge is stricter.
- The answer sample is 150 questions, so differences of a few points are within noise.
- The gate trades recall for safety: it refuses about 1 answerable question in 10.
