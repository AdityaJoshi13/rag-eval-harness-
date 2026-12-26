"""Load SQuAD 2.0 into LangChain Documents (the corpus) and questions (the eval set).

The corpus is every paragraph of the dataset's Wikipedia articles, split into chunks with
LangChain's RecursiveCharacterTextSplitter. A question's gold chunk is the chunk of its own
paragraph that contains the gold answer, which gives exact labels for retrieval metrics.
"""
from __future__ import annotations

import json
import random
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import config


def download(split: str = "dev") -> Path:
    path = config.SQUAD_DEV if split == "dev" else config.SQUAD_TRAIN
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"{config.SQUAD_BASE}/{path.name}"
        print(f"Downloading {url}")
        urllib.request.urlretrieve(url, path)
    return path


@dataclass
class Question:
    qid: str
    question: str
    answers: list[str]          # empty for unanswerable questions
    paragraph_id: str
    gold_chunk_ids: set[str] = field(default_factory=set)
    title: str = ""

    @property
    def answerable(self) -> bool:
        return bool(self.answers)


def load(split: str = "dev") -> tuple[list[Document], list[Question]]:
    raw = json.loads(download(split).read_text())
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP, add_start_index=True)
    chunks: list[Document] = []
    questions: list[Question] = []
    for a_i, article in enumerate(raw["data"]):
        title = article["title"].replace("_", " ")
        for p_i, para in enumerate(article["paragraphs"]):
            pid = f"{a_i}-{p_i}"
            parts = splitter.create_documents([para["context"]], metadatas=[{"paragraph_id": pid, "title": title}])
            for c_i, doc in enumerate(parts):
                doc.metadata["chunk_id"] = f"{pid}#{c_i}"
                doc.id = doc.metadata["chunk_id"]
                chunks.append(doc)
            for qa in para["qas"]:
                answers = [] if qa.get("is_impossible") else sorted({a["text"] for a in qa["answers"]})
                gold = set()
                for ans in qa["answers"]:
                    start, end = ans["answer_start"], ans["answer_start"] + len(ans["text"])
                    for doc in parts:
                        s = doc.metadata["start_index"]
                        if s <= start and end <= s + len(doc.page_content):
                            gold.add(doc.metadata["chunk_id"])
                questions.append(Question(qa["id"], qa["question"], answers, pid, gold, title))
    return chunks, questions


def sample(questions: list[Question], n_answerable: int, n_unanswerable: int, seed: int = config.SEED) -> list[Question]:
    """Fixed random sample for the (slower) generation evaluation."""
    rng = random.Random(seed)
    ans = [q for q in questions if q.answerable and q.gold_chunk_ids]
    una = [q for q in questions if not q.answerable]
    return rng.sample(ans, n_answerable) + rng.sample(una, n_unanswerable)
