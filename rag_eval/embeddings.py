"""Embedding models behind LangChain's Embeddings interface.

- LSAEmbeddings: TF-IDF (word 1-2 grams) reduced to 384 dimensions with truncated SVD (latent
  semantic analysis). Fitted on the corpus, so it needs no download and runs anywhere.
- SentenceTransformerEmbeddings: a pretrained neural model (default all-MiniLM-L6-v2), used when
  the sentence-transformers package and the model weights are available.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from langchain_core.embeddings import Embeddings
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from . import config


class LSAEmbeddings(Embeddings):
    name = "lsa-tfidf-svd-384"

    def __init__(self, dims: int = 384):
        self.dims = dims
        self.vectorizer = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2,
                                          stop_words="english", max_features=200_000)
        self.svd = TruncatedSVD(n_components=dims, random_state=config.SEED)
        self.fitted = False

    def fit(self, texts: list[str]) -> "LSAEmbeddings":
        X = self.vectorizer.fit_transform(texts)
        self.svd.fit(X)
        self.fitted = True
        return self

    def _encode(self, texts: list[str]) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("LSAEmbeddings must be fitted on the corpus first")
        return normalize(self.svd.transform(self.vectorizer.transform(texts))).astype("float32")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._encode(texts).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self._encode([text])[0].tolist()

    def save(self, path: Path) -> None:
        path.write_bytes(pickle.dumps((self.dims, self.vectorizer, self.svd)))

    @classmethod
    def load(cls, path: Path) -> "LSAEmbeddings":
        dims, vec, svd = pickle.loads(path.read_bytes())
        obj = cls(dims)
        obj.vectorizer, obj.svd, obj.fitted = vec, svd, True
        return obj


class SentenceTransformerEmbeddings(Embeddings):
    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer  # optional dependency
        self.model = SentenceTransformer(model)
        self.name = model

    def embed_documents(self, texts):
        return self.model.encode(texts, normalize_embeddings=True, batch_size=64).tolist()

    def embed_query(self, text):
        return self.model.encode([text], normalize_embeddings=True)[0].tolist()
