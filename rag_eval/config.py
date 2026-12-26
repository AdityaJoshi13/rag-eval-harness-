"""Paths and settings shared by every module."""
from pathlib import Path
import os

ROOT = Path(os.environ.get("RAG_ROOT", Path(__file__).resolve().parents[1]))
DATA = ROOT / "data"
INDEX_DIR = DATA / "index"
RESULTS = ROOT / "results"
DOCS = ROOT / "docs"

# SQuAD 2.0, served from the official SQuAD-explorer GitHub repository (CC BY-SA 4.0).
SQUAD_BASE = "https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/master/dataset"
SQUAD_DEV = DATA / "dev-v2.0.json"
SQUAD_TRAIN = DATA / "train-v2.0.json"

SEED = 42
CHUNK_SIZE = 800      # characters
CHUNK_OVERLAP = 100
CANDIDATES = 50       # retrieved from each of BM25 and dense before fusion
RRF_K = 60            # reciprocal rank fusion constant (Cormack et al., 2009)
TOP_K = 5             # chunks handed to the generator
