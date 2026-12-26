"""Tokenisation and SQuAD's official answer normalisation."""
import re
import string
from collections import Counter

STOP = frozenset("""a an the and or of to in on for is are was were be been being by with as at from
that this these those it its which who whom whose what when where why how did do does done has have had
not no can could would should will shall may might must than then there their they them he she his her
i you we our your into about over under after before between during also such so if but""".split())

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokens(text: str, drop_stop: bool = True) -> list[str]:
    toks = TOKEN_RE.findall(text.lower())
    return [t for t in toks if not (drop_stop and t in STOP)]


def normalize_answer(s: str) -> str:
    """Lower-case, strip punctuation, articles and extra spaces (SQuAD evaluation script)."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1_score(prediction: str, truth: str) -> float:
    p, t = normalize_answer(prediction).split(), normalize_answer(truth).split()
    if not p or not t:
        return float(p == t)
    common = Counter(p) & Counter(t)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision, recall = same / len(p), same / len(t)
    return 2 * precision * recall / (precision + recall)


def exact_match(prediction: str, truth: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(truth))


ABSTAIN_RE = re.compile(r"\b(i don'?t know|not (?:in|mentioned in|found in|provided in) the context|cannot answer|no answer)\b", re.I)


def is_abstention(answer: str) -> bool:
    return not answer.strip() or bool(ABSTAIN_RE.search(answer))
