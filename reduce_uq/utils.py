import math
import re
from collections import Counter
from typing import List, Optional, Sequence

import numpy as np

_STOP = {"the", "of", "in", "was", "what", "a", "to", "and", "for", "from", "is", "were", "by", "millions", "million"}


def tokenize(s: str) -> List[str]:
    return [w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in _STOP]


def parse_number(text: Optional[str]) -> Optional[float]:
    """Parse the number on the first 'Answer:' line. Handles commas, $, (neg), unicode minus."""
    if not text:
        return None
    m = re.search(r"Answer\s*:\s*([^\n]*)", text, flags=re.I)
    if not m:
        return None
    s = m.group(1).replace(",", "")
    m2 = re.search(r"(\()?\s*([-\u2212])?\s*\$?\s*(\d+(?:\.\d+)?)", s)
    if not m2:
        return None
    v = float(m2.group(3))
    if m2.group(1) or m2.group(2):
        v = -v
    return v


def is_correct(pred: Optional[float], gold: float, rtol: float = 0.01) -> bool:
    return pred is not None and abs(pred - gold) <= rtol * max(1.0, abs(gold))


class BM25:
    def __init__(self, docs: Sequence[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.toks = [tokenize(d) for d in docs]
        self.N = len(docs)
        self.avg = max(1e-9, sum(len(t) for t in self.toks) / max(1, self.N))
        df = Counter(w for t in self.toks for w in set(t))
        self.idf = {w: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for w, n in df.items()}
        self.tf = [Counter(t) for t in self.toks]

    def scores(self, query: str) -> np.ndarray:
        q = tokenize(query)
        out = np.zeros(self.N)
        for i, tf in enumerate(self.tf):
            L = len(self.toks[i])
            for w in q:
                if w in tf:
                    f = tf[w]
                    out[i] += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * L / self.avg))
        return out

    def topk(self, query: str, k: int) -> List[int]:
        s = self.scores(query)
        return [int(i) for i in np.argsort(-s, kind="stable")[:k]]


def cluster_numbers(vals: Sequence[Optional[float]], rtol: float = 0.01) -> List[int]:
    """Greedy clustering of numeric answers; None gets its own cluster id."""
    reps: List[float] = []
    ids: List[int] = []
    for v in vals:
        if v is None:
            ids.append(-1)
            continue
        for j, r in enumerate(reps):
            if abs(v - r) <= rtol * max(1.0, abs(r)):
                ids.append(j)
                break
        else:
            reps.append(v)
            ids.append(len(reps) - 1)
    return ids
