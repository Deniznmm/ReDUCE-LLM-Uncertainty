"""Step-level epistemic/aleatoric decomposition along the chain of thought."""
import random
from bisect import bisect_right
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .config import Cfg
from .prompts import build_prompt
from .utils import parse_number


@dataclass
class PassResult:
    text: str
    pred: float
    steps: List[Dict] = field(default_factory=list)
    E: float = 0.0       # aggregated epistemic over steps
    A: float = 0.0       # aggregated aleatoric over steps
    H0: float = 0.0      # mean token entropy under the main view (classic baseline)
    ctx_idx: List[int] = field(default_factory=list)


def build_views(n_sents: int, cfg: Cfg, rng: random.Random) -> List[Tuple[List[int], int, int]]:
    """Each view = (evidence order, instruction id, exemplar-set id). View 0 is the main prompt."""
    views = [(list(range(n_sents)), 0, 0)]
    for k in range(1, cfg.n_views):
        keep = [i for i in range(n_sents) if rng.random() >= cfg.p_drop] or [rng.randrange(n_sents)]
        rng.shuffle(keep)
        views.append((keep, k % 3, k))
    return views


def aggregate_steps(trace, stats, numeric_only: bool) -> List[Dict]:
    text = trace.text
    lines = text.split("\n")
    starts, pos = [], 0
    for ln in lines:
        starts.append(pos)
        pos += len(ln) + 1
    buckets: Dict[int, List[int]] = {}
    prev = 0
    for i, e in enumerate(trace.char_ends):
        j = max(0, bisect_right(starts, max(e - 1, 0)) - 1)
        j = min(j, len(lines) - 1)
        buckets.setdefault(j, []).append(i)
        prev = e
    steps = []
    for j, idx in sorted(buckets.items()):
        use = [i for i in idx if any(c.isdigit() for c in trace.tokens[i])] if numeric_only else idx
        if not use:
            epi = alea = tot = float("nan")
        else:
            epi = float(np.mean(stats["epi"][use]))
            alea = float(np.mean(stats["alea"][use]))
            tot = float(np.mean(stats["total"][use]))
        steps.append({"line": lines[j], "epi": epi, "alea": alea, "total": tot, "n_tok": len(use)})
    return steps


def _summ(steps, key, how):
    v = np.array([s[key] for s in steps], float)
    v = v[~np.isnan(v)]
    if v.size == 0:
        return 0.0
    return float(v.max() if how == "max" else v.mean())


def run_pass(backend, ex: dict, question: str, ctx_idx: Sequence[int], cfg: Cfg, tag: str = "p1"):
    sents = [ex["sentences"][i] for i in ctx_idx]
    rng = random.Random(f"{cfg.seed}-{ex['id']}-{tag}")
    views = build_views(len(sents), cfg, rng)
    prompts = [build_prompt(question, [sents[i] for i in order], ins, exs) for order, ins, exs in views]
    trace = backend.greedy_trace(prompts[0], cfg.max_new_tokens)
    stats = backend.view_stats(prompts, trace)
    steps = aggregate_steps(trace, stats, cfg.numeric_only)
    res = PassResult(
        text=trace.text,
        pred=parse_number(trace.text),
        steps=steps,
        E=_summ(steps, "epi", cfg.agg),
        A=_summ(steps, "alea", cfg.agg),
        H0=float(np.mean(stats["h0"])) if len(stats["h0"]) else 0.0,
        ctx_idx=list(ctx_idx),
    )
    return res, prompts
