"""Causal validity checks of the decomposition via interventions.

  add_gold  : add missing gold evidence  -> epistemic should DROP,  aleatoric unchanged
  drop_gold : remove gold evidence       -> epistemic should RISE,  aleatoric unchanged
  ambiguate : blur the question's period -> aleatoric should RISE,  epistemic unchanged
"""
import re
from typing import Dict, List

import numpy as np
from scipy.stats import wilcoxon

from .config import Cfg
from .decompose import run_pass
from .utils import BM25


def ambiguate(q: str) -> str:
    q = re.sub(r"\bFY\s?\d{4}\b", "the relevant period", q)
    return re.sub(r",?\s*in millions", "", q)


def run_interventions(backend, examples: List[dict], cfg: Cfg) -> Dict[str, List[tuple]]:
    out = {"add_gold": [], "drop_gold": [], "ambiguate": []}
    for ex in examples:
        order = BM25(ex["sentences"]).topk(ex["question"], cfg.ctx_k2)
        ctx = sorted(order[:cfg.ctx_k1])
        gold = set(ex["gold_evidence"])
        base, _ = run_pass(backend, ex, ex["question"], ctx, cfg, "p1")
        if gold - set(ctx):
            r, _ = run_pass(backend, ex, ex["question"], sorted(set(ctx) | gold), cfg, "iadd")
            out["add_gold"].append((base.E, base.A, r.E, r.A))
        if gold & set(ctx):
            keep = sorted([i for i in order if i not in gold][:cfg.ctx_k1])
            if keep:
                r, _ = run_pass(backend, ex, ex["question"], keep, cfg, "idrop")
                out["drop_gold"].append((base.E, base.A, r.E, r.A))
        if re.search(r"FY\s?\d{4}", ex["question"]):
            r, _ = run_pass(backend, ex, ambiguate(ex["question"]), ctx, cfg, "p1")
            out["ambiguate"].append((base.E, base.A, r.E, r.A))
    return out


def _stat(d: np.ndarray):
    if len(d) < 2:
        return {"mean": float(d.mean()) if len(d) else float("nan"), "dz": float("nan"), "p": float("nan")}
    try:
        p = float(wilcoxon(d, zero_method="wilcox").pvalue)
    except ValueError:  # all differences zero
        p = 1.0
    sd = d.std(ddof=1)
    return {"mean": float(d.mean()), "dz": float(d.mean() / sd) if sd > 0 else 0.0, "p": p}


def summarize(res: Dict[str, List[tuple]]) -> Dict[str, Dict]:
    expect = {"add_gold": ("epi down", "alea flat"), "drop_gold": ("epi up", "alea flat"),
              "ambiguate": ("epi flat", "alea up")}
    out = {}
    for k, rows in res.items():
        a = np.array(rows, float) if rows else np.zeros((0, 4))
        out[k] = {"n": int(len(a)), "expected": expect[k],
                  "delta_epistemic": _stat(a[:, 2] - a[:, 0]) if len(a) else {},
                  "delta_aleatoric": _stat(a[:, 3] - a[:, 1]) if len(a) else {}}
    return out
