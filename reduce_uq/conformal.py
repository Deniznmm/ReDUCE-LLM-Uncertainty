"""Split-conformal intervals for numeric answers, with uncertainty-adaptive width."""
import math
from typing import Dict

import numpy as np


def _scale(pred, u, adaptive, eps=0.05):
    base = np.maximum(np.abs(pred), 1.0)
    return base * (eps + u) if adaptive else base


def calibrate(pred, gold, u, alpha=0.1, adaptive=True) -> float:
    s = np.abs(gold - pred) / _scale(pred, u, adaptive)
    n = len(s)
    level = min(1.0, math.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(s, level, method="higher"))


def evaluate(pred, gold, u, q, adaptive=True) -> Dict[str, float]:
    sc = _scale(pred, u, adaptive)
    lo, hi = pred - q * sc, pred + q * sc
    cov = (gold >= lo) & (gold <= hi)
    width = (hi - lo) / np.maximum(np.abs(gold), 1.0)
    res = {"coverage": float(cov.mean()), "median_rel_width": float(np.median(width)), "n": int(len(pred))}
    qs = np.quantile(u, [0.25, 0.5, 0.75])
    bins = np.digitize(u, qs)
    res["coverage_by_uncertainty_quartile"] = [float(cov[bins == b].mean()) if (bins == b).any() else float("nan")
                                               for b in range(4)]
    return res


def run_conformal(calib: Dict[str, np.ndarray], test: Dict[str, np.ndarray], alpha: float):
    out = {}
    for name, adaptive in [("constant-width", False), ("uncertainty-adaptive (ReDUCE)", True)]:
        q = calibrate(calib["pred"], calib["gold"], calib["u"], alpha, adaptive)
        out[name] = {"q": q, **evaluate(test["pred"], test["gold"], test["u"], q, adaptive)}
    return out
