"""Uncertainty-routed actions: answer / retrieve more evidence / abstain.

Policies are evaluated offline from two precomputed passes per example:
  pass 1 = cheap context (top-k1), pass 2 = enlarged context (top-k2, after 'retrieve').
action codes: 0 = abstain, 1 = answer with pass-1, 2 = answer with pass-2.
"""
import itertools
from typing import Dict

import numpy as np

from .config import Cfg


def _grid(x):
    q = np.unique(np.quantile(x, np.linspace(0, 1, 11)))
    return list(q) + [np.inf]


def evaluate(d: Dict[str, np.ndarray], act, ret, cfg: Cfg) -> Dict[str, float]:
    c1, c2 = d["c1"].astype(bool), d["c2"].astype(bool)
    u = np.where(act == 1, np.where(c1, 1.0, -cfg.wrong_penalty),
                 np.where(act == 2, np.where(c2, 1.0, -cfg.wrong_penalty), 0.0))
    u = u - cfg.cost_retrieve * ret
    answered = act > 0
    correct = np.where(act == 1, c1, np.where(act == 2, c2, False))
    return {"utility": float(u.mean()),
            "accuracy_all": float(correct.mean()),
            "answer_rate": float(answered.mean()),
            "risk_answered": float(1 - correct[answered].mean()) if answered.any() else 0.0,
            "retrieve_rate": float(ret.mean())}


# ---- policies ---------------------------------------------------------------------------
def pol_none(d, **_):
    n = len(d["c1"]);  return np.ones(n, int), np.zeros(n, bool)


def pol_always_retrieve(d, **_):
    n = len(d["c1"]);  return np.full(n, 2), np.ones(n, bool)


def pol_abstain_score(d, key="sc1", t=np.inf):
    act = np.where(d[key] >= t, 0, 1)
    return act, np.zeros(len(act), bool)


def pol_total(d, t1=np.inf, t2=np.inf):
    ret = d["T1"] >= t1
    act = np.where(ret, np.where(d["T2"] >= t2, 0, 2), 1)
    return act, ret


def pol_decomp(d, tE=np.inf, tA=np.inf):
    ret = d["E1"] >= tE
    act = np.where(ret, np.where(d["A2"] >= tA, 0, 2), np.where(d["A1"] >= tA, 0, 1))
    return act, ret


def best_policies(dev: Dict[str, np.ndarray], test: Dict[str, np.ndarray], cfg: Cfg) -> Dict[str, Dict]:
    out = {}
    out["answer_always (pass1)"] = {"params": {}, **evaluate(test, *pol_none(test), cfg)}
    out["retrieve_always (pass2)"] = {"params": {}, **evaluate(test, *pol_always_retrieve(test), cfg)}

    def tune(name, fn, grids):
        best, bp = -1e9, None
        for vals in itertools.product(*grids.values()):
            p = dict(zip(grids.keys(), vals))
            r = evaluate(dev, *fn(dev, **p), cfg)["utility"]
            if r > best:
                best, bp = r, p
        out[name] = {"params": {k: float(v) for k, v in bp.items()}, "dev_utility": float(best),
                     **evaluate(test, *fn(test, **bp), cfg)}

    if "sc1" in dev:
        tune("abstain on self-consistency", lambda d, t: pol_abstain_score(d, "sc1", t), {"t": _grid(dev["sc1"])})
    tune("total-uncertainty router", pol_total, {"t1": _grid(dev["T1"]), "t2": _grid(dev["T2"])})
    tune("ReDUCE decomposed router", pol_decomp, {"tE": _grid(dev["E1"]), "tA": _grid(dev["A1"])})
    return out
