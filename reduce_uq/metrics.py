import numpy as np
from scipy.stats import rankdata


def auroc(score, label):
    """AUROC of `score` (higher = more uncertain) for detecting label==1 (errors)."""
    score, label = np.asarray(score, float), np.asarray(label, int)
    n1, n0 = label.sum(), (1 - label).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[label == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def aurc(score, error):
    """Area under the risk-coverage curve (lower is better)."""
    score, error = np.asarray(score, float), np.asarray(error, float)
    o = np.argsort(score, kind="stable")
    risk = np.cumsum(error[o]) / np.arange(1, len(o) + 1)
    return float(risk.mean())


def sel_acc(score, correct, coverage=0.8):
    score, correct = np.asarray(score, float), np.asarray(correct, float)
    k = max(1, int(round(coverage * len(score))))
    o = np.argsort(score, kind="stable")[:k]
    return float(correct[o].mean())
