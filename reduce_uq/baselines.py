"""Answer-level baselines: self-consistency and answer-level MI decomposition (no step structure)."""
from typing import Dict, Sequence

import numpy as np

from .backends import _ent, mi_decompose
from .config import Cfg
from .utils import cluster_numbers, parse_number


def baseline_scores(backend, prompts: Sequence[str], cfg: Cfg) -> Dict[str, float]:
    K = len(prompts)
    answers = []
    for p in prompts:
        txt = backend.sample_answers(p, cfg.ans_samples, cfg.temperature, cfg.max_new_tokens)
        answers.append([parse_number(t) for t in txt])
    flat = [a for row in answers for a in row]
    ids = np.array(cluster_numbers(flat))
    uniq = sorted(set(ids.tolist()))
    col = {u: j for j, u in enumerate(uniq)}
    P = np.zeros((K, 1, len(uniq)))
    for k in range(K):
        row = ids[k * cfg.ans_samples:(k + 1) * cfg.ans_samples]
        for u in row:
            P[k, 0, col[int(u)]] += 1.0 / len(row)
    total, alea, epi = mi_decompose(P)
    # self-consistency: disagreement within the main view
    main = ids[:cfg.ans_samples]
    agree = np.bincount(main + 1).max() / len(main)
    return {"sc": float(1.0 - agree), "ans_total": float(total[0]),
            "ans_alea": float(alea[0]), "ans_epi": float(epi[0])}
