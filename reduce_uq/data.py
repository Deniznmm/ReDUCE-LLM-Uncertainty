"""Data loading + a synthetic financial-QA generator for smoke tests.

JSONL schema (one example per line):
  {"id": "...", "question": "...", "sentences": ["evidence sentence 0", ...],
   "gold_evidence": [indices into sentences], "answer": <number>}
Synthetic examples additionally carry "company" and "meta" (used only by the mock backend).
"""
import json
import random
from typing import Dict, List


def load_jsonl(path: str) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def save_jsonl(rows, path: str):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def split_ids(examples, seed=0, frac=(0.3, 0.3, 0.4)) -> Dict[str, str]:
    """dev (tune router thresholds) / calib (conformal) / test."""
    rng = random.Random(seed)
    ids = [e["id"] for e in examples]
    rng.shuffle(ids)
    n = len(ids)
    a, b = int(frac[0] * n), int((frac[0] + frac[1]) * n)
    s = {}
    for i, k in enumerate(ids):
        s[k] = "dev" if i < a else ("calib" if i < b else "test")
    return s


NAMES = ["Zorix", "Velta", "Quanta", "Orbis", "Nimbus", "Helio", "Tarsa", "Kyron", "Lumen", "Pylon"]


def make_synthetic(n: int, seed: int = 0, p_ambiguous: float = 0.25) -> List[dict]:
    rng = random.Random(seed)
    out = []
    for i in range(n):
        co = f"{rng.choice(NAMES)}{i:04d}"
        a, d = rng.randint(80, 900), rng.randint(-60, 120)
        b, a0 = a + d, rng.randint(80, 900)
        amb = rng.random() < p_ambiguous
        gold = [f"{co} reported operating profit of {a} million in FY2025.",
                f"{co} reported operating profit of {b} million in FY2026."]
        if amb:
            gold.insert(0, f"{co} reported operating profit of {a0} million in FY2024.")
        x = lambda: rng.randint(100, 3000)
        dis = [
            f"{co} reported revenue of {x()} million in FY2026.",
            f"{co} reported operating expenses of {x()} million in FY2026.",
            f"{co} reported an operating margin of {rng.randint(3, 30)}% in FY2025.",
            f"{co} had {rng.randint(500, 20000)} employees at the end of FY2026.",
            f"{co} reported net income of {x()} million in FY2025.",
            f"{co} gave operating profit guidance of {x()} million for FY2027.",
            f"{co} reported research spending of {x()} million in FY2026.",
            f"{co} reported operating profit before restructuring of {x()} million in FY2026.",
            f"{co} reported operating profit from discontinued units of {x()} million in FY2025.",
        ]
        conf = [
            f"Analysts discussed the change in operating profit of {co} from FY2025 to FY2026 at length.",
            f"{co} management commented on the change in operating profit between FY2025 and FY2026 in the outlook.",
            f"The change in operating profit of {co} in FY2026 versus FY2025 was affected by one-off items.",
        ]
        dis += rng.sample(conf, rng.randint(0, 3))
        sents = gold + dis
        order = list(range(len(sents)))
        rng.shuffle(order)
        sents2 = [sents[j] for j in order]
        gold_idx = sorted(order.index(j) for j in range(len(gold)))
        q = (f"What was the change in operating profit of {co}, in millions?" if amb else
             f"What was the change in operating profit of {co} from FY2025 to FY2026, in millions?")
        out.append({"id": f"ex{i:05d}", "question": q, "sentences": sents2, "gold_evidence": gold_idx,
                    "answer": float(d), "ambiguous": amb, "company": co,
                    "meta": {"a": a, "b": b, "alt": (a - a0) if amb else None}})
    return out
