#!/usr/bin/env python
"""End-to-end ReDUCE experiment.

  python run_experiment.py --backend mock --n 300                     # pipeline smoke test (no GPU)
  python run_experiment.py --backend hf --model Qwen/Qwen2.5-7B-Instruct --data data/finqa.jsonl
"""
import argparse
import json
import os
import time

import numpy as np

from reduce_uq.backends import HFBackend, MockBackend
from reduce_uq.baselines import baseline_scores
from reduce_uq.config import Cfg
from reduce_uq.conformal import run_conformal
from reduce_uq.data import load_jsonl, make_synthetic, save_jsonl, split_ids
from reduce_uq.decompose import run_pass
from reduce_uq.interventions import run_interventions, summarize
from reduce_uq.metrics import aurc, auroc, sel_acc
from reduce_uq.router import best_policies
from reduce_uq.utils import BM25, is_correct

try:
    from tqdm import tqdm
except ImportError:  # optional
    def tqdm(x, **_):
        return x


def collect(backend, exs, splits, cfg, skip_baselines, steps_path):
    recs, fout = [], open(steps_path, "w", encoding="utf-8")
    for ex in tqdm(exs, desc="examples"):
        order = BM25(ex["sentences"]).topk(ex["question"], cfg.ctx_k2)
        ctx1, ctx2 = sorted(order[:cfg.ctx_k1]), sorted(order[:cfg.ctx_k2])
        r1, prompts1 = run_pass(backend, ex, ex["question"], ctx1, cfg, "p1")
        r2, _ = run_pass(backend, ex, ex["question"], ctx2, cfg, "p2")
        base = {} if skip_baselines else baseline_scores(backend, prompts1, cfg)
        rec = dict(id=ex["id"], split=splits[ex["id"]], gold=ex["answer"], pred1=r1.pred, pred2=r2.pred,
                   c1=is_correct(r1.pred, ex["answer"]), c2=is_correct(r2.pred, ex["answer"]),
                   E1=r1.E, A1=r1.A, E2=r2.E, A2=r2.A, T1=r1.E + r1.A, T2=r2.E + r2.A, H1=r1.H0,
                   gold_in_ctx1=set(ex["gold_evidence"]) <= set(ctx1),
                   ambiguous=bool(ex.get("ambiguous", False)))
        if base:
            rec.update(sc1=base["sc"], ans_total=base["ans_total"], ans_epi=base["ans_epi"], ans_alea=base["ans_alea"])
        recs.append(rec)
        fout.write(json.dumps({"id": ex["id"], "pass1": r1.steps, "pass2": r2.steps,
                               "text1": r1.text, "text2": r2.text}, ensure_ascii=False) + "\n")
    fout.close()
    return recs


def arr(recs, split=None):
    rows = [r for r in recs if split is None or r["split"] == split]
    keys = [k for k in rows[0] if k not in ("id", "split")]
    return {k: np.array([r[k] for r in rows], dtype=float if k not in ("pred1", "pred2") else object) for k in keys}


def detection_table(d):
    err = 1 - d["c1"].astype(int)
    names = {"ReDUCE epistemic (step-level)": d["E1"], "ReDUCE aleatoric (step-level)": d["A1"],
             "ReDUCE total (E+A)": d["T1"], "mean token entropy (main view)": d["H1"]}
    if "sc1" in d:
        names.update({"self-consistency disagreement": d["sc1"], "answer-level total": d["ans_total"],
                      "answer-level epistemic": d["ans_epi"], "answer-level aleatoric": d["ans_alea"]})
    return {k: {"AUROC(error)": auroc(v, err), "AURC": aurc(v, err), "acc@80%cov": sel_acc(v, d["c1"], 0.8)}
            for k, v in names.items()}


def md_table(rows: dict, cols):
    s = "| method | " + " | ".join(cols) + " |\n|---|" + "---|" * len(cols) + "\n"
    for k, v in rows.items():
        s += f"| {k} | " + " | ".join(f"{v[c]:.3f}" if isinstance(v.get(c), float) else str(v.get(c, "")) for c in cols) + " |\n"
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["mock", "hf"], default="mock")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--data", default=None, help="JSONL path; omit to use synthetic data")
    ap.add_argument("--n", type=int, default=300, help="#synthetic examples")
    ap.add_argument("--out", default="out")
    ap.add_argument("--views", type=int, default=5)
    ap.add_argument("--ans_samples", type=int, default=4)
    ap.add_argument("--agg", default="max", choices=["max", "mean"])
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip_baselines", action="store_true")
    ap.add_argument("--no_interventions", action="store_true")
    ap.add_argument("--load_in_4bit", action="store_true")
    ap.add_argument("--no_chat", action="store_true")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    cfg = Cfg(n_views=a.views, ans_samples=a.ans_samples, agg=a.agg, alpha=a.alpha, seed=a.seed)
    exs = load_jsonl(a.data) if a.data else make_synthetic(a.n, a.seed)
    if not a.data:
        save_jsonl(exs, os.path.join(a.out, "synthetic.jsonl"))
    backend = (MockBackend(exs, a.seed) if a.backend == "mock" else
               HFBackend(a.model, use_chat=not a.no_chat, load_in_4bit=a.load_in_4bit))
    splits = split_ids(exs, a.seed)
    t0 = time.time()
    recs = collect(backend, exs, splits, cfg, a.skip_baselines, os.path.join(a.out, "steps.jsonl"))
    json.dump(recs, open(os.path.join(a.out, "records.json"), "w"), indent=1, default=float)

    allr, dev, cal, test = arr(recs), arr(recs, "dev"), arr(recs, "calib"), arr(recs, "test")
    results = {"config": cfg.to_dict(), "backend": a.backend, "n": len(recs),
               "acc_pass1": float(allr["c1"].mean()), "acc_pass2": float(allr["c2"].mean())}

    results["error_detection_test"] = detection_table(test)
    results["routing_test"] = best_policies(dev, test, cfg)

    ok = lambda d: np.array([p is not None for p in d["pred2"]])
    mc, mt = ok(cal), ok(test)
    sel = lambda d, m, k: np.array([x for x, g in zip(d[k], m) if g], float)
    cal_in = {"pred": sel(cal, mc, "pred2"), "gold": sel(cal, mc, "gold"), "u": sel(cal, mc, "T2")}
    tst_in = {"pred": sel(test, mt, "pred2"), "gold": sel(test, mt, "gold"), "u": sel(test, mt, "T2")}
    results["conformal_test"] = run_conformal(cal_in, tst_in, cfg.alpha)

    if not a.no_interventions:
        te_ids = {r["id"] for r in recs if r["split"] == "test"}
        results["interventions"] = summarize(run_interventions(backend, [e for e in exs if e["id"] in te_ids], cfg))

    results["runtime_s"] = time.time() - t0
    json.dump(results, open(os.path.join(a.out, "results.json"), "w"), indent=1, default=float)

    rep = f"# ReDUCE results ({a.backend}, n={len(recs)})\n\nAccuracy pass1 {results['acc_pass1']:.3f}, pass2 {results['acc_pass2']:.3f}\n\n"
    rep += "## Error detection (test)\n" + md_table(results["error_detection_test"], ["AUROC(error)", "AURC", "acc@80%cov"])
    rep += "\n## Routing (test; utility = +1 correct, -lambda wrong, 0 abstain, -cost per retrieval)\n"
    rep += md_table(results["routing_test"], ["utility", "accuracy_all", "answer_rate", "risk_answered", "retrieve_rate"])
    rep += "\n## Conformal intervals (test)\n" + md_table(results["conformal_test"], ["coverage", "median_rel_width", "n"])
    if "interventions" in results:
        rep += "\n## Interventions (paired deltas; expected pattern in 'expected')\n| intervention | n | expected | dE mean (p) | dA mean (p) |\n|---|---|---|---|---|\n"
        for k, v in results["interventions"].items():
            dE, dA = v["delta_epistemic"], v["delta_aleatoric"]
            rep += f"| {k} | {v['n']} | {', '.join(v['expected'])} | {dE.get('mean', float('nan')):+.3f} (p={dE.get('p', float('nan')):.3g}) | {dA.get('mean', float('nan')):+.3f} (p={dA.get('p', float('nan')):.3g}) |\n"
    open(os.path.join(a.out, "report.md"), "w", encoding="utf-8").write(rep)
    print(rep)


if __name__ == "__main__":
    main()
