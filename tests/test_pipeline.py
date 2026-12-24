"""Smoke / property tests. Run: python -m tests.test_pipeline  (from the project root)."""
import numpy as np

from reduce_uq.backends import MockBackend, mi_decompose
from reduce_uq.config import Cfg
from reduce_uq.conformal import run_conformal
from reduce_uq.data import make_synthetic
from reduce_uq.decompose import run_pass
from reduce_uq.metrics import auroc
from reduce_uq.utils import BM25, is_correct, parse_number


def test_parse():
    assert parse_number("Step 1: x\nAnswer: 1,234.5 million") == 1234.5
    assert parse_number("Answer: (45)") == -45
    assert parse_number("Answer: -3") == -3
    assert parse_number("no answer here") is None
    assert is_correct(100.5, 100) and not is_correct(110, 100)


def test_mi_properties():
    # identical peaked views -> zero epistemic, zero aleatoric
    P = np.tile(np.array([0.98, 0.01, 0.01]), (4, 2, 1))
    t, a, e = mi_decompose(P)
    assert np.allclose(e, 0) and a.max() < 0.2
    # identical flat views -> aleatoric only
    P = np.full((4, 2, 4), 0.25)
    t, a, e = mi_decompose(P)
    assert np.allclose(e, 0) and np.allclose(a, np.log(4))
    # disagreeing peaked views -> epistemic only
    P = np.zeros((2, 1, 2)); P[0, 0, 0] = 1; P[1, 0, 1] = 1
    t, a, e = mi_decompose(P + 1e-12)
    assert e[0] > 0.6 and a[0] < 1e-6


def test_pipeline_mock():
    cfg = Cfg()
    exs = make_synthetic(120, seed=1)
    be = MockBackend(exs)
    rows = []
    for ex in exs:
        order = BM25(ex["sentences"]).topk(ex["question"], cfg.ctx_k2)
        ctx = sorted(order[:cfg.ctx_k1])
        r, _ = run_pass(be, ex, ex["question"], ctx, cfg)
        rows.append((r.E, r.A, set(ex["gold_evidence"]) <= set(ctx), ex["ambiguous"],
                     is_correct(r.pred, ex["answer"])))
    E, A, g, amb, c = map(np.array, zip(*rows))
    # decomposition validity on the mock: missing evidence -> epistemic, ambiguity -> aleatoric
    assert E[~g & ~amb].mean() > E[g & ~amb].mean() + 0.1
    assert A[amb & g].mean() > A[~amb & g].mean() + 0.1
    assert auroc(E + A, (~c).astype(int)) > 0.7


def test_conformal_coverage():
    rng = np.random.default_rng(0)
    n = 4000
    pred = rng.uniform(50, 500, n)
    u = rng.uniform(0, 1, n)
    gold = pred + rng.normal(0, 1, n) * pred * (0.05 + u) * 0.5
    c = {"pred": pred[:2000], "gold": gold[:2000], "u": u[:2000]}
    t = {"pred": pred[2000:], "gold": gold[2000:], "u": u[2000:]}
    out = run_conformal(c, t, 0.1)
    assert out["uncertainty-adaptive (ReDUCE)"]["coverage"] > 0.87


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
