"""Unit tests and an end-to-end smoke test on mock data (no real data needed).

Run with ``python -m crosspeer selftest``. The smoke test checks that the
software runs; its numbers are meaningless and are written to a temporary
folder that is deleted afterwards.
"""
from __future__ import annotations

import copy
import math
import shutil
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from .config import load_config
from .metrics import average_precision, within_groups
from .scoring import TailModel, group_components


def _kernel(u, v):
    D = u.shape[0]
    return 2 * u @ v / math.sqrt(D) + ((u @ v) ** 2 - u @ u - v @ v + D) / D


def test_kernel_identity():
    rng = np.random.default_rng(0)
    sizes = [1, 2, 3, 7, 12]
    D = 6
    r = rng.normal(size=(sum(sizes), D))
    gl = np.repeat(np.arange(len(sizes)), sizes)
    comp = group_components(torch.as_tensor(r), torch.as_tensor(gl), torch.as_tensor(sizes), size_std=False)
    start = 0
    for g, n in enumerate(sizes):
        idx = range(start, start + n)
        for i in idx:
            others = [j for j in idx if j != i]
            if not others:
                assert abs(float(comp["PeerKernelRaw"][i])) < 1e-12
                continue
            S = np.mean([_kernel(r[i], r[j]) for j in others])
            P = np.mean([r[i] @ r[j] for j in others])
            U = np.mean([2 * r[i] @ r[j] / math.sqrt(D) + (r[i] @ r[j]) ** 2 / D for j in others])
            I = np.mean([_kernel(r[i], r[j]) for j in idx])
            assert abs(S - float(comp["PeerKernelRaw"][i])) < 1e-9, "kernel identity"
            assert abs(P - float(comp["Signed"][i])) < 1e-9, "signed peer"
            assert abs(U - float(comp["Uncentered"][i])) < 1e-9, "uncentered"
            assert abs(I - float(comp["Inclusive"][i])) < 1e-9, "inclusive"
            assert abs((S - 2 * P / math.sqrt(D)) - float(comp["Second"][i])) < 1e-9, "second moment"
        start += n
    std = group_components(torch.as_tensor(r), torch.as_tensor(gl), torch.as_tensor(sizes), size_std=True)
    n_row = np.array(sizes)[gl]
    expect = np.where(n_row > 1, comp["PeerKernelRaw"].numpy() * np.sqrt(np.maximum(n_row - 1, 1)), 0)
    assert np.allclose(std["PeerKernel"].numpy(), expect), "size standardisation"


def test_permutation():
    rng = np.random.default_rng(1)
    r = torch.as_tensor(rng.normal(size=(9, 5)))
    gl = torch.zeros(9, dtype=torch.long)
    ng = torch.tensor([9])
    a = group_components(r, gl, ng)["PeerKernel"]
    perm = torch.as_tensor(rng.permutation(9))
    b = group_components(r[perm], gl, ng)["PeerKernel"]
    assert torch.allclose(a[perm], b), "permutation equivariance"


def test_expectation():
    """Monte Carlo check of E[k(r_i, r_j)] = 2 d_i'd_j/sqrt(D) + (d_i'd_j)^2/D under unit noise."""
    rng = np.random.default_rng(2)
    D, n = 8, 400000
    di, dj = rng.normal(size=D), rng.normal(size=D)
    ri = di + rng.normal(size=(n, D))
    rj = dj + rng.normal(size=(n, D))
    dot = (ri * rj).sum(1)
    k = 2 * dot / math.sqrt(D) + (dot ** 2 - (ri ** 2).sum(1) - (rj ** 2).sum(1) + D) / D
    theory = 2 * di @ dj / math.sqrt(D) + (di @ dj) ** 2 / D
    se = k.std() / math.sqrt(n)
    assert abs(k.mean() - theory) < 5 * se, f"expectation {k.mean():.4f} vs {theory:.4f}"


def test_metrics():
    from sklearn.metrics import average_precision_score
    rng = np.random.default_rng(3)
    s = rng.integers(0, 5, 300).astype(float)   # many ties
    y = rng.random(300) < 0.3
    g = np.repeat(np.arange(30), 10)
    assert abs(average_precision(s, y) - average_precision_score(y, s)) < 1e-12, "AP"
    wg = within_groups(s, y, g)
    for gid, W, R in zip(wg["gid"], wg["W"], wg["R"]):
        m = g == gid
        ps, ns = s[m & y], s[m & ~y]
        brute = np.mean([(a > b) + 0.5 * (a == b) for a in ps for b in ns])
        assert abs(brute - W) < 1e-12, "W"
        k = len(ps)
        order_draws = []
        for _ in range(3000):
            jitter = rng.random(m.sum())
            o = np.lexsort((jitter, -s[m]))
            order_draws.append(y[m][o][:k].mean())
        assert abs(np.mean(order_draws) - R) < 0.03, "R-Prec"


def test_tail_model():
    rng = np.random.default_rng(4)
    cal = rng.gamma(2.0, 1.0, 50000)
    tm = TailModel(cal, 0.95)
    x = torch.linspace(0, 60, 2000, dtype=torch.float64)
    ls = tm.logsf(x).numpy()
    assert np.all(np.diff(ls) <= 1e-6), "log survival must not increase"
    emp = np.log((1 + (cal >= 2.0).sum()) / (1 + cal.size))
    assert abs(float(tm.logsf(torch.tensor([2.0], dtype=torch.float64))) - emp) < 1e-6, "empirical part"


def test_stream_causality():
    from .forecast import EMAState, Forecaster
    from .hierarchy import Hierarchy
    from .scoring import ScoreSpec
    from .stream import StreamData, run_stream
    from .whitening import Whitener
    rng = np.random.default_rng(5)
    rows = []
    for t in range(12):
        for s in range(3):
            for src in range(rng.integers(1, 5)):
                rows.append((t, s, src))
    rows = np.array(rows)
    m = len(rows)
    D = 4

    def make(x):
        h = Hierarchy(slot=rows[:, 0].astype(np.int32), svc=rows[:, 1].astype(np.int32),
                      src=rows[:, 2].astype(np.int32), n_flows=np.ones(m, np.int32), emb=x, label=np.zeros(m, bool),
                      attack_type=np.full(m, -1, np.int16), frac_attack=np.zeros(m, np.float32),
                      period=np.zeros(m, np.int8))
        h.x = x
        return h.finalize()

    x = rng.normal(size=(m, D)).astype(np.float32)
    dev = torch.device("cpu")
    fc = Forecaster("t", D, 2, B=torch.cat([torch.eye(D), torch.zeros(D + 2, D)]), b0=torch.zeros(D))
    wh = Whitener.identity(D, dev)

    def scores(xx):
        h = make(xx)
        sd = StreamData(h, dev)
        st = EMAState(3, D, [2, 8], torch.zeros(D), dev)
        res = run_stream(sd, st, 0, h.slot_ids.size, fc, wh, ScoreSpec(), names=["PeerKernel", "Energy"])
        return res["scores"]["Energy"].numpy(), h

    a, h = scores(x)
    x2 = x.copy()
    later = rows[:, 0] >= 7
    x2[later] += 5.0
    b, _ = scores(x2)
    early = h.slot < 7
    assert np.allclose(a[early], b[early]), "scores of earlier slots changed when later data changed"
    assert not np.allclose(a[~early], b[~early]), "later scores should change"


UNIT_TESTS = [test_kernel_identity, test_permutation, test_expectation, test_metrics, test_tail_model,
              test_stream_causality]


def smoke_overrides(tmp: Path, kind: str) -> dict:
    cfg = load_config(None)
    cfg.update({"dataset": kind, "raw_dir": str(tmp / "raw" / kind), "processed_dir": str(tmp / "processed"),
                "results_dir": str(tmp / "results"), "seeds": [0, 1], "device": "auto", "chunk_rows": 40000})
    cfg["encoder"]["max_fit_flows"] = 40000
    cfg["encoder"]["ae"]["epochs"] = 1
    cfg["forecast"]["prototypes"] = [4, 8]
    cfg["forecast"]["kmeans_restarts"] = 1
    cfg["forecast"]["kmeans_iters"] = 15
    cfg["baselines"]["iforest"]["n_estimators"] = 40
    cfg["baselines"]["knn"]["bank_size_cpu"] = 2000
    cfg["baselines"]["knn"]["bank_size_gpu"] = 2000
    cfg["baselines"]["ae_source"]["epochs"] = 2
    cfg["baselines"]["ae_flow"]["epochs"] = 1
    cfg["evaluation"]["bootstrap"] = 40
    cfg["evaluation"]["bootstrap_cpu"] = 40
    cfg["evaluation"]["group_size"]["repeats"] = 2
    cfg["evaluation"]["group_size"]["sizes"] = [1, 2, 5]
    cfg["split"]["min_pre_attack_minutes"] = 30
    return cfg


def smoke(keep: Path | None = None) -> None:
    from .data_io import prepare
    from .experiment import run_experiment
    from .mock_data import write_mock
    from .report import build_report
    tmp = Path(tempfile.mkdtemp(prefix="crosspeer_smoke_")) if keep is None else keep
    try:
        for kind in ("cicids2018", "cicids2017"):
            write_mock(tmp / "raw" / kind, kind, flows=60000 if kind == "cicids2018" else 50000, seed=1)
            cfg = smoke_overrides(tmp, kind)
            prepare(cfg, force=True)
            for s in cfg["seeds"]:
                run_experiment(copy.deepcopy(cfg), s, tag="main")
            c2 = copy.deepcopy(cfg)
            c2["slot_seconds"] = 120
            run_experiment(c2, 0, tag="sens__slot_seconds__120", light=True)
        values = build_report(tmp / "results")
        assert "C18.CP.W" in values and "C17.CP.W" in values, "manuscript values missing"
        tmpl = Path(__file__).resolve().parent.parent / "manuscript" / "CrossPeer_Manuscript_Revised.docx"
        if tmpl.exists():
            from .fill_manuscript import fill
            fill(tmpl, tmp / "results" / "manuscript_values.json", tmp / "filled.docx", tmp / "results")
    finally:
        if keep is None:
            shutil.rmtree(tmp, ignore_errors=True)


def main(quick: bool = True) -> int:
    failures = 0
    for t in UNIT_TESTS:
        t0 = time.time()
        try:
            t()
            print(f"PASS {t.__name__} ({time.time() - t0:.1f}s)")
        except Exception:  # noqa: BLE001
            failures += 1
            print(f"FAIL {t.__name__}")
            traceback.print_exc()
    try:
        t0 = time.time()
        smoke()
        print(f"PASS end-to-end smoke test on mock data ({time.time() - t0:.0f}s)")
    except Exception:  # noqa: BLE001
        failures += 1
        print("FAIL end-to-end smoke test")
        traceback.print_exc()
    print("All tests passed." if failures == 0 else f"{failures} test(s) failed.")
    return 1 if failures else 0
