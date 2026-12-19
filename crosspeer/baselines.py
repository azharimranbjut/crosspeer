"""Static comparison detectors applied to source descriptors.

All are fitted on benign source-slots of the fit period and use no service
history: static Mahalanobis distance, Isolation Forest, k-nearest-neighbour
distance and an autoencoder. A flow-level autoencoder whose error is
max-pooled per source-slot is computed in the experiment module.
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import IsolationForest

from .features import train_autoencoder
from .utils import log


def static_mahalanobis(x_fit: np.ndarray, x: np.ndarray, device: torch.device, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if x_fit.shape[0] > 500_000:
        x_fit = x_fit[rng.choice(x_fit.shape[0], 500_000, replace=False)]
    lw = LedoitWolf().fit(x_fit.astype(np.float64))
    prec = torch.as_tensor(np.linalg.pinv(lw.covariance_), dtype=torch.float32, device=device)
    mu = torch.as_tensor(lw.location_, dtype=torch.float32, device=device)
    out = []
    for i in range(0, x.shape[0], 1_000_000):
        d = torch.as_tensor(x[i:i + 1_000_000], device=device) - mu
        out.append(((d @ prec) * d).sum(1).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def isolation_forest(x_fit: np.ndarray, x: np.ndarray, cfg: dict, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if x_fit.shape[0] > cfg["max_fit"]:
        x_fit = x_fit[rng.choice(x_fit.shape[0], cfg["max_fit"], replace=False)]
    model = IsolationForest(n_estimators=cfg["n_estimators"], max_samples=cfg["max_samples"],
                            random_state=seed, n_jobs=-1).fit(x_fit)
    out = [(-model.score_samples(x[i:i + 500_000])).astype(np.float32) for i in range(0, x.shape[0], 500_000)]
    return np.concatenate(out) if out else np.zeros(0, np.float32)


@torch.no_grad()
def knn_distance(x_fit: np.ndarray, x: np.ndarray, k: int, bank_size: int, device: torch.device,
                 seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    bank = x_fit if x_fit.shape[0] <= bank_size else x_fit[rng.choice(x_fit.shape[0], bank_size, replace=False)]
    bank_t = torch.as_tensor(bank, dtype=torch.float32, device=device)
    step = 4096 if device.type != "cpu" else 2048
    out = []
    for i in range(0, x.shape[0], step):
        q = torch.as_tensor(x[i:i + step], dtype=torch.float32, device=device)
        d = torch.cdist(q, bank_t)
        out.append(d.topk(min(k, bank_t.shape[0]), largest=False).values.mean(1).cpu().numpy())
    return np.concatenate(out).astype(np.float32) if out else np.zeros(0, np.float32)


@torch.no_grad()
def autoencoder_scores(x_fit: np.ndarray, x: np.ndarray, cfg: dict, device: torch.device, seed: int) -> np.ndarray:
    mu, sd = x_fit.mean(0), x_fit.std(0) + 1e-6
    with torch.enable_grad():
        model = train_autoencoder((x_fit - mu) / sd, cfg["hidden"], cfg["bottleneck"], cfg["epochs"],
                                  cfg["batch_size"], cfg["lr"], device, seed, name="AE (source)")
    out = []
    for i in range(0, x.shape[0], 500_000):
        t = torch.as_tensor((x[i:i + 500_000] - mu) / sd, dtype=torch.float32, device=device)
        rec, _ = model(t)
        out.append(((rec - t) ** 2).mean(1).cpu().numpy())
    return np.concatenate(out).astype(np.float32) if out else np.zeros(0, np.float32)


def run_static_baselines(x: np.ndarray, fit_rows: np.ndarray, score_rows: np.ndarray, cfg: dict,
                         device: torch.device, seed: int, timer) -> dict[str, np.ndarray]:
    """Return {name: scores over all rows} with NaN outside ``score_rows``."""
    bc = cfg["baselines"]
    enabled = set(bc["enabled"])
    x_fit = x[fit_rows]
    xs = x[score_rows]
    res = {}

    def put(name, vals):
        full = np.full(x.shape[0], np.nan, dtype=np.float32)
        full[score_rows] = vals
        res[name] = full

    if "static" in enabled:
        with timer("baseline_static"):
            put("Static", static_mahalanobis(x_fit, xs, device, seed))
    if "iforest" in enabled:
        with timer("baseline_iforest"):
            put("IForest", isolation_forest(x_fit, xs, bc["iforest"], seed))
    if "knn" in enabled:
        bank = bc["knn"]["bank_size_gpu"] if device.type != "cpu" else bc["knn"]["bank_size_cpu"]
        with timer("baseline_knn"):
            put("kNN", knn_distance(x_fit, xs, bc["knn"]["k"], bank, device, seed))
    if "ae_source" in enabled:
        with timer("baseline_ae_source"):
            put("AE", autoencoder_scores(x_fit, xs, bc["ae_source"], device, seed))
    log("Static baselines done: " + ", ".join(res))
    return res
