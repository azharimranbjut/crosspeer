"""Cross-scale service forecasting.

Each service keeps bias-corrected exponentially weighted means of its past
slot means at several effective spans (2, 8 and 32 slots by default). The
history is counted in the service's own active slots, so intermittent services
are handled without imputation. A ridge regression predicts the current
service mean from the concatenated multi-scale query, two history-length
features and soft assignments to K-means prototypes of benign queries.
"""
from __future__ import annotations

import numpy as np
import torch

from .utils import log


class EMAState:
    def __init__(self, n_services: int, dim: int, spans: list[int], prior: torch.Tensor, device: torch.device):
        self.spans = list(spans)
        self.dim = dim
        self.device = device
        self.alpha = torch.tensor([2.0 / (s + 1.0) for s in spans], dtype=torch.float32, device=device)
        k = len(spans)
        self.m = torch.zeros(n_services, k, dim, dtype=torch.float32, device=device)
        self.w = torch.zeros(n_services, k, dtype=torch.float32, device=device)
        self.h = torch.zeros(n_services, dtype=torch.int32, device=device)
        self.lock = torch.zeros(n_services, dtype=torch.int32, device=device)
        self.prior = prior.to(device=device, dtype=torch.float32)
        self.hist_cap = float(max(spans))

    def clone(self) -> "EMAState":
        new = EMAState.__new__(EMAState)
        new.__dict__.update(self.__dict__)
        new.m, new.w, new.h, new.lock = self.m.clone(), self.w.clone(), self.h.clone(), self.lock.clone()
        return new

    def query(self, svc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        m, w = self.m[svc], self.w[svc]
        mean = torch.where(w[..., None] > 0, m / w.clamp_min(1e-12)[..., None], self.prior)
        h = self.h[svc].to(torch.float32)
        hist = torch.stack([(h == 0).to(torch.float32), h.clamp(max=self.hist_cap) / self.hist_cap], dim=1)
        return mean.reshape(svc.shape[0], -1), hist

    def update(self, svc: torch.Tensor, z: torch.Tensor, mask: torch.Tensor | None = None) -> None:
        """Update services ``svc`` (unique) with new slot means ``z``; rows with mask False are kept."""
        a = self.alpha
        m_old, w_old = self.m[svc], self.w[svc]
        m_new = (1 - a)[None, :, None] * m_old + a[None, :, None] * z[:, None, :]
        w_new = (1 - a)[None, :] * w_old + a[None, :]
        if mask is None:
            self.m[svc], self.w[svc] = m_new, w_new
            self.h[svc] += 1
        else:
            self.m[svc] = torch.where(mask[:, None, None], m_new, m_old)
            self.w[svc] = torch.where(mask[:, None], w_new, w_old)
            self.h[svc] += mask.to(torch.int32)


class Forecaster:
    """Ridge forecaster on selected spans, history features and prototype weights; or a fixed prior."""

    def __init__(self, name: str, dim: int, n_spans: int, span_idx: list[int] | None = None,
                 centroids: torch.Tensor | None = None, bandwidth: float | None = None,
                 B: torch.Tensor | None = None, b0: torch.Tensor | None = None,
                 use_hist: bool = True, prior: torch.Tensor | None = None):
        self.name = name
        self.dim = dim
        self.n_spans = n_spans
        self.span_idx = list(range(n_spans)) if span_idx is None else list(span_idx)
        self.centroids = centroids
        self.bandwidth = bandwidth
        self.B, self.b0 = B, b0
        self.use_hist = use_hist
        self.prior = prior
        self.k = 0 if centroids is None else int(centroids.shape[0])

    @property
    def is_prior(self) -> bool:
        return self.B is None

    def select(self, qmean: torch.Tensor) -> torch.Tensor:
        g = qmean.shape[0]
        return qmean.view(g, self.n_spans, self.dim)[:, self.span_idx, :].reshape(g, -1)

    def features(self, qmean: torch.Tensor, hist: torch.Tensor) -> torch.Tensor:
        q = self.select(qmean)
        parts = [q]
        if self.use_hist:
            parts.append(hist)
        if self.centroids is not None:
            d2 = torch.cdist(q, self.centroids).pow(2)
            parts.append(torch.softmax(-d2 / self.bandwidth, dim=1))
        return torch.cat(parts, dim=1)

    def predict(self, qmean: torch.Tensor, hist: torch.Tensor) -> torch.Tensor:
        if self.is_prior:
            return self.prior.expand(qmean.shape[0], self.dim)
        return self.features(qmean, hist) @ self.B + self.b0


def kmeans(x: torch.Tensor, k: int, iters: int, restarts: int, seed: int) -> tuple[torch.Tensor, float]:
    """K-means++ initialisation and Lloyd iterations; best of several restarts by inertia."""
    n = x.shape[0]
    k = min(k, n)
    best_c, best_inertia = None, float("inf")
    rng = np.random.default_rng(seed)
    for _ in range(restarts):
        first = int(rng.integers(n))
        cents = [x[first]]
        d2 = ((x - x[first]) ** 2).sum(1)
        for _ in range(1, k):
            p = d2.double().cpu().numpy()
            total = p.sum()
            idx = int(rng.integers(n)) if total <= 0 else int(rng.choice(n, p=p / total))
            cents.append(x[idx])
            d2 = torch.minimum(d2, ((x - x[idx]) ** 2).sum(1))
        c = torch.stack(cents)
        prev = None
        for _ in range(iters):
            dist = torch.cdist(x, c).pow(2)
            assign = dist.argmin(1)
            if prev is not None and torch.equal(assign, prev):
                break
            prev = assign
            sums = torch.zeros_like(c).index_add_(0, assign, x)
            cnt = torch.bincount(assign, minlength=k).to(x.dtype)
            empty = cnt == 0
            c = torch.where(empty[:, None], c, sums / cnt.clamp_min(1)[:, None])
            if empty.any():
                far = dist.min(1).values.argsort(descending=True)[: int(empty.sum())]
                c[empty] = x[far]
        inertia = float(torch.cdist(x, c).pow(2).min(1).values.sum())
        if inertia < best_inertia:
            best_c, best_inertia = c.clone(), inertia
    return best_c, best_inertia


def _bandwidth(c: torch.Tensor) -> float:
    if c.shape[0] < 2:
        return 1.0
    pair = torch.cdist(c, c).pow(2)
    pair.fill_diagonal_(float("inf"))
    return max(float(pair.min(1).values.median()), 1e-9)


def fit_ridge(fc: Forecaster, Q: torch.Tensor, H: torch.Tensor, Z: torch.Tensor, alpha: float,
              chunk: int = 200_000) -> Forecaster:
    """Closed-form ridge with an unpenalised intercept, accumulated in float64."""
    n = Q.shape[0]
    feat_dim = fc.features(Q[:2], H[:2]).shape[1]
    D = Z.shape[1]
    dev = Q.device if Q.device.type != "mps" else torch.device("cpu")
    s_p = torch.zeros(feat_dim, dtype=torch.float64, device=dev)
    s_z = torch.zeros(D, dtype=torch.float64, device=dev)
    s_pp = torch.zeros(feat_dim, feat_dim, dtype=torch.float64, device=dev)
    s_pz = torch.zeros(feat_dim, D, dtype=torch.float64, device=dev)
    for i in range(0, n, chunk):
        phi = fc.features(Q[i:i + chunk], H[i:i + chunk]).to(dev).double()
        z = Z[i:i + chunk].to(dev).double()
        s_p += phi.sum(0)
        s_z += z.sum(0)
        s_pp += phi.T @ phi
        s_pz += phi.T @ z
    mp, mz = s_p / n, s_z / n
    c_pp = s_pp - n * torch.outer(mp, mp)
    c_pz = s_pz - n * torch.outer(mp, mz)
    eye = torch.eye(feat_dim, dtype=torch.float64, device=dev)
    B = torch.linalg.solve(c_pp + alpha * eye, c_pz)
    b0 = mz - mp @ B
    fc.B, fc.b0 = B.to(torch.float32).to(Q.device), b0.to(torch.float32).to(Q.device)
    return fc


@torch.no_grad()
def forecast_mse(fc: Forecaster, Q: torch.Tensor, H: torch.Tensor, Z: torch.Tensor, chunk: int = 200_000) -> float:
    total, n = 0.0, Q.shape[0]
    for i in range(0, n, chunk):
        pred = fc.predict(Q[i:i + chunk], H[i:i + chunk])
        total += float(((pred - Z[i:i + chunk]) ** 2).mean(1).sum())
    return total / max(1, n)


@torch.no_grad()
def fit_forecasters(Qf, Hf, Zf, Qv, Hv, Zv, dim: int, spans: list[int], cfg: dict, seed: int,
                    device: torch.device) -> tuple[dict, dict]:
    """Fit the candidate forecasters, select the prototype count on validation error.

    Returns ``(models, table)`` where models has keys ``selected``, ``no_proto``, ``short`` and
    ``prior`` and table records the validation error of every candidate.
    """
    fcfg = cfg["forecast"]
    n_spans = len(spans)
    use_hist = bool(fcfg.get("history_features", True))
    prior = Zf.mean(0)
    table = {}
    models = {}
    pri = Forecaster("prior", dim, n_spans, prior=prior)
    table["prior"] = forecast_mse(pri, Qv, Hv, Zv)
    models["prior"] = pri
    short = fit_ridge(Forecaster("short", dim, n_spans, span_idx=[0], use_hist=use_hist), Qf, Hf, Zf,
                      fcfg["ridge_alpha"])
    table["short"] = forecast_mse(short, Qv, Hv, Zv)
    models["short"] = short
    nop = fit_ridge(Forecaster("multi", dim, n_spans, use_hist=use_hist), Qf, Hf, Zf, fcfg["ridge_alpha"])
    table["multi"] = forecast_mse(nop, Qv, Hv, Zv)
    models["no_proto"] = nop
    rng = np.random.default_rng(seed)
    n = Qf.shape[0]
    sub = rng.choice(n, size=min(n, fcfg["kmeans_max_samples"]), replace=False)
    qsub = Qf[torch.as_tensor(np.sort(sub), device=Qf.device)]
    best_name, best_err = None, float("inf")
    for k in fcfg["prototypes"]:
        if int(k) == 0:
            cand, err = nop, table["multi"]
            name = "multi"
        else:
            cents, _ = kmeans(qsub, int(k), fcfg["kmeans_iters"], fcfg["kmeans_restarts"], seed)
            cand = Forecaster(f"proto{k}", dim, n_spans, centroids=cents, bandwidth=_bandwidth(cents),
                              use_hist=use_hist)
            fit_ridge(cand, Qf, Hf, Zf, fcfg["ridge_alpha"])
            err = forecast_mse(cand, Qv, Hv, Zv)
            name = f"proto{k}"
            table[name] = err
        if err < best_err - 1e-12:
            best_name, best_err, models["selected"] = name, err, cand
    log("Validation forecast MSE: " + ", ".join(f"{k}={v:.5f}" for k, v in table.items())
        + f" -> selected {best_name}")
    table["selected"] = best_name
    return models, table
