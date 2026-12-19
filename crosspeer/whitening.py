"""Residual whitening with a Ledoit-Wolf covariance and flow-count variance scaling.

The centred second-moment term of the peer kernel compares outer products with
the identity matrix, which is the expected outer product of a benign residual
only after whitening. A source mean built from many flows is also less noisy
than one built from a single flow, so the whitened residual is divided by the
square root of the benign residual energy per dimension observed for sources
with a similar flow count.
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.covariance import LedoitWolf

from .utils import log


class Whitener:
    def __init__(self, mu: torch.Tensor, W: torch.Tensor, edges: list[int] | None, v: torch.Tensor | None,
                 name: str = "whitener", shrinkage: float | None = None):
        self.mu, self.W = mu, W
        self.edges = None if edges is None else torch.tensor(edges, dtype=torch.float32, device=mu.device)
        self.v = v
        self.name = name
        self.shrinkage = shrinkage

    @classmethod
    def identity(cls, dim: int, device: torch.device) -> "Whitener":
        return cls(torch.zeros(dim, device=device), torch.eye(dim, device=device), None, None, name="identity")

    @classmethod
    def fit(cls, R: np.ndarray, counts: np.ndarray, cfg: dict, device: torch.device, seed: int,
            use_cov: bool = True, count_scaling: bool = True) -> "Whitener":
        wc = cfg["whitening"]
        rng = np.random.default_rng(seed)
        if R.shape[0] > wc["max_fit_rows"]:
            sel = rng.choice(R.shape[0], wc["max_fit_rows"], replace=False)
            R, counts = R[sel], counts[sel]
        dim = R.shape[1]
        mu = R.mean(0)
        shrink = None
        if use_cov and wc["type"] == "ledoit_wolf":
            lw = LedoitWolf(assume_centered=False).fit(R.astype(np.float64))
            evals, evecs = np.linalg.eigh(lw.covariance_)
            evals = np.clip(evals, 1e-8 * max(evals.max(), 1e-12), None)
            W = (evecs * (1.0 / np.sqrt(evals))) @ evecs.T
            shrink = float(lw.shrinkage_)
        else:
            mu = np.zeros(dim)
            W = np.eye(dim)
        U = (R - mu) @ W.T
        edges = list(wc["count_edges"])
        v = None
        if count_scaling and wc.get("count_scaling", True):
            energy = (U ** 2).sum(1) / dim
            bins = np.clip(np.searchsorted(edges, counts, side="right") - 1, 0, len(edges) - 1)
            glob = float(energy.mean())
            v = np.full(len(edges), glob)
            for b in range(len(edges)):
                sel = bins == b
                if sel.sum() >= wc["min_bin_samples"]:
                    v[b] = float(energy[sel].mean())
            log("Count scaling (benign energy per dimension by flow-count bin): "
                + ", ".join(f"{edges[b]}+:{v[b]:.2f}" for b in range(len(edges))))
            v = torch.tensor(np.maximum(v, 1e-6), dtype=torch.float32, device=device)
        name = ("lw" if use_cov else "id") + ("+count" if v is not None else "")
        return cls(torch.tensor(mu, dtype=torch.float32, device=device),
                   torch.tensor(W, dtype=torch.float32, device=device),
                   edges if v is not None else None, v, name=name, shrinkage=shrink)

    def apply(self, r: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        u = (r - self.mu) @ self.W.T
        if self.v is not None:
            b = (torch.bucketize(counts.to(torch.float32), self.edges, right=True) - 1).clamp(0, self.edges.numel() - 1)
            u = u / torch.sqrt(self.v[b])[:, None]
        return u
