"""Flow feature transform and flow encoders (PCA or autoencoder).

All statistics are estimated on benign flows of the fit period only.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .utils import log


def signed_log(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x))


class FlowTransform:
    """Signed log, robust centring and scaling, clipping and median imputation."""

    def __init__(self, clip: float = 8.0):
        self.clip = clip
        self.keep: np.ndarray | None = None
        self.center: np.ndarray | None = None
        self.scale: np.ndarray | None = None
        self.names: list[str] = []

    def fit(self, x: np.ndarray, names: list[str]) -> "FlowTransform":
        y = signed_log(x.astype(np.float64))
        med = np.nanmedian(y, axis=0)
        q75, q25 = np.nanpercentile(y, [75, 25], axis=0)
        iqr = q75 - q25
        std = np.nanstd(y, axis=0)
        scale = np.where(iqr > 1e-6, iqr / 1.349, std)
        keep = np.isfinite(med) & np.isfinite(scale) & (scale > 1e-6)
        self.keep = np.flatnonzero(keep)
        self.center = med[keep].astype(np.float32)
        self.scale = scale[keep].astype(np.float32)
        self.names = [names[i] for i in self.keep]
        dropped = [names[i] for i in np.flatnonzero(~keep)]
        log(f"Flow transform keeps {len(self.names)} of {len(names)} features; constant or empty: {dropped}")
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        y = signed_log(x[:, self.keep].astype(np.float32))
        y = (y - self.center) / self.scale
        y = np.nan_to_num(y, nan=0.0, posinf=self.clip, neginf=-self.clip)
        return np.clip(y, -self.clip, self.clip).astype(np.float32)


class PCAEncoder:
    def __init__(self, dim: int):
        self.dim = dim
        self.mean: torch.Tensor | None = None
        self.components: torch.Tensor | None = None
        self.explained: float = float("nan")

    def fit(self, y: np.ndarray, device: torch.device) -> "PCAEncoder":
        t = torch.as_tensor(y, dtype=torch.float64)
        self.mean = t.mean(0)
        c = t - self.mean
        cov = c.T @ c / max(1, c.shape[0] - 1)
        evals, evecs = torch.linalg.eigh(cov)
        order = torch.argsort(evals, descending=True)
        evals, evecs = evals[order], evecs[:, order]
        dim = min(self.dim, evecs.shape[1])
        self.components = evecs[:, :dim].to(torch.float32).to(device)
        self.mean = self.mean.to(torch.float32).to(device)
        self.explained = float(evals[:dim].sum() / evals.clamp_min(0).sum())
        log(f"PCA encoder: {dim} components explain {100 * self.explained:.1f}% of benign variance")
        return self

    @torch.no_grad()
    def encode(self, y: np.ndarray, device: torch.device, batch: int = 1_000_000) -> np.ndarray:
        out = []
        for i in range(0, y.shape[0], batch):
            t = torch.as_tensor(y[i:i + batch], device=device)
            out.append(((t - self.mean) @ self.components).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, self.components.shape[1]), np.float32)


class MLPAutoencoder(nn.Module):
    def __init__(self, n_in: int, hidden: list[int], bottleneck: int):
        super().__init__()
        enc, dims = [], [n_in] + list(hidden)
        for a, b in zip(dims[:-1], dims[1:]):
            enc += [nn.Linear(a, b), nn.GELU()]
        enc.append(nn.Linear(dims[-1], bottleneck))
        dec, rdims = [], [bottleneck] + list(reversed(hidden))
        for a, b in zip(rdims[:-1], rdims[1:]):
            dec += [nn.Linear(a, b), nn.GELU()]
        dec.append(nn.Linear(rdims[-1], n_in))
        self.encoder = nn.Sequential(*enc)
        self.decoder = nn.Sequential(*dec)

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z), z


def train_autoencoder(y: np.ndarray, hidden: list[int], bottleneck: int, epochs: int, batch_size: int,
                      lr: float, device: torch.device, seed: int, weight_decay: float = 1e-5,
                      name: str = "AE") -> MLPAutoencoder:
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    model = MLPAutoencoder(y.shape[1], hidden, bottleneck).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    data = torch.as_tensor(y, dtype=torch.float32)
    n = data.shape[0]
    steps = max(1, epochs * ((n + batch_size - 1) // batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(n, generator=g)
        total = 0.0
        for i in range(0, n, batch_size):
            xb = data[perm[i:i + batch_size]].to(device, non_blocking=True)
            rec, _ = model(xb)
            loss = ((rec - xb) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += float(loss.detach()) * xb.shape[0]
        log(f"  {name} epoch {ep + 1}/{epochs}: train MSE {total / n:.4f}")
    model.eval()
    return model


@torch.no_grad()
def ae_embed_and_error(model: MLPAutoencoder, y: np.ndarray, device: torch.device,
                       batch: int = 500_000) -> tuple[np.ndarray, np.ndarray]:
    embs, errs = [], []
    for i in range(0, y.shape[0], batch):
        t = torch.as_tensor(y[i:i + batch], device=device)
        rec, z = model(t)
        embs.append(z.cpu().numpy())
        errs.append(((rec - t) ** 2).mean(1).cpu().numpy())
    if not embs:
        return np.zeros((0, model.encoder[-1].out_features), np.float32), np.zeros(0, np.float32)
    return np.concatenate(embs).astype(np.float32), np.concatenate(errs).astype(np.float32)
