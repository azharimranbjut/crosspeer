"""Source scores computed inside one or more service-slots.

For whitened residuals r_i, r_j of two distinct sources of the same service
and slot, the peer kernel is

    k(u, v) = 2 u'v / sqrt(D) + <uu' - I, vv' - I>_F / D,

and the leave-one-out score S_i averages k(r_i, r_j) over the other n - 1
sources. It is computed exactly from the group sums a = sum_j r_j and
M = sum_j r_j r_j' without forming the source graph:

    S_i = 2(r_i'a - e_i)/((n-1) sqrt(D))
          + (r_i'M r_i - e_i^2 - (n-2) e_i - tr M)/((n-1) D) + 1,   e_i = |r_i|^2.

Under benign whitened residuals the expected pair contribution is zero and the
variance of S_i shrinks like 1/(n-1), so S_i is multiplied by sqrt(n-1) to make
scores comparable across groups of different sizes.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from scipy import stats

KERNEL_NAMES = ["PeerKernel", "Signed", "Cosine", "Second", "Uncentered", "Inclusive"]
FUSED = {  # fused method -> (kernel component, uses size standardisation)
    "CrossPeer": ("PeerKernel", True),
    "CrossPeer-noStd": ("PeerKernelRaw", False),
    "CrossPeer-incl": ("Inclusive", True),
    "CrossPeer-uncent": ("Uncentered", True),
}
STREAM_METHODS = ["CrossPeer", "PeerKernel", "Energy", "Service", "Late", "Signed", "Cosine", "Second",
                  "Uncentered", "Inclusive", "CrossPeer-noStd", "CrossPeer-incl", "CrossPeer-uncent"]
COMPONENTS = ["PeerKernel", "PeerKernelRaw", "Signed", "Cosine", "Second", "Uncentered", "Inclusive",
              "Energy", "Service"]


def group_components(rt: torch.Tensor, gl: torch.Tensor, ng: torch.Tensor, size_std: bool = True) -> dict:
    """Kernel and energy components for rows ``rt`` with local group index ``gl`` and group sizes ``ng``."""
    G, D = ng.shape[0], rt.shape[1]
    sD = math.sqrt(D)
    e = (rt * rt).sum(1)
    a = torch.zeros(G, D, dtype=rt.dtype, device=rt.device).index_add_(0, gl, rt)
    M = torch.zeros(G, D, D, dtype=rt.dtype, device=rt.device).index_add_(0, gl, rt[:, :, None] * rt[:, None, :])
    trM = torch.zeros(G, dtype=rt.dtype, device=rt.device).index_add_(0, gl, e)[gl]
    n = ng[gl].to(rt.dtype)
    dot = (rt * a[gl]).sum(1)
    quad = (rt * torch.bmm(M[gl], rt[:, :, None]).squeeze(-1)).sum(1)
    peer = n >= 2
    nm1 = (n - 1).clamp_min(1)
    std = torch.sqrt(nm1) if size_std else torch.ones_like(nm1)
    zero = torch.zeros_like(e)
    P = torch.where(peer, (dot - e) / nm1, zero)
    S = torch.where(peer, 2 * (dot - e) / (nm1 * sD) + (quad - e * e - (n - 2) * e - trM) / (nm1 * D) + 1, zero)
    U = torch.where(peer, (quad - e * e) / (nm1 * D) + 2 * P / sD, zero)
    kappa = 2 * e / sD + (e * e - 2 * e + D) / D
    incl = ((n - 1) * S + kappa) / n
    nrm = rt.norm(dim=1, keepdim=True).clamp_min(1e-12)
    rn = rt / nrm
    an = torch.zeros(G, D, dtype=rt.dtype, device=rt.device).index_add_(0, gl, rn)
    Pc = torch.where(peer, ((rn * an[gl]).sum(1) - (rn * rn).sum(1)) / nm1, zero)
    svc = (a / ng[:, None].to(rt.dtype)).pow(2).sum(1)[gl]
    return {
        "PeerKernel": S * std,
        "PeerKernelRaw": S,
        "Signed": P * std,
        "Cosine": Pc * std,
        "Second": (S - 2 * P / sD) * std,
        "Uncentered": U * std,
        "Inclusive": incl * (torch.sqrt(n) if size_std else 1.0),
        "Energy": e,
        "Service": svc,
    }


class TailModel:
    """Empirical survival function with a generalised Pareto upper tail (shape >= 0)."""

    def __init__(self, scores: np.ndarray, tail_quantile: float = 0.95):
        s = np.sort(np.asarray(scores, dtype=np.float64))
        s = s[np.isfinite(s)]
        if s.size < 50:
            raise ValueError("Too few calibration scores to fit a tail model")
        self.n = s.size
        self.sorted = s
        self.u = float(np.quantile(s, tail_quantile))
        exc = s[s > self.u] - self.u
        self.p_u = (1.0 + np.count_nonzero(s >= self.u)) / (1.0 + self.n)
        xi, sigma = 0.0, float(exc.mean()) if exc.size else 1.0
        if exc.size >= 30:
            try:
                c, _, scale = stats.genpareto.fit(exc, floc=0.0)
                if np.isfinite(c) and np.isfinite(scale) and scale > 0 and c >= 0:
                    xi, sigma = float(c), float(scale)
            except Exception:  # noqa: BLE001
                pass
        self.xi, self.sigma = xi, max(sigma, 1e-12)
        self._t = None

    def _sorted_t(self, device):
        dtype = torch.float32 if device.type == "mps" else torch.float64
        if self._t is None or self._t.device != device:
            self._t = torch.as_tensor(self.sorted, dtype=dtype, device=device)
        return self._t

    def logsf(self, x: torch.Tensor) -> torch.Tensor:
        st = self._sorted_t(x.device)
        xd = x.to(st.dtype)
        ge = self.n - torch.searchsorted(st, xd.contiguous(), right=False)
        emp = torch.log((1.0 + ge.to(st.dtype)) / (1.0 + self.n))
        y = (xd - self.u).clamp_min(0)
        if self.xi > 1e-9:
            tail = -(1.0 / self.xi) * torch.log1p(self.xi * y / self.sigma)
        else:
            tail = -y / self.sigma
        tail = math.log(self.p_u) + tail
        return torch.where(xd > self.u, tail, emp).to(torch.float32)

    def summary(self) -> dict:
        return {"u": self.u, "xi": self.xi, "sigma": self.sigma, "p_u": self.p_u, "n": self.n}


class ScoreSpec:
    """Fixed calibration objects needed to turn components into method scores."""

    def __init__(self, tails: dict | None = None, late: tuple[float, float] | None = None):
        self.tails = tails or {}
        self.late = late

    def finalize(self, comp: dict, names: list[str]) -> dict:
        out = {}
        for name in names:
            if name in comp:
                out[name] = comp[name]
            elif name == "Late":
                sd_e, sd_s = self.late
                out[name] = comp["Energy"] / sd_e + comp["Service"] / sd_s
            elif name in FUSED:
                kern, _ = FUSED[name]
                out[name] = -self.tails[kern].logsf(comp[kern]) - self.tails["Energy"].logsf(comp["Energy"])
            else:
                raise KeyError(name)
        return out


def fit_score_spec(cal_components: dict[str, np.ndarray], tail_quantile: float) -> ScoreSpec:
    tails = {k: TailModel(cal_components[k], tail_quantile)
             for k in ("PeerKernel", "PeerKernelRaw", "Inclusive", "Uncentered", "Energy")}
    sd_e = float(np.std(cal_components["Energy"])) or 1.0
    sd_s = float(np.std(cal_components["Service"])) or 1.0
    return ScoreSpec(tails, (sd_e, sd_s))
