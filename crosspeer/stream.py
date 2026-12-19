"""Causal slot-by-slot processing with optional alert-gated history updates.

For every slot the service query is read from the history state *before* the
slot is added, so no forecast uses the slot it scores. With gating enabled, a
service history is updated only with the mean of sources whose score did not
exceed the calibrated threshold. If every source of a service is alerted for
``lockout`` consecutive active slots, the full mean is admitted once, which
bounds how long a legitimate regime change can stay unabsorbed.
"""
from __future__ import annotations

import numpy as np
import torch

from .forecast import EMAState, Forecaster
from .hierarchy import Hierarchy
from .scoring import ScoreSpec, group_components
from .whitening import Whitener


class StreamData:
    def __init__(self, H: Hierarchy, device: torch.device):
        self.H = H
        self.device = device
        self.x = torch.as_tensor(H.x, dtype=torch.float32, device=device)
        self.nflows = torch.as_tensor(H.n_flows, dtype=torch.int32, device=device)
        self.row_group = torch.as_tensor(H.row_group, dtype=torch.int64, device=device)
        self.g_svc = torch.as_tensor(H.g_svc.astype(np.int64), device=device)
        self.g_n = torch.as_tensor(H.g_n, dtype=torch.int64, device=device)
        self.g_z = torch.as_tensor(H.group_means(H.x), dtype=torch.float32, device=device)
        self.g_start = H.g_start
        self.g_end = H.g_end
        self.slot_gstart = H.slot_gstart
        self.dim = H.x.shape[1]

    def row_range(self, s_lo: int, s_hi: int) -> tuple[int, int]:
        if s_lo >= s_hi:
            return 0, 0
        g_lo, g_hi = int(self.slot_gstart[s_lo]), int(self.slot_gstart[s_hi])
        return int(self.g_start[g_lo]), int(self.g_end[g_hi - 1])


@torch.no_grad()
def run_stream(sd: StreamData, state: EMAState, s_lo: int, s_hi: int,
               forecaster: Forecaster | None = None, whitener: Whitener | None = None,
               spec: ScoreSpec | None = None, names: list[str] | None = None,
               gate: tuple[str, float] | None = None, lockout: int | None = None,
               collect_mask: np.ndarray | None = None, size_std: bool = True,
               global_frac: float | None = 0.05, global_min: int = 20) -> dict:
    """Process slots [s_lo, s_hi). Returns a dict with score tensors (row order) and/or collected data."""
    result: dict = {}
    if s_lo >= s_hi:
        return result
    dev = sd.device
    g_lo, g_hi = int(sd.slot_gstart[s_lo]), int(sd.slot_gstart[s_hi])
    r_lo, r_hi = sd.row_range(s_lo, s_hi)
    scoring = forecaster is not None
    if scoring:
        names = list(names or [])
        out = {n: torch.empty(r_hi - r_lo, dtype=torch.float32, device=dev) for n in names}
    if collect_mask is not None:
        local = collect_mask[g_lo:g_hi]
        pos = np.full(g_hi - g_lo, -1, dtype=np.int64)
        sel = np.flatnonzero(local)
        pos[sel] = np.arange(sel.size)
        kd = state.m.shape[1] * state.dim
        Qc = torch.empty(sel.size, kd, dtype=torch.float32, device=dev)
        Hc = torch.empty(sel.size, 2, dtype=torch.float32, device=dev)
        Zc = torch.empty(sel.size, sd.dim, dtype=torch.float32, device=dev)
        Gc = (sel + g_lo).astype(np.int64)
    sg = sd.slot_gstart
    gs, ge = sd.g_start, sd.g_end
    shift_slots = torch.zeros((), dtype=torch.int64, device=dev)
    for si in range(s_lo, s_hi):
        g0, g1 = int(sg[si]), int(sg[si + 1])
        r0, r1 = int(gs[g0]), int(ge[g1 - 1])
        svc = sd.g_svc[g0:g1]
        qmean, hist = state.query(svc)
        z = sd.g_z[g0:g1]
        if collect_mask is not None:
            lp = pos[g0 - g_lo:g1 - g_lo]
            m = lp >= 0
            if m.any():
                src_idx = torch.as_tensor(np.flatnonzero(m), device=dev)
                dst_idx = torch.as_tensor(lp[m], device=dev)
                Qc[dst_idx] = qmean[src_idx]
                Hc[dst_idx] = hist[src_idx]
                Zc[dst_idx] = z[src_idx]
        if scoring:
            bhat = forecaster.predict(qmean, hist)
            gl = sd.row_group[r0:r1] - g0
            x = sd.x[r0:r1]
            rt = whitener.apply(x - bhat[gl], sd.nflows[r0:r1])
            comp = group_components(rt, gl, sd.g_n[g0:g1], size_std)
            sc = spec.finalize(comp, names)
            for n in names:
                out[n][r0 - r_lo:r1 - r_lo] = sc[n]
            if gate is not None:
                gname, tau = gate
                alert = sc[gname] > tau
                keep = (~alert).to(torch.float32)
                if global_frac:
                    # many more alerts than calibration allows across the whole network: treat the slot as a
                    # network-wide benign shift and admit every source to the history (no host sync needed)
                    shift = alert.sum() > max(global_frac * (r1 - r0), float(global_min))
                    keep = torch.where(shift, torch.ones_like(keep), keep)
                    shift_slots += shift.to(torch.int64)
                G = g1 - g0
                cnt = torch.zeros(G, dtype=torch.float32, device=dev).index_add_(0, gl, keep)
                sx = torch.zeros(G, sd.dim, dtype=torch.float32, device=dev).index_add_(0, gl, x * keep[:, None])
                valid = cnt > 0
                zt = torch.where(valid[:, None], sx / cnt.clamp_min(1.0)[:, None], z)
                if lockout:
                    lk = torch.where(valid, torch.zeros_like(state.lock[svc]), state.lock[svc] + 1)
                    force = lk >= lockout
                    state.lock[svc] = torch.where(force, torch.zeros_like(lk), lk)
                    upd = valid | force
                else:
                    upd = valid
                state.update(svc, zt, upd)
                continue
        state.update(svc, z)
    if scoring:
        result["scores"] = out
        result["rows"] = (r_lo, r_hi)
        result["shift_slots"] = int(shift_slots)
    if collect_mask is not None:
        result["Q"], result["H"], result["Z"], result["G"] = Qc, Hc, Zc, Gc
    return result


def advance(sd: StreamData, state: EMAState, s_lo: int, s_hi: int) -> None:
    """Update the history through slots [s_lo, s_hi) without scoring."""
    run_stream(sd, state, s_lo, s_hi)
