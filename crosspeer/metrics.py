"""Ranking and detection metrics, group analyses and block bootstrap.

W is the within-slot ranking probability: for every service-slot that contains
both attack and benign sources, the probability that a uniformly chosen attack
source outranks a uniformly chosen benign source (ties count one half),
averaged over such service-slots. R-Prec is the expected fraction of attack
sources among the top |P| sources of a service-slot under random tie-breaking.
AP and AUROC pool all source-slots of the test period. Thresholded metrics use
the calibration threshold of each method with a strict exceedance rule.
"""
from __future__ import annotations

import numpy as np
import torch


def average_precision(scores: np.ndarray, labels: np.ndarray) -> float:
    y = labels.astype(bool)
    if y.sum() == 0:
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    s, yy = scores[order], y[order]
    last = np.r_[np.flatnonzero(np.diff(s)), s.size - 1]
    tp = np.cumsum(yy)[last].astype(np.float64)
    fp = (last + 1) - tp
    prec = tp / (tp + fp)
    rec = tp / tp[-1]
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    from scipy.stats import rankdata
    y = labels.astype(bool)
    npos, nneg = int(y.sum()), int((~y).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    r = rankdata(scores, method="average")
    return float((r[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def within_groups(scores: np.ndarray, labels: np.ndarray, groups: np.ndarray) -> dict:
    """Per mixed group: W_g, R_g, npos, nneg and the group id."""
    y = labels.astype(bool)
    o = np.lexsort((scores, groups))
    gs, ss, ys = groups[o], scores[o], y[o].astype(np.float64)
    n = gs.size
    if n == 0:
        return {"gid": np.zeros(0, np.int64), "W": np.zeros(0), "R": np.zeros(0),
                "npos": np.zeros(0), "nneg": np.zeros(0)}
    gflag = np.r_[True, gs[1:] != gs[:-1]]
    gstart = np.flatnonzero(gflag)
    gid_of = np.cumsum(gflag) - 1
    gsize = np.diff(np.r_[gstart, n])
    pos_in = np.arange(n) - gstart[gid_of]
    tflag = gflag | np.r_[True, ss[1:] != ss[:-1]]
    tstart = np.flatnonzero(tflag)
    tid = np.cumsum(tflag) - 1
    tend = np.r_[tstart[1:] - 1, n - 1]
    first_pos, last_pos = pos_in[tstart][tid], pos_in[tend][tid]
    avg_rank = (first_pos + last_pos) / 2.0 + 1.0
    ng = gstart.size
    npos = np.bincount(gid_of, weights=ys, minlength=ng)
    nneg = gsize - npos
    U = np.bincount(gid_of, weights=avg_rank * ys, minlength=ng) - npos * (npos + 1) / 2.0
    above = (gsize[gid_of] - 1) - last_pos
    tie = last_pos - first_pos + 1
    k = npos[gid_of]
    pin = np.clip((k - above) / tie, 0.0, 1.0)
    hits = np.bincount(gid_of, weights=pin * ys, minlength=ng)
    mixed = (npos > 0) & (nneg > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        W = U / (npos * nneg)
        R = hits / npos
    return {"gid": gs[gstart][mixed], "W": W[mixed], "R": R[mixed], "npos": npos[mixed], "nneg": nneg[mixed]}


def threshold_counts(scores: np.ndarray, labels: np.ndarray, tau: float) -> dict:
    y = labels.astype(bool)
    a = np.nan_to_num(scores, nan=-np.inf) > tau
    tp = int((a & y).sum()); fp = int((a & ~y).sum())
    fn = int((~a & y).sum()); tn = int((~a & ~y).sum())
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def rates(c: dict) -> dict:
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float("nan")
    fpr = fp / (fp + tn) if fp + tn else float("nan")
    return {"precision": prec, "recall": rec, "F1": f1, "FPR": fpr}


def evaluate(scores: np.ndarray, labels: np.ndarray, groups: np.ndarray, tau: float,
             slots: np.ndarray | None = None) -> dict:
    """``groups`` are service-slots; ``slots`` (optional) gives the network-wide slot of each row."""
    wg = within_groups(scores, labels, groups)
    c = threshold_counts(scores, labels, tau)
    out = {"AP": average_precision(scores, labels), "AUROC": auroc(scores, labels),
           "W": float(np.mean(wg["W"])) if wg["W"].size else float("nan"),
           "RPrec": float(np.mean(wg["R"])) if wg["R"].size else float("nan"),
           "mixed_groups": int(wg["W"].size), "threshold": float(tau), **c, **rates(c),
           "alerts": c["tp"] + c["fp"], "positives": c["tp"] + c["fn"]}
    if slots is not None:
        wn = within_groups(scores, labels, slots)
        out.update({"Wn": float(np.mean(wn["W"])) if wn["W"].size else float("nan"),
                    "RPn": float(np.mean(wn["R"])) if wn["R"].size else float("nan"),
                    "mixed_slots": int(wn["W"].size)})
    return out


def per_attack(scores, labels, groups, attack_type, names, tau) -> dict:
    res = {}
    y = labels.astype(bool)
    wg = within_groups(scores, labels, groups)
    gid_w = dict(zip(wg["gid"].tolist(), wg["W"].tolist()))
    for code in np.unique(attack_type[y]):
        if code < 1:
            continue
        pos = y & (attack_type == code)
        sel = pos | ~y
        grp_with = np.unique(groups[pos])
        ws = [gid_w[g] for g in grp_with.tolist() if g in gid_w]
        a = np.nan_to_num(scores[pos], nan=-np.inf) > tau
        res[str(names[code - 1])] = {"AP": average_precision(scores[sel], labels[sel]),
                                 "W": float(np.mean(ws)) if ws else float("nan"),
                                 "recall": float(a.mean()) if a.size else float("nan"),
                                 "positive_rows": int(pos.sum()), "mixed_groups": len(ws)}
    return res


GROUP_BUCKETS = [(1, 1, "1"), (2, 4, "2-4"), (5, 9, "5-9"), (10, 10**9, "10+")]


def by_group_size(scores, labels, groups) -> dict:
    wg = within_groups(scores, labels, groups)
    res = {}
    for lo, hi, name in GROUP_BUCKETS:
        m = (wg["npos"] >= lo) & (wg["npos"] <= hi)
        res[name] = {"W": float(wg["W"][m].mean()) if m.any() else float("nan"),
                     "RPrec": float(wg["R"][m].mean()) if m.any() else float("nan"), "groups": int(m.sum())}
    return res


def episode_minutes(slot: np.ndarray, svc: np.ndarray, labels: np.ndarray, groups: np.ndarray,
                    slot_seconds: float, gap_slots: int) -> np.ndarray:
    """Minutes since the onset of the attack episode at the same service; NaN outside episodes."""
    y = labels.astype(bool)
    out = np.full(slot.shape, np.nan)
    if not y.any():
        return out
    pg = np.unique(groups[y])
    # one (svc, slot) per positive group; rows are sorted so groups are non-decreasing
    if np.all(np.diff(groups) >= 0):
        idx = np.searchsorted(groups, pg)
    else:
        order = np.argsort(groups, kind="mergesort")
        idx = order[np.searchsorted(groups[order], pg)]
    g_svc, g_slot = svc[idx], slot[idx]
    o = np.lexsort((g_slot, g_svc))
    g_svc, g_slot, pg = g_svc[o], g_slot[o], pg[o]
    new_ep = np.r_[True, (g_svc[1:] != g_svc[:-1]) | (np.diff(g_slot) > gap_slots)]
    ep_id = np.cumsum(new_ep) - 1
    onset = g_slot[new_ep][ep_id]
    minutes = (g_slot - onset) * slot_seconds / 60.0
    lookup = dict(zip(pg.tolist(), minutes.tolist()))
    mask = np.isin(groups, pg)
    pos = np.searchsorted(pg_sorted := np.sort(pg), groups[mask])
    minutes_sorted = np.array([lookup[g] for g in pg_sorted.tolist()])
    out[mask] = minutes_sorted[pos]
    return out


def by_episode_time(scores, labels, groups, minutes, tau, edges) -> dict:
    y = labels.astype(bool)
    wg = within_groups(scores, labels, groups)
    ug, first = np.unique(groups, return_index=True)
    w_minutes = minutes[first][np.searchsorted(ug, wg["gid"])] if wg["gid"].size else np.zeros(0)
    res = {}
    a = np.nan_to_num(scores, nan=-np.inf) > tau
    for lo, hi in zip(edges[:-1], edges[1:]):
        rm = y & (minutes >= lo) & (minutes < hi)
        gm = (w_minutes >= lo) & (w_minutes < hi)
        res[f"{lo}-{hi}"] = {"recall": float(a[rm].mean()) if rm.any() else float("nan"),
                             "W": float(wg["W"][gm].mean()) if gm.any() else float("nan"),
                             "positive_rows": int(rm.sum()), "groups": int(gm.sum())}
    return res


# --------------------------------------------------------------------------- bootstrap
class BlockBootstrap:
    """Resample contiguous time blocks of the test period with replacement.

    Metrics are recomputed from per-block sufficient statistics or, for AP,
    from multiplicity weights applied to a fixed score order, so no replicate
    materialises duplicated rows.
    """

    def __init__(self, blocks: np.ndarray, n_boot: int, seed: int, device: torch.device):
        self.ub, self.block_idx = np.unique(blocks, return_inverse=True)
        nb = self.ub.size
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, nb, size=(n_boot, nb))
        self.C = np.zeros((n_boot, nb), dtype=np.float32)
        for r in range(n_boot):
            np.add.at(self.C[r], draws[r], 1.0)
        self.device = device
        self.n_boot = n_boot

    def _block_sums(self, values: np.ndarray, rows: np.ndarray | None = None) -> np.ndarray:
        idx = self.block_idx if rows is None else self.block_idx[rows]
        return np.bincount(idx, weights=values, minlength=self.ub.size)

    def replicate_W(self, wg: dict, group_block: np.ndarray) -> np.ndarray:
        sums = np.bincount(group_block, weights=wg["W"], minlength=self.ub.size)
        cnts = np.bincount(group_block, minlength=self.ub.size).astype(np.float64)
        num, den = self.C @ sums, self.C @ cnts
        return np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)

    def replicate_R(self, wg: dict, group_block: np.ndarray) -> np.ndarray:
        sums = np.bincount(group_block, weights=wg["R"], minlength=self.ub.size)
        cnts = np.bincount(group_block, minlength=self.ub.size).astype(np.float64)
        num, den = self.C @ sums, self.C @ cnts
        return np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)

    def replicate_rates(self, scores: np.ndarray, labels: np.ndarray, tau: float) -> dict:
        y = labels.astype(bool)
        a = np.nan_to_num(scores, nan=-np.inf) > tau
        tp = self.C @ self._block_sums((a & y).astype(np.float64))
        fp = self.C @ self._block_sums((a & ~y).astype(np.float64))
        fn = self.C @ self._block_sums((~a & y).astype(np.float64))
        tn = self.C @ self._block_sums((~a & ~y).astype(np.float64))
        with np.errstate(invalid="ignore", divide="ignore"):
            return {"recall": tp / (tp + fn), "FPR": fp / (fp + tn), "F1": 2 * tp / (2 * tp + fp + fn),
                    "precision": np.where(tp + fp > 0, tp / (tp + fp), 0.0)}

    @torch.no_grad()
    def replicate_AP(self, scores: np.ndarray, labels: np.ndarray, batch: int = 25) -> np.ndarray:
        order = np.argsort(-scores, kind="mergesort")
        s = scores[order]
        last = torch.as_tensor(np.r_[np.flatnonzero(np.diff(s)), s.size - 1], device=self.device)
        y = torch.as_tensor(labels[order].astype(np.float32), device=self.device)
        bidx = torch.as_tensor(self.block_idx[order], device=self.device)
        C = torch.as_tensor(self.C, device=self.device)
        out = []
        for i in range(0, self.n_boot, batch):
            w = C[i:i + batch][:, bidx]
            tp = torch.cumsum(w * y, dim=1)[:, last].double()
            fp = torch.cumsum(w * (1 - y), dim=1)[:, last].double()
            den = tp + fp
            prec = torch.where(den > 0, tp / den.clamp_min(1e-12), torch.zeros_like(den))
            rec = tp / tp[:, -1:].clamp_min(1e-12)
            drec = torch.diff(rec, dim=1, prepend=torch.zeros_like(rec[:, :1]))
            out.append((drec * prec).sum(1).cpu().numpy())
        return np.concatenate(out)


def ci(values: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    v = values[np.isfinite(values)]
    if v.size == 0:
        return float("nan"), float("nan")
    lo, hi = np.quantile(v, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)
