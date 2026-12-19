"""Flow -> source-slot -> service-slot hierarchy.

A *source-slot* (row) pools every flow that one source sends to one service in
one slot. A *group* is a service-slot: all rows that share a slot and a
service. Rows are sorted by (slot, service, source) so groups and slots are
contiguous ranges, which lets every later stage work on slices.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Hierarchy:
    slot: np.ndarray            # int32 (M,)
    svc: np.ndarray             # int32 (M,)
    src: np.ndarray             # int32 (M,)
    n_flows: np.ndarray         # int32 (M,)
    emb: np.ndarray             # float32 (M, d) mean flow embedding
    label: np.ndarray           # bool (M,)
    attack_type: np.ndarray     # int16 (M,), -1 for benign rows
    frac_attack: np.ndarray     # float32 (M,)
    period: np.ndarray          # int8 (M,)
    flow_max: dict = field(default_factory=dict)   # name -> float32 (M,), max of flow-level scores
    x: np.ndarray | None = None  # float32 (M, D) source descriptor
    # group / slot structure, filled by finalize()
    g_start: np.ndarray | None = None
    g_end: np.ndarray | None = None
    g_slot: np.ndarray | None = None
    g_svc: np.ndarray | None = None
    g_n: np.ndarray | None = None
    row_group: np.ndarray | None = None
    slot_gstart: np.ndarray | None = None   # (n_slots + 1,) group index where each present slot starts
    slot_ids: np.ndarray | None = None

    @property
    def n_rows(self) -> int:
        return int(self.slot.shape[0])

    @property
    def n_groups(self) -> int:
        return int(self.g_start.shape[0])

    def finalize(self) -> "Hierarchy":
        m = self.n_rows
        if m == 0:
            raise ValueError("Empty hierarchy")
        change = np.r_[True, (self.slot[1:] != self.slot[:-1]) | (self.svc[1:] != self.svc[:-1])]
        self.g_start = np.flatnonzero(change).astype(np.int64)
        self.g_end = np.r_[self.g_start[1:], m].astype(np.int64)
        self.g_n = (self.g_end - self.g_start).astype(np.int32)
        self.g_slot = self.slot[self.g_start]
        self.g_svc = self.svc[self.g_start]
        self.row_group = (np.cumsum(change) - 1).astype(np.int64)
        s_change = np.r_[True, self.g_slot[1:] != self.g_slot[:-1]]
        starts = np.flatnonzero(s_change)
        self.slot_gstart = np.r_[starts, self.n_groups].astype(np.int64)
        self.slot_ids = self.g_slot[starts]
        return self

    def group_means(self, values: np.ndarray) -> np.ndarray:
        sums = np.add.reduceat(values, self.g_start, axis=0)
        return (sums / self.g_n[:, None]).astype(np.float32)

    def subset(self, row_mask: np.ndarray) -> "Hierarchy":
        idx = np.flatnonzero(row_mask)
        sub = Hierarchy(
            slot=self.slot[idx], svc=self.svc[idx], src=self.src[idx], n_flows=self.n_flows[idx],
            emb=self.emb[idx], label=self.label[idx], attack_type=self.attack_type[idx],
            frac_attack=self.frac_attack[idx], period=self.period[idx],
            flow_max={k: v[idx] for k, v in self.flow_max.items()},
            x=None if self.x is None else self.x[idx])
        return sub.finalize()

    def slot_index_range(self, period_codes: tuple[int, ...]) -> tuple[int, int]:
        """Index range [a, b) into slot_ids covering the given contiguous periods."""
        g_period = self.period[self.g_start]
        s_period = g_period[self.slot_gstart[:-1]]
        sel = np.flatnonzero(np.isin(s_period, period_codes))
        if sel.size == 0:
            return 0, 0
        return int(sel[0]), int(sel[-1]) + 1


def build_hierarchy(slot: np.ndarray, svc: np.ndarray, src: np.ndarray, emb: np.ndarray,
                    is_attack: np.ndarray, attack_code: np.ndarray, n_codes: int,
                    period_fn, label_rule: str = "any",
                    flow_scores: dict | None = None) -> Hierarchy:
    order = np.lexsort((src, svc, slot))
    s_slot, s_svc, s_src = slot[order], svc[order], src[order]
    change = np.r_[True, (s_slot[1:] != s_slot[:-1]) | (s_svc[1:] != s_svc[:-1]) | (s_src[1:] != s_src[:-1])]
    starts = np.flatnonzero(change)
    m = starts.size
    n = np.diff(np.r_[starts, order.size]).astype(np.int32)
    emb_mean = (np.add.reduceat(emb[order], starts, axis=0) / n[:, None]).astype(np.float32)
    att = is_attack[order]
    n_att = np.add.reduceat(att.astype(np.int32), starts)
    frac = (n_att / n).astype(np.float32)
    label = n_att > 0 if label_rule == "any" else (2 * n_att >= n)
    seg = np.cumsum(change) - 1
    att_type = np.full(m, -1, dtype=np.int16)
    if att.any():
        codes = attack_code[order][att].astype(np.int64)
        segs = seg[att].astype(np.int64)
        key = segs * (n_codes + 1) + codes
        uk, cnt = np.unique(key, return_counts=True)
        useg, ucode = uk // (n_codes + 1), uk % (n_codes + 1)
        o = np.lexsort((-cnt, useg))
        first = np.r_[True, useg[o][1:] != useg[o][:-1]]
        att_type[useg[o][first]] = ucode[o][first].astype(np.int16)
    att_type[~label] = -1
    flow_max = {}
    for name, score in (flow_scores or {}).items():
        flow_max[name] = np.maximum.reduceat(score[order], starts).astype(np.float32)
    row_slot = s_slot[starts]
    h = Hierarchy(slot=row_slot.astype(np.int32), svc=s_svc[starts].astype(np.int32),
                  src=s_src[starts].astype(np.int32), n_flows=n, emb=emb_mean, label=label,
                  attack_type=att_type, frac_attack=frac, period=period_fn(row_slot), flow_max=flow_max)
    return h.finalize()
