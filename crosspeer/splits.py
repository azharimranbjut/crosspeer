"""Chronological, leakage-aware partition of a capture into fit, validation,
calibration and test periods.

In the automatic mode the earliest substantial attack interval (after merging
attack flows separated by less than ``merge_gap_minutes``) defines the end of
the pre-attack period, minus a guard band. Benign flows before that point are
split chronologically (by flow count) into fit, validation and calibration
periods. Everything from the guard band onward is the test period. Every
period boundary is snapped to a slot boundary so that each slot belongs to one
period only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .utils import log

PERIODS = {0: "fit", 1: "val", 2: "cal", 3: "test", 4: "excluded"}


def attack_intervals(ts: np.ndarray, is_attack: np.ndarray, merge_gap_s: float, min_flows: int):
    t = np.sort(ts[is_attack])
    if t.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(t) > merge_gap_s)
    starts = np.r_[0, breaks + 1]
    ends = np.r_[breaks, t.size - 1]
    return [(float(t[s]), float(t[e]), int(e - s + 1)) for s, e in zip(starts, ends) if e - s + 1 >= min_flows]


def _parse_time(value) -> float | None:
    if value in (None, "", "null"):
        return None
    return float((pd.Timestamp(value) - pd.Timestamp("1970-01-01")).total_seconds())


def make_split(ts: np.ndarray, is_attack: np.ndarray, t0: float, cfg: dict) -> dict:
    sc = cfg["split"]
    delta = float(cfg["slot_seconds"])
    intervals = attack_intervals(ts, is_attack, sc["merge_gap_minutes"] * 60.0, sc["min_attack_flows"])
    if sc["mode"] == "manual":
        m = sc["manual"]
        fit_end, val_end, cal_end = (_parse_time(m["fit_end"]), _parse_time(m["val_end"]), _parse_time(m["cal_end"]))
        if None in (fit_end, val_end, cal_end):
            raise ValueError("Manual split needs fit_end, val_end and cal_end timestamps.")
        test_end = _parse_time(m.get("test_end"))
    else:
        if not intervals:
            raise RuntimeError("No attack interval with enough flows was found; nothing to test.")
        pre_end = intervals[0][0] - sc["guard_minutes"] * 60.0
        pre = np.sort(ts[(ts < pre_end) & ~is_attack])
        if pre.size < 1000:
            raise RuntimeError("Too few benign flows before the first attack for fitting and calibration. "
                               "Use split.mode=manual or a capture with a longer benign prefix.")
        f0, f1, _ = sc["fractions"]
        fit_end = float(np.quantile(pre, f0))
        val_end = float(np.quantile(pre, f0 + f1))
        cal_end = pre_end
        test_end = _parse_time(sc["manual"].get("test_end"))
        minutes = (pre_end - pre[0]) / 60.0
        if minutes < sc["min_pre_attack_minutes"]:
            log(f"WARNING: only {minutes:.0f} minutes of benign traffic precede the first attack.")

    def slot_of(t):
        return int(np.floor((t - t0) / delta))

    bounds = {"fit": slot_of(fit_end), "val": slot_of(val_end), "cal": slot_of(cal_end),
              "test": slot_of(test_end) if test_end is not None else None}
    info = {
        "intervals": [{"start": a, "end": b, "flows": n,
                       "start_text": str(pd.to_datetime(a, unit="s")), "end_text": str(pd.to_datetime(b, unit="s"))}
                      for a, b, n in intervals],
        "slot_bounds": bounds,
        "times": {k: (str(pd.to_datetime(t0 + v * delta, unit="s")) if v is not None else None)
                  for k, v in bounds.items()},
    }
    return info


def period_of_slots(slots: np.ndarray, bounds: dict) -> np.ndarray:
    period = np.full(slots.shape, 3, dtype=np.int8)
    period[slots < bounds["cal"]] = 2
    period[slots < bounds["val"]] = 1
    period[slots < bounds["fit"]] = 0
    if bounds.get("test") is not None:
        period[slots >= bounds["test"]] = 4
    return period
