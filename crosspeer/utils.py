"""Small helpers: device selection, seeding, logging and timing."""
from __future__ import annotations

import json
import os
import random
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

_T0 = time.time()


def log(*parts) -> None:
    stamp = time.strftime("%H:%M:%S")
    elapsed = time.time() - _T0
    print(f"[{stamp} +{elapsed:7.1f}s]", *parts, flush=True)


def get_device(pref: str = "auto") -> torch.device:
    pref = (pref or "auto").lower()
    if pref == "cpu":
        return torch.device("cpu")
    if pref in ("auto", "cuda") and torch.cuda.is_available():
        return torch.device("cuda")
    if pref in ("auto", "mps") and getattr(torch.backends, "mps", None) is not None \
            and torch.backends.mps.is_available():
        return torch.device("mps")
    if pref == "cuda":
        log("WARNING: CUDA requested but not available; falling back to CPU.")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class Timer:
    """Collects named wall-clock durations, synchronising CUDA when needed."""

    def __init__(self, device: torch.device | None = None):
        self.device = device
        self.records: dict[str, float] = {}

    @contextmanager
    def __call__(self, name: str):
        if self.device is not None and self.device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        try:
            yield
        finally:
            if self.device is not None and self.device.type == "cuda":
                torch.cuda.synchronize()
            self.records[name] = self.records.get(name, 0.0) + time.perf_counter() - start


def write_json(path: str | Path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=_json_default)


def read_json(path: str | Path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def environment_info(device: torch.device) -> dict:
    import pandas as pd
    import sklearn
    import scipy
    info = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "torch": torch.__version__,
        "sklearn": sklearn.__version__,
        "scipy": scipy.__version__,
        "device": str(device),
        "cpu_count": os.cpu_count(),
    }
    if device.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(0)
        info["cuda"] = torch.version.cuda
    return info


def to_np(t: torch.Tensor) -> np.ndarray:
    return t.detach().to("cpu").numpy()
