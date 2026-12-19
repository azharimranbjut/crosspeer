"""Configuration loading with defaults, YAML files and dotted command-line overrides."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

DEFAULTS: dict[str, Any] = {
    "dataset": "cicids2018",
    "raw_dir": "data/raw/CSE-CIC-IDS2018",
    "processed_dir": "data/processed",
    "results_dir": "results",
    "device": "auto",                 # auto | cuda | cpu | mps
    "slot_seconds": 60,
    "service_key": "dst_ip_port_proto",  # dst_ip_port_proto | dst_ip_proto | dst_ip
    "source_key": "src_ip",           # src_ip | src_ip_port
    "label_rule": "any",              # any | majority
    "fix_12h_clock": "auto",          # auto | true | false  (CIC-IDS2017 lost its AM/PM marker)
    "chunk_rows": 500000,
    "encoder": {
        "type": "pca",                # pca | ae
        "dim": 16,
        "clip": 8.0,
        "max_fit_flows": 1500000,
        "ae": {"hidden": [128, 64], "epochs": 8, "batch_size": 4096, "lr": 1.0e-3, "weight_decay": 1.0e-5},
    },
    "source_descriptor": {"log_count": True},
    "forecast": {
        "spans": [2, 8, 32],
        "prototypes": [8, 32, 64],
        "ridge_alpha": 1.0,
        "kmeans_iters": 60,
        "kmeans_restarts": 5,
        "kmeans_max_samples": 300000,
        "max_fit_groups": 3000000,
        "history_features": True,
    },
    "whitening": {
        "type": "ledoit_wolf",        # ledoit_wolf | identity
        "count_scaling": True,
        "count_edges": [1, 2, 4, 8, 16, 32, 64],
        "min_bin_samples": 200,
        "max_fit_rows": 1000000,
    },
    "scoring": {"size_standardize": True, "tail_quantile": 0.95, "fusion": "fisher"},
    "calibration": {"quantile": 0.99},
    "gating": {"enabled": True, "max_lockout_minutes": 60, "global_alert_fraction": 0.05, "global_min_alerts": 20},
    "split": {
        "mode": "auto",               # auto | manual
        "guard_minutes": 10,
        "merge_gap_minutes": 5,
        "min_attack_flows": 100,
        "fractions": [0.70, 0.15, 0.15],
        "manual": {"fit_end": None, "val_end": None, "cal_end": None, "test_end": None},
        "min_pre_attack_minutes": 60,
    },
    "baselines": {
        "enabled": ["static", "iforest", "knn", "ae_source", "ae_flow"],
        "iforest": {"n_estimators": 200, "max_samples": 256, "max_fit": 200000},
        "knn": {"k": 10, "bank_size_gpu": 100000, "bank_size_cpu": 10000},
        "ae_source": {"hidden": [64, 32], "bottleneck": 8, "epochs": 20, "batch_size": 4096, "lr": 1.0e-3},
        "ae_flow": {"hidden": [128, 64], "bottleneck": 16, "epochs": 6, "batch_size": 8192, "lr": 1.0e-3,
                    "max_fit_flows": 1500000},
    },
    "evaluation": {
        "bootstrap": 1000,
        "bootstrap_cpu": 200,
        "block_minutes": 10,
        "bootstrap_seeds": "first",   # first | all
        "group_size": {"enabled": True, "sizes": [1, 2, 4, 6, 8, 10], "repeats": 5, "min_positive_slots": 3},
        "episode_bins_minutes": [0, 5, 10, 20, 40, 100000],
        "save_scores": "first",       # first | all | none
    },
    "ablations": {"enabled": True},
    "seeds": [0, 1, 2, 3, 4],
    "quick": {"enabled": False, "pre_hours": 3, "post_hours": 1},
    # flows more than pad_minutes outside the [q, 1-q] timestamp quantiles are treated as clock errors
    "time_window": {"enabled": True, "quantile": 0.0002, "pad_minutes": 60},
}


def _deep_update(base: dict, upd: dict) -> dict:
    for key, val in (upd or {}).items():
        if isinstance(val, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], val)
        else:
            base[key] = val
    return base


def _parse_value(text: str) -> Any:
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError:
        return text


def set_dotted(cfg: dict, dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    node = cfg
    for key in keys[:-1]:
        node = node.setdefault(key, {})
    node[keys[-1]] = value


def get_dotted(cfg: dict, dotted: str) -> Any:
    node = cfg
    for key in dotted.split("."):
        node = node[key]
    return node


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        with open(path, "r", encoding="utf-8") as fh:
            _deep_update(cfg, yaml.safe_load(fh) or {})
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override '{item}' must look like key.sub=value")
        key, val = item.split("=", 1)
        set_dotted(cfg, key.strip(), _parse_value(val.strip()))
    return cfg


def config_hash(cfg: dict, keys: list[str]) -> str:
    """Short hash of the configuration entries that determine a cached artifact."""
    payload = {k: get_dotted(cfg, k) for k in keys}
    text = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha1(text.encode()).hexdigest()[:10]
