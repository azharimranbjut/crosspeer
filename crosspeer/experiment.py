"""End-to-end evaluation of CrossPeer and comparison methods for one dataset and seed."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import baselines as bl
from .config import config_hash
from .data_io import iter_feature_blocks, load_identifiers, load_manifest
from .features import FlowTransform, PCAEncoder, ae_embed_and_error, train_autoencoder
from .forecast import EMAState, fit_forecasters
from .hierarchy import Hierarchy, build_hierarchy
from .metrics import (BlockBootstrap, by_episode_time, by_group_size, ci, episode_minutes, evaluate,
                      per_attack, within_groups)
from .scoring import COMPONENTS, STREAM_METHODS, ScoreSpec, fit_score_spec
from .splits import attack_intervals, make_split, period_of_slots
from .stream import StreamData, run_stream
from .utils import read_json, Timer, environment_info, get_device, log, set_seed, write_json
from .whitening import Whitener

LIGHT_METHODS = ["CrossPeer", "PeerKernel", "Energy", "Late"]
MAIN_METHODS = ["CrossPeer", "PeerKernel", "Energy", "Late", "Service", "Signed", "Static", "IForest", "kNN",
                "AE", "AE-flow"]
ABLATIONS = {"noWhiten": "w/o whitening", "noCount": "w/o count scaling", "noProto": "w/o prototypes",
             "short": "short history only", "noTemporal": "w/o temporal reference"}


@dataclass
class FlowData:
    keep_idx: np.ndarray
    ts: np.ndarray
    slot: np.ndarray
    svc: np.ndarray
    src: np.ndarray
    is_attack: np.ndarray
    attack_code: np.ndarray
    period: np.ndarray
    attack_names: list
    label_counts: dict
    t0: float
    split: dict
    n_services: int
    n_sources: int
    n_total: int
    src_names: np.ndarray
    attack_protocols: dict


def load_flows(cfg: dict) -> FlowData:
    ids = load_identifiers(cfg)
    names = ids["label_names"]
    benign = np.array([str(n).upper() == "BENIGN" for n in names])
    attack_names = sorted(str(n) for n, b in zip(names, benign) if not b)
    code_map = np.zeros(len(names), dtype=np.int16)
    for i, n in enumerate(names):
        if not benign[i]:
            code_map[i] = attack_names.index(str(n)) + 1
    attack_code = code_map[ids["label_code"]]
    is_attack = attack_code > 0
    ts = ids["ts"]
    n_total = ts.size
    keep = np.isfinite(ts)
    tw = cfg.get("time_window", {})
    n_time_outliers = 0
    if tw.get("enabled", True) and keep.any():
        lo, hi = np.quantile(ts[keep], [tw.get("quantile", 0.0002), 1.0 - tw.get("quantile", 0.0002)])
        pad = float(tw.get("pad_minutes", 60)) * 60.0
        inside = (ts >= lo - pad) & (ts <= hi + pad)
        n_time_outliers = int((keep & ~inside).sum())
        keep &= inside
        if n_time_outliers:
            log(f"Removed {n_time_outliers:,} flows with timestamps outside the capture window "
                f"({pd.to_datetime(lo - pad, unit='s')} to {pd.to_datetime(hi + pad, unit='s')})")
    q = cfg.get("quick", {})
    if q.get("enabled"):
        iv = attack_intervals(ts[keep], is_attack[keep], cfg["split"]["merge_gap_minutes"] * 60.0,
                              cfg["split"]["min_attack_flows"])
        if iv:
            first = iv[0][0]
            keep &= (ts >= first - q.get("pre_hours", 3) * 3600) & (ts <= first + q.get("post_hours", 1) * 3600)
            log(f"Quick mode: keeping {keep.sum():,} flows around the first attack")
    delta = float(cfg["slot_seconds"])
    t0 = math.floor(ts[keep].min() / 60.0) * 60.0
    slot_all = np.floor((ts - t0) / delta).astype(np.int64)
    split = make_split(ts[keep], is_attack[keep], t0, cfg)
    period_all = period_of_slots(slot_all, split["slot_bounds"])
    keep &= period_all != 4
    split["time_outliers_removed"] = n_time_outliers
    keep_idx = np.flatnonzero(keep)
    dst = ids["dst_ip"].astype(np.int64)
    port = ids["dst_port"].astype(np.int64) & 0xFFFF
    proto = ids["protocol"].astype(np.int64) & 0xFF
    key = cfg["service_key"]
    if key == "dst_ip_port_proto":
        svc_key = (dst << 24) | (port << 8) | proto
    elif key == "dst_ip_proto":
        svc_key = (dst << 8) | proto
    elif key == "dst_ip":
        svc_key = dst
    else:
        raise ValueError(f"Unknown service_key {key}")
    if cfg["source_key"] == "src_ip":
        src_key = ids["src_ip"].astype(np.int64)
    elif cfg["source_key"] == "src_ip_port":
        src_key = (ids["src_ip"].astype(np.int64) << 16) | (ids["src_port"].astype(np.int64) & 0xFFFF)
    else:
        raise ValueError(f"Unknown source_key {cfg['source_key']}")
    svc, _ = pd.factorize(svc_key[keep_idx])
    src, src_uniques = pd.factorize(src_key[keep_idx])
    if cfg["source_key"] == "src_ip":
        src_names = ids["src_ip_names"][src_uniques.astype(np.int64)]
    else:
        src_names = np.array([f"{ids['src_ip_names'][u >> 16]}:{u & 0xFFFF}" for u in src_uniques], dtype=object)
    labels_kept = pd.Series(ids["label_code"][keep_idx]).value_counts()
    label_counts = {str(names[k]): int(v) for k, v in labels_kept.items()}
    att_proto = pd.Series(proto[keep_idx][is_attack[keep_idx]]).value_counts()
    attack_protocols = {str(int(k)): int(v) for k, v in att_proto.items()}
    return FlowData(keep_idx=keep_idx, ts=ts[keep_idx], slot=slot_all[keep_idx].astype(np.int32),
                    svc=svc.astype(np.int32), src=src.astype(np.int32), is_attack=is_attack[keep_idx],
                    attack_code=attack_code[keep_idx], period=period_all[keep_idx], attack_names=attack_names,
                    label_counts=label_counts, t0=t0, split=split, n_services=int(svc.max()) + 1,
                    n_sources=int(src.max()) + 1, n_total=n_total, src_names=src_names,
                    attack_protocols=attack_protocols)


def encode_flows(cfg: dict, fd: FlowData, device: torch.device, seed: int, timer: Timer):
    manifest = load_manifest(cfg)
    feats = manifest["features"]
    ec = cfg["encoder"]
    rng = np.random.default_rng(seed)
    fit_local = np.flatnonzero((fd.period == 0) & ~fd.is_attack)
    if fit_local.size > ec["max_fit_flows"]:
        fit_local = np.sort(rng.choice(fit_local, ec["max_fit_flows"], replace=False))
    fit_global = np.zeros(fd.n_total, dtype=bool)
    fit_global[fd.keep_idx[fit_local]] = True
    with timer("encoder_fit"):
        X_fit = np.concatenate([b for _, b, _ in iter_feature_blocks(cfg, feats, fit_global)])
        ft = FlowTransform(ec["clip"]).fit(X_fit, feats)
        Y_fit = ft.transform(X_fit)
        del X_fit
        need_ae = ec["type"] == "ae" or "ae_flow" in cfg["baselines"]["enabled"]
        ae = pca = None
        if ec["type"] == "pca":
            pca = PCAEncoder(ec["dim"]).fit(Y_fit, device)
        if need_ae:
            if ec["type"] == "ae":
                a = ec["ae"]
                ae = train_autoencoder(Y_fit, a["hidden"], ec["dim"], a["epochs"], a["batch_size"], a["lr"],
                                       device, seed, a.get("weight_decay", 1e-5), name="AE encoder")
            else:
                a = cfg["baselines"]["ae_flow"]
                sub = Y_fit if Y_fit.shape[0] <= a["max_fit_flows"] else \
                    Y_fit[rng.choice(Y_fit.shape[0], a["max_fit_flows"], replace=False)]
                ae = train_autoencoder(sub, a["hidden"], a["bottleneck"], a["epochs"], a["batch_size"], a["lr"],
                                       device, seed, name="AE (flow)")
    keep_global = np.zeros(fd.n_total, dtype=bool)
    keep_global[fd.keep_idx] = True
    n = fd.keep_idx.size
    emb = np.empty((n, ec["dim"]), dtype=np.float32)
    err = np.empty(n, dtype=np.float32) if ae is not None else None
    k = 0
    with timer("encoder_transform"):
        for _, block, _ in iter_feature_blocks(cfg, feats, keep_global):
            Y = ft.transform(block)
            m = Y.shape[0]
            if ae is not None:
                e_ae, r_ae = ae_embed_and_error(ae, Y, device)
                err[k:k + m] = r_ae
                if ec["type"] == "ae":
                    emb[k:k + m] = e_ae
            if pca is not None:
                emb[k:k + m] = pca.encode(Y, device)
            k += m
    assert k == n, "feature rows do not match identifier rows"
    info = {"features_used": ft.names, "n_features": len(ft.names), "encoder": ec["type"], "dim": ec["dim"],
            "pca_explained": None if pca is None else pca.explained, "fit_flows": int(fit_local.size)}
    return emb, err, info


def build(cfg: dict, fd: FlowData, emb: np.ndarray, err: np.ndarray | None) -> Hierarchy:
    bounds = fd.split["slot_bounds"]
    H = build_hierarchy(fd.slot, fd.svc, fd.src, emb, fd.is_attack, fd.attack_code, len(fd.attack_names),
                        lambda s: period_of_slots(s, bounds), cfg["label_rule"],
                        flow_scores={"AE-flow": err} if err is not None else None)
    parts = [H.emb]
    if cfg["source_descriptor"].get("log_count", True):
        logc = np.log1p(H.n_flows.astype(np.float64))
        fit_rows = (H.period == 0) & ~H.label
        mu, sd = logc[fit_rows].mean(), logc[fit_rows].std() + 1e-6
        parts.append(((logc - mu) / sd).astype(np.float32)[:, None])
    H.x = np.concatenate(parts, axis=1).astype(np.float32)
    return H


def _rows_of_groups(H: Hierarchy, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lens = H.g_n[groups].astype(np.int64)
    pos = np.repeat(np.arange(groups.size), lens)
    offs = np.repeat(np.cumsum(lens) - lens, lens)
    rows = np.repeat(H.g_start[groups], lens) + (np.arange(lens.sum()) - offs)
    return rows, pos


RUN_HASH_EXCLUDE = {"device", "seeds", "results_dir", "processed_dir", "raw_dir", "chunk_rows", "resume"}


def run_hash(cfg: dict) -> str:
    """Hash of every setting that changes a run's results (paths, device and seed list excluded)."""
    return config_hash(cfg, sorted(k for k in cfg if k not in RUN_HASH_EXCLUDE))


def dataset_stats(fd: FlowData, H: Hierarchy) -> dict:
    out = {"flows_total": int(fd.n_total), "flows_used": int(fd.keep_idx.size),
           "time_outliers_removed": int(fd.split.get("time_outliers_removed", 0)),
           "attack_flows": int(fd.is_attack.sum()), "labels": fd.label_counts,
           "attack_flows_by_protocol": fd.attack_protocols,
           "source_slots": H.n_rows, "service_slots": H.n_groups, "services": fd.n_services,
           "sources": fd.n_sources, "slots": int(H.slot_ids.size), "periods": {}}
    for code, name in [(0, "fit"), (1, "val"), (2, "cal"), (3, "test")]:
        r = H.period == code
        g = H.period[H.g_start] == code
        out["periods"][name] = {"source_slots": int(r.sum()), "service_slots": int(g.sum()),
                                "positive_source_slots": int(H.label[r].sum()),
                                "flows": int(H.n_flows[r].sum()),
                                "slots": int(np.unique(H.slot[r]).size)}
    t = H.period == 3
    wg = within_groups(np.zeros(int(t.sum())), H.label[t], H.row_group[t])
    out["test_mixed_service_slots"] = int(wg["W"].size)
    wn = within_groups(np.zeros(int(t.sum())), H.label[t], H.slot[t])
    out["test_mixed_slots"] = int(wn["W"].size)
    out["test_mean_sources_in_mixed"] = float((wg["npos"] + wg["nneg"]).mean()) if wg["W"].size else float("nan")
    out["test_mean_attackers_in_mixed"] = float(wg["npos"].mean()) if wg["W"].size else float("nan")
    att_src = np.unique(H.src[t & H.label])
    out["test_attack_sources"] = int(att_src.size)
    out["test_attack_source_names"] = [str(fd.src_names[s]) for s in att_src[:50]]
    out["groups_with_peers_fraction"] = float((H.g_n >= 2).mean())
    return out


def _thresholds(scores: dict, benign: np.ndarray, q: float) -> dict:
    return {m: float(np.quantile(s[benign & np.isfinite(s)], q, method="higher")) for m, s in scores.items()}


def run_experiment(cfg: dict, seed: int, tag: str = "main", light: bool = False) -> dict:
    device = get_device(cfg["device"])
    set_seed(seed)
    timer = Timer(device)
    out_dir = Path(cfg["results_dir"]) / cfg["dataset"] / tag / f"seed_{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    chash = run_hash(cfg)
    done = out_dir / "metrics.json"
    if cfg.get("resume") and done.exists():
        try:
            old = read_json(done)
            if old.get("config_hash") == chash and bool(old.get("light")) == bool(light):
                log(f"Skipping {cfg['dataset']} '{tag}' seed {seed}: finished results with the same settings exist.")
                return old
            log(f"Rerunning {cfg['dataset']} '{tag}' seed {seed}: settings changed since the saved run.")
        except Exception as exc:  # unreadable or partial file
            log(f"Rerunning {cfg['dataset']} '{tag}' seed {seed}: could not read saved results ({exc}).")
    first_seed = seed == cfg["seeds"][0]
    log(f"=== {cfg['dataset']} | run '{tag}' | seed {seed} | device {device} ===")
    with timer("load"):
        fd = load_flows(cfg)
    log(f"{fd.keep_idx.size:,} flows, {fd.n_services:,} services, {fd.n_sources:,} sources; split {fd.split['times']}")
    emb, err, enc_info = encode_flows(cfg, fd, device, seed, timer)
    with timer("hierarchy"):
        H = build(cfg, fd, emb, err)
    del emb, err
    stats = dataset_stats(fd, H)
    shift_counts: dict = {}
    log(f"{H.n_rows:,} source-slots in {H.n_groups:,} service-slots; test mixed service-slots: "
        f"{stats['test_mixed_service_slots']:,}; attack sources in test: {stats['test_attack_sources']}")
    sd = StreamData(H, device)
    D = H.x.shape[1]
    spans = list(cfg["forecast"]["spans"])
    g_period = H.period[H.g_start]
    (fs0, fs1), (vs0, vs1), (cs0, cs1), (ts0, ts1) = (H.slot_index_range((c,)) for c in range(4))
    if min(fs1 - fs0, vs1 - vs0, cs1 - cs0, ts1 - ts0) <= 0:
        raise RuntimeError(f"Empty period in split: fit {fs0}-{fs1}, val {vs0}-{vs1}, cal {cs0}-{cs1}, test {ts0}-{ts1}")
    prior = sd.g_z[torch.as_tensor(g_period == 0, device=device)].mean(0)
    state = EMAState(fd.n_services, D, spans, prior, device)
    rng = np.random.default_rng(seed)
    cmask = np.isin(g_period, (0, 1))
    if cmask.sum() > cfg["forecast"]["max_fit_groups"]:
        idx = np.flatnonzero(cmask)
        cmask[:] = False
        cmask[rng.choice(idx, cfg["forecast"]["max_fit_groups"], replace=False)] = True
    with timer("forecast_fit"):
        col = run_stream(sd, state, fs0, vs1, collect_mask=cmask)
        Gc = col["G"]
        is_val = torch.as_tensor(g_period[Gc] == 1, device=device)
        models, fc_table = fit_forecasters(col["Q"][~is_val], col["H"][~is_val], col["Z"][~is_val],
                                           col["Q"][is_val], col["H"][is_val], col["Z"][is_val],
                                           D, spans, cfg, seed, device)
    state_cal = state
    # ---------------------------------------------------------------- whitening on validation residuals
    with timer("whitening_fit"):
        val_groups = Gc[(g_period[Gc] == 1)]
        Qv, Hv = col["Q"][is_val], col["H"][is_val]
        rows, pos = _rows_of_groups(H, val_groups)
        benign_rows = ~H.label[rows]
        whiteners = {}
        for key, fc in (("selected", models["selected"]), ("no_proto", models["no_proto"]),
                        ("short", models["short"]), ("prior", models["prior"])):
            bh = fc.predict(Qv, Hv).cpu().numpy()
            R = H.x[rows] - bh[pos]
            whiteners[key] = Whitener.fit(R[benign_rows], H.n_flows[rows][benign_rows], cfg, device, seed)
            if key == "selected":
                whiteners["no_count"] = Whitener.fit(R[benign_rows], H.n_flows[rows][benign_rows], cfg, device,
                                                     seed, count_scaling=False)
        whiteners["identity"] = Whitener.identity(D, device)
    del col
    configs = {"full": (models["selected"], whiteners["selected"])}
    if cfg["whitening"]["type"] == "identity":
        configs["full"] = (models["selected"], whiteners["identity"])
    if not light and cfg["ablations"]["enabled"]:
        configs.update({"noWhiten": (models["selected"], whiteners["identity"]),
                        "noCount": (models["selected"], whiteners["no_count"]),
                        "noProto": (models["no_proto"], whiteners["no_proto"]),
                        "short": (models["short"], whiteners["short"]),
                        "noTemporal": (models["prior"], whiteners["prior"])})
    size_std = bool(cfg["scoring"]["size_standardize"])
    q = cfg["calibration"]["quantile"]
    # ---------------------------------------------------------------- calibration
    cr0, cr1 = sd.row_range(cs0, cs1)
    benign_cal = ~H.label[cr0:cr1]
    specs, thr, cal_full = {}, {}, None
    state_test = None
    with timer("calibration"):
        for cname, (fc, wh) in configs.items():
            st = state_cal.clone()
            res = run_stream(sd, st, cs0, cs1, fc, wh, ScoreSpec(), names=COMPONENTS, size_std=size_std)
            comps = {k: v.cpu() for k, v in res["scores"].items()}
            spec = fit_score_spec({k: v.numpy()[benign_cal] for k, v in comps.items()},
                                  cfg["scoring"]["tail_quantile"])
            fin = {k: v.numpy() for k, v in spec.finalize(comps, STREAM_METHODS).items()}
            specs[cname], thr[cname] = spec, _thresholds(fin, benign_cal, q)
            if cname == "full":
                cal_full, state_test = fin, st
    log("Calibration thresholds (full): " + ", ".join(f"{k}={v:.3g}" for k, v in thr["full"].items()))
    # ---------------------------------------------------------------- test streams
    tr0, tr1 = sd.row_range(ts0, ts1)
    lock_min = cfg["gating"].get("max_lockout_minutes")
    lockout = int(math.ceil(lock_min * 60.0 / cfg["slot_seconds"])) if lock_min else None
    gating = bool(cfg["gating"]["enabled"])
    gfrac = cfg["gating"].get("global_alert_fraction")
    gmin = int(cfg["gating"].get("global_min_alerts", 20))
    fc_full, wh_full = configs["full"]
    methods_stream = LIGHT_METHODS if light else STREAM_METHODS
    scores: dict[str, np.ndarray] = {}
    with timer("test_ungated"):
        st = state_test.clone()
        res = run_stream(sd, st, ts0, ts1, fc_full, wh_full, specs["full"], names=methods_stream, size_std=size_std)
        for m, v in res["scores"].items():
            scores[f"{m} [ungated]"] = v.cpu().numpy()
    for m in methods_stream:
        if not gating:
            scores[m] = scores[f"{m} [ungated]"]
            continue
        with timer("test_gated_" + m):
            t_start = time.perf_counter()
            st = state_test.clone()
            res = run_stream(sd, st, ts0, ts1, fc_full, wh_full, specs["full"], names=[m],
                             gate=(m, thr["full"][m]), lockout=lockout, size_std=size_std,
                             global_frac=gfrac, global_min=gmin)
            scores[m] = res["scores"][m].cpu().numpy()
            shift_counts[m] = res["shift_slots"]
            if m == "CrossPeer":
                elapsed = time.perf_counter() - t_start
                stats["throughput_rows_per_s"] = (tr1 - tr0) / max(elapsed, 1e-9)
                stats["test_stream_seconds"] = elapsed
    for cname in configs:
        if cname == "full":
            continue
        with timer("ablation_" + cname):
            st = state_test.clone()
            fc, wh = configs[cname]
            res = run_stream(sd, st, ts0, ts1, fc, wh, specs[cname], names=["CrossPeer"],
                             gate=("CrossPeer", thr[cname]["CrossPeer"]) if gating else None,
                             lockout=lockout, size_std=size_std, global_frac=gfrac, global_min=gmin)
            scores[f"CrossPeer [{cname}]"] = res["scores"]["CrossPeer"].cpu().numpy()
    thresholds = {}
    for m in scores:
        base = m.replace(" [ungated]", "")
        if base in thr["full"]:
            thresholds[m] = thr["full"][base]
    for cname in configs:
        if cname != "full":
            thresholds[f"CrossPeer [{cname}]"] = thr[cname]["CrossPeer"]
    # ---------------------------------------------------------------- static baselines
    if not light:
        fit_rows = (H.period == 0) & ~H.label
        score_rows = np.isin(H.period, (2, 3))
        static = bl.run_static_baselines(H.x, fit_rows, score_rows, cfg, device, seed, timer)
        if "AE-flow" in H.flow_max:
            static["AE-flow"] = H.flow_max["AE-flow"]
        for m, s in static.items():
            thresholds[m] = float(np.quantile(s[cr0:cr1][benign_cal], q, method="higher"))
            scores[m] = s[tr0:tr1]
    # ---------------------------------------------------------------- evaluation
    lab = H.label[tr0:tr1]
    grp = H.row_group[tr0:tr1]
    atype = H.attack_type[tr0:tr1]
    with timer("evaluation"):
        tslot = H.slot[tr0:tr1]
        metrics = {m: evaluate(s, lab, grp, thresholds[m], tslot) for m, s in scores.items()}
        attacks = {m: per_attack(s, lab, grp, atype, fd.attack_names, thresholds[m]) for m, s in scores.items()
                   if not m.endswith("[ungated]")}
        buckets = {m: by_group_size(s, lab, grp) for m, s in scores.items() if not m.endswith("[ungated]")}
        gap = max(1, int(round(cfg["split"]["merge_gap_minutes"] * 60.0 / cfg["slot_seconds"])))
        minutes = episode_minutes(H.slot[tr0:tr1], H.svc[tr0:tr1], lab, grp, cfg["slot_seconds"], gap)
        episodes = {}
        for m in ("CrossPeer", "PeerKernel", "Energy"):
            for v in (m, f"{m} [ungated]"):
                if v in scores:
                    episodes[v] = by_episode_time(scores[v], lab, grp, minutes, thresholds[v],
                                                  cfg["evaluation"]["episode_bins_minutes"])
    log("Test results (W / AP / F1 / FPR):")
    for m in scores:
        r = metrics[m]
        log(f"  {m:32s} W={r['W']:.4f} Wn={r['Wn']:.4f} RPrec={r['RPrec']:.4f} AP={r['AP']:.4f} "
            f"F1={r['F1']:.4f} FPR={r['FPR']:.4f}")
    # ---------------------------------------------------------------- bootstrap
    boot = {}
    do_boot = (not light) and cfg["evaluation"]["bootstrap"] and \
        (cfg["evaluation"]["bootstrap_seeds"] == "all" or first_seed)
    if do_boot:
        with timer("bootstrap"):
            nb = cfg["evaluation"]["bootstrap"] if device.type != "cpu" else cfg["evaluation"]["bootstrap_cpu"]
            block_slots = max(1, int(round(cfg["evaluation"]["block_minutes"] * 60 / cfg["slot_seconds"])))
            blocks = (H.slot[tr0:tr1] - H.slot[tr0]) // block_slots
            bb = BlockBootstrap(blocks, nb, seed + 7919, device)
            reps = {}
            for m in [x for x in MAIN_METHODS + [f"CrossPeer [{c}]" for c in ABLATIONS] +
                      ["CrossPeer [ungated]", "CrossPeer-noStd", "CrossPeer-incl", "CrossPeer-uncent", "Cosine",
                       "Second", "Uncentered", "Inclusive"] if x in scores]:
                s = scores[m]
                wg = within_groups(s, lab, grp)
                gblock = np.searchsorted(bb.ub, (H.g_slot[wg["gid"]] - H.slot[tr0]) // block_slots)
                wn = within_groups(s, lab, tslot)
                nblock = np.searchsorted(bb.ub, (wn["gid"] - H.slot[tr0]) // block_slots)
                rr = bb.replicate_rates(s, lab, thresholds[m])
                reps[m] = {"AP": bb.replicate_AP(s, lab), "W": bb.replicate_W(wg, gblock),
                           "RPrec": bb.replicate_R(wg, gblock), "Wn": bb.replicate_W(wn, nblock),
                           "RPn": bb.replicate_R(wn, nblock),
                           "F1": rr["F1"], "recall": rr["recall"], "FPR": rr["FPR"]}
            for m, rv in reps.items():
                boot[m] = {k: ci(v) for k, v in rv.items()}
                if m != "CrossPeer" and "CrossPeer" in reps:
                    boot[m]["diff_vs_CrossPeer"] = {
                        k: [float(np.nanmean(reps["CrossPeer"][k] - v)), *ci(reps["CrossPeer"][k] - v)]
                        for k, v in rv.items()}
            boot["_meta"] = {"replicates": nb, "block_minutes": cfg["evaluation"]["block_minutes"],
                             "blocks": int(bb.ub.size)}
    # ---------------------------------------------------------------- group-size experiment
    gs_rows = []
    gcfg = cfg["evaluation"]["group_size"]
    if (not light) and gcfg["enabled"] and first_seed:
        with timer("group_size"):
            gs_rows = group_size_experiment(cfg, H, state_test, fc_full, wh_full, specs["full"], thr["full"],
                                            scores, thresholds, tr0, tr1, lockout, gating, size_std, device, seed)
    # ---------------------------------------------------------------- save
    result = {
        "dataset": cfg["dataset"], "tag": tag, "seed": seed, "light": light,
        "config": cfg, "config_hash": chash,
        "environment": environment_info(device), "split": fd.split, "stats": stats, "encoder": enc_info,
        "forecast": fc_table, "whitening": {k: {"name": w.name, "shrinkage": w.shrinkage}
                                            for k, w in whiteners.items()},
        "tails": {k: v.summary() for k, v in specs["full"].tails.items()},
        "thresholds": thresholds, "metrics": metrics, "per_attack": attacks, "group_buckets": buckets,
        "episodes": episodes, "bootstrap": boot, "group_size": gs_rows,
        "calibration_alert_rate": {m: float(np.mean(cal_full[m][benign_cal] > thr["full"][m])) for m in cal_full},
        "network_shift_slots": shift_counts, "test_slots": int(ts1 - ts0),
        "runtime_seconds": timer.records,
    }
    write_json(out_dir / "metrics.json", result)
    tl = pd.DataFrame({"slot": H.slot, "label": H.label, "period": H.period})
    tl = tl.groupby("slot").agg(attack_sources=("label", "sum"), sources=("label", "size"), period=("period", "first"))
    tl["benign_sources"] = tl["sources"] - tl["attack_sources"]
    tl["period"] = tl["period"].map({0: "fit", 1: "val", 2: "cal", 3: "test"})
    tl.reset_index().to_csv(out_dir / "timeline.csv", index=False)
    save = cfg["evaluation"]["save_scores"]
    if save == "all" or (save == "first" and first_seed):
        cols = {"slot": H.slot[tr0:tr1], "svc": H.svc[tr0:tr1], "src": H.src[tr0:tr1],
                "label": lab, "attack_type": atype, "n_flows": H.n_flows[tr0:tr1], "group": grp,
                "minutes_since_onset": minutes.astype(np.float32)}
        df = pd.DataFrame(cols)
        for m, s in scores.items():
            df[m] = s.astype(np.float32)
        df.to_parquet(out_dir / "test_scores.parquet", index=False)
        pd.DataFrame({"src": np.arange(len(fd.src_names)), "name": fd.src_names.astype(str)}).to_parquet(
            out_dir / "source_names.parquet", index=False)
        write_json(out_dir / "attack_names.json", fd.attack_names)
    log(f"Saved results to {out_dir}")
    return result


def group_size_experiment(cfg, H, state_test, fc, wh, spec, thr_full, scores, thresholds, tr0, tr1, lockout,
                          gating, size_std, device, seed) -> list[dict]:
    """Remove all rows of a random subset of attack sources and re-score the test period."""
    gcfg = cfg["evaluation"]["group_size"]
    test_mask = H.period == 3
    test_idx = np.flatnonzero(test_mask)
    pos_counts = np.bincount(H.src[test_mask & H.label], minlength=int(H.src.max()) + 1)
    attackers = np.flatnonzero(pos_counts >= gcfg["min_positive_slots"])
    if attackers.size < 2:
        log(f"Group-size experiment skipped: {attackers.size} attack source(s) in the test period.")
        return []
    Ht = H.subset(test_mask)
    sizes = sorted({int(m) for m in gcfg["sizes"] if int(m) < attackers.size} | {int(attackers.size)})
    rng = np.random.default_rng(seed + 101)
    rows = []
    for m in sizes:
        reps = gcfg["repeats"] if m < attackers.size else 1
        for rep in range(reps):
            keep_att = rng.choice(attackers, m, replace=False)
            drop = np.isin(Ht.src, np.setdiff1d(attackers, keep_att))
            Hs = Ht.subset(~drop)
            sds = StreamData(Hs, device)
            lab, grp = Hs.label, Hs.row_group
            orig = test_idx[~drop] - tr0
            for meth in LIGHT_METHODS:
                st = state_test.clone()
                res = run_stream(sds, st, 0, Hs.slot_ids.size, fc, wh, spec, names=[meth],
                                 gate=(meth, thr_full[meth]) if gating else None, lockout=lockout,
                                 size_std=size_std, global_frac=cfg["gating"].get("global_alert_fraction"),
                                 global_min=int(cfg["gating"].get("global_min_alerts", 20)))
                s = res["scores"][meth].cpu().numpy()
                r = evaluate(s, lab, grp, thr_full[meth], Hs.slot)
                rows.append({"attackers": m, "rep": rep, "method": meth, "W": r["W"], "Wn": r["Wn"],
                             "RPrec": r["RPrec"], "AP": r["AP"], "recall": r["recall"], "FPR": r["FPR"],
                             "mixed_groups": r["mixed_groups"]})
            for meth in ("Static", "IForest", "kNN", "AE", "AE-flow"):
                if meth in scores:
                    s = scores[meth][orig]
                    r = evaluate(s, lab, grp, thresholds[meth], Hs.slot)
                    rows.append({"attackers": m, "rep": rep, "method": meth, "W": r["W"], "Wn": r["Wn"],
                                 "RPrec": r["RPrec"], "AP": r["AP"], "recall": r["recall"], "FPR": r["FPR"],
                                 "mixed_groups": r["mixed_groups"]})
        log(f"  group-size experiment: {m} attack sources done")
    return rows
