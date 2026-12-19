"""Aggregate runs into tables (CSV and Markdown), figures and manuscript token values."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from .utils import log, read_json, write_json

DATASETS = {"cicids2018": ("C18", "CSE-CIC-IDS2018"), "cicids2017": ("C17", "CIC-IDS2017")}
SHORT = {"CrossPeer": "CP", "PeerKernel": "PK", "Energy": "EN", "Late": "LT", "Service": "SV", "Signed": "SG",
         "Cosine": "CO", "Second": "SE", "Uncentered": "UN", "Inclusive": "IN", "Static": "ST", "IForest": "IF",
         "kNN": "KN", "AE": "AE", "AE-flow": "AF", "CrossPeer [ungated]": "CPU", "Energy [ungated]": "ENU",
         "PeerKernel [ungated]": "PKU", "CrossPeer [noWhiten]": "AW", "CrossPeer [noCount]": "AC",
         "CrossPeer [noProto]": "ANP", "CrossPeer [short]": "ASH", "CrossPeer [noTemporal]": "ANT",
         "CrossPeer-noStd": "ANS", "CrossPeer-incl": "AIN", "CrossPeer-uncent": "AUC"}
DISPLAY = {"CrossPeer": "CrossPeer (proposed)", "PeerKernel": "Peer kernel only", "Energy": "Residual energy",
           "Late": "Additive fusion", "Service": "Service energy", "Signed": "Signed peer agreement",
           "Cosine": "Cosine peer agreement", "Second": "Centered second moment", "Uncentered": "Uncentered kernel",
           "Inclusive": "Kernel with focal source", "Static": "Static Mahalanobis", "IForest": "Isolation Forest",
           "kNN": "k-NN distance", "AE": "Autoencoder (source)", "AE-flow": "Autoencoder (flow, max-pooled)"}
MAIN = ["CrossPeer", "PeerKernel", "Energy", "Late", "Service", "Signed", "Static", "IForest", "kNN", "AE", "AE-flow"]
ABL = [("CrossPeer", "Full model"), ("CrossPeer [ungated]", "Without alert gating"),
       ("PeerKernel", "Without energy fusion"), ("CrossPeer [noWhiten]", "Without whitening"),
       ("CrossPeer [noCount]", "Without flow-count scaling"), ("CrossPeer-noStd", "Without size standardization"),
       ("CrossPeer [noProto]", "Without prototypes"), ("CrossPeer [short]", "Two-slot history only"),
       ("CrossPeer [noTemporal]", "Without temporal reference"), ("CrossPeer-incl", "Focal source included"),
       ("CrossPeer-uncent", "Uncentered second moment")]
RULES = ["PeerKernel", "Signed", "Cosine", "Second", "Uncentered", "Inclusive", "Energy", "Service", "Late"]
METRICS = ["W", "Wn", "RPrec", "RPn", "AP", "AUROC", "precision", "recall", "F1", "FPR"]
MIN_MIXED = 30   # fewer mixed service-slots than this: service-level W is not reported for the capture
GS_METHODS = ["CrossPeer", "PeerKernel", "Energy", "kNN", "Static", "AE"]


RT_ORDER = [("load", "Data loading"), ("hierarchy", "Source and service hierarchy"),
            ("encoder_fit", "Encoder fit"), ("encoder_transform", "Encoder transform"),
            ("forecast_fit", "Forecast fit (all candidates)"), ("whitening_fit", "Whitening fit"),
            ("calibration", "Calibration"), ("test_gated_CrossPeer", "Gated scoring of the test period, CrossPeer"),
            ("@gated_other", "Gated scoring, other forecast-based rules (mean per rule)"),
            ("test_ungated", "Ungated scoring, all rules"), ("@ablation", "Ablation variants (mean per variant)"),
            ("baseline_static", "Static Mahalanobis"), ("baseline_iforest", "Isolation Forest"),
            ("baseline_knn", "k-NN distance"), ("baseline_ae_source", "Autoencoder (source)"),
            ("evaluation", "Metrics"), ("bootstrap", "Block bootstrap"), ("group_size", "Group-size experiment")]
SENS_PARAM = {"slot_seconds": "Slot width (s)", "encoder.dim": "Embedding dimension", "encoder.type": "Encoder",
              "service_key": "Service key", "gating.max_lockout_minutes": "Lockout (min)",
              "forecast.spans": "History spans (slots)"}
SENS_VALUE = {"pca": "PCA", "ae": "Autoencoder", "dst_ip_port_proto": "Address, port, protocol",
              "dst_ip": "Address"}
SENS_DEFAULT = {"slot_seconds": "60", "encoder.dim": "16", "encoder.type": "pca",
                "service_key": "dst_ip_port_proto", "gating.max_lockout_minutes": "60", "forecast.spans": "2-8-32"}
SENS_ORDER = {"encoder.type": ["pca", "ae"], "service_key": ["dst_ip_port_proto", "dst_ip"]}


def _sens_key(dataset: str, param: str, value) -> tuple:
    ds = {"CSE-CIC-IDS2018": 0, "CIC-IDS2017": 1}.get(dataset, 9)
    pk = list(SENS_PARAM).index(param) if param in SENS_PARAM else 99
    v = str(value)
    if param in SENS_ORDER:
        order = SENS_ORDER[param]
        return ds, pk, (order.index(v) if v in order else len(order),), v
    try:
        return ds, pk, tuple(float(x) for x in v.split("-")), v
    except ValueError:
        return ds, pk, (float("inf"),), v


def _f(x, nd=4):
    if x is None or not np.isfinite(x):
        return "n/a"
    out = f"{x:.{nd}f}"
    return out[1:] if out.startswith("-") and float(out) == 0 else out


def _pm(m, s, nd=3):
    if m is None or not np.isfinite(m):
        return "n/a"
    return _f(m, nd) if (s is None or not np.isfinite(s)) else f"{_f(m, nd)} ± {s:.{nd}f}"


def _int(x):
    return f"{int(x):,}" if x is not None and np.isfinite(x) else "n/a"


def _bin(b: str) -> str:
    """Episode bin label for tokens: '0-5' -> '0to5', '40-100000' -> '40plus'."""
    lo, _, hi = str(b).partition("-")
    return f"{lo}plus" if hi and float(hi) >= 10000 else f"{lo}to{hi}"


def _hm(text) -> str:
    """'2018-02-20 10:12:04' -> '10:12'."""
    t = str(text)
    return t[11:16] if len(t) >= 16 else t


def load_runs(results: Path) -> dict:
    runs: dict = {}
    for path in sorted(results.glob("*/*/seed_*/metrics.json")):
        r = read_json(path)
        runs.setdefault(r["dataset"], {}).setdefault(r["tag"], []).append(r)
        r["_dir"] = str(path.parent)
    return runs


def metric_frame(runs: list) -> pd.DataFrame:
    rows = []
    for r in runs:
        for m, vals in r["metrics"].items():
            for k in METRICS:
                rows.append({"seed": r["seed"], "method": m, "metric": k, "value": vals.get(k, np.nan)})
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["method", "metric"])["value"]
    return pd.DataFrame({"mean": g.mean(), "sd": g.std(ddof=1), "n": g.count()}).reset_index()


def _get(summ, method, metric):
    row = summ[(summ.method == method) & (summ.metric == metric)]
    if row.empty:
        return np.nan, np.nan
    return float(row["mean"].iloc[0]), float(row["sd"].iloc[0]) if row["n"].iloc[0] > 1 else np.nan


def _write_table(df: pd.DataFrame, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{name}.csv", index=False)
    try:
        text = df.to_markdown(index=False, disable_numparse=True)
    except ImportError:
        text = df.to_string(index=False)
    with open(out / f"{name}.md", "w", encoding="utf-8") as fh:
        fh.write(text + "\n")


def _map(df: pd.DataFrame, fn) -> pd.DataFrame:
    return df.apply(lambda col: col.map(fn))


def build_report(results_dir: str | Path = "results") -> dict:
    results = Path(results_dir)
    runs = load_runs(results)
    if not runs:
        raise FileNotFoundError(f"No metrics.json files under {results}")
    tables, figs = results / "tables", results / "figures"
    values: dict[str, str] = {}
    summaries = {}
    main_rows, abl_rows, rule_rows, att_rows, stat_rows, rt_rows, fc_rows, ep_rows, sens_rows = ([] for _ in range(9))
    gs_frames = []
    ordered = [d for d in DATASETS if d in runs] + [d for d in runs if d not in DATASETS]
    for ds in ordered:
        tags = runs[ds]
        short, name = DATASETS.get(ds, (ds.upper()[:4], ds))
        main = sorted(tags.get("main", []), key=lambda r: r["seed"])
        if not main:
            continue
        summ = summarize(metric_frame(main))
        summaries[ds] = summ
        first = main[0]
        boot = first.get("bootstrap", {})
        values["NSEEDS"] = str(len(main))
        if boot.get("_meta"):
            values["NBOOT"] = f"{boot['_meta']['replicates']:,}"
            values["BLOCKMIN"] = str(boot["_meta"]["block_minutes"])
        env = first["environment"]
        values["ENV.gpu"] = env.get("gpu", env.get("device", "CPU"))
        values["ENV.torch"] = env.get("torch", "")
        values["ENV.python"] = env.get("python", "")
        values["ENV.cuda"] = env.get("cuda", "n/a")
        # ---------- tokens for every method and metric
        for m in summ.method.unique():
            code = SHORT.get(m)
            if not code:
                continue
            for k in METRICS:
                mu, sd = _get(summ, m, k)
                values[f"{short}.{code}.{k}"] = _f(mu)
                values[f"{short}.{code}.{k}.sd"] = _f(sd)
                values[f"{short}.{code}.{k}.pm"] = _pm(mu, sd)
                if k == "FPR":
                    values[f"{short}.{code}.FPRpct"] = _f(100 * mu, 2) if np.isfinite(mu) else "n/a"
                if k == "recall":
                    values[f"{short}.{code}.recallpct"] = _f(100 * mu, 1) if np.isfinite(mu) else "n/a"
                b = boot.get(m, {})
                if k in b:
                    lo, hi = b[k]
                    values[f"{short}.{code}.{k}.ci"] = f"{_f(lo)} to {_f(hi)}"
                if "diff_vs_CrossPeer" in b and k in b["diff_vs_CrossPeer"]:
                    d, lo, hi = b["diff_vs_CrossPeer"][k]
                    values[f"{short}.d.{code}.{k}"] = _f(d)
                    values[f"{short}.d.{code}.{k}.ci"] = f"{_f(lo)} to {_f(hi)}"
        # ---------- main results
        few_mixed = first["stats"]["test_mixed_service_slots"] < MIN_MIXED
        values[f"{short}.svcW.reported"] = "no" if few_mixed else "yes"

        def w_service(m):
            return "n/a" if few_mixed else _pm(*_get(summ, m, "W"))

        main_rows.append({"Method": name, "W (slot)": "", "R-Prec (slot)": "", "AP": "", "W (service)": "",
                          "F1": "", "FPR (%)": ""})
        for m in MAIN:
            if m not in summ.method.values:
                continue
            row = {"Method": DISPLAY.get(m, m)}
            for k, col, nd in (("Wn", "W (slot)", 4), ("RPn", "R-Prec (slot)", 3), ("AP", "AP", 3)):
                row[col] = _pm(*_get(summ, m, k), nd)
            row["W (service)"] = w_service(m)
            row["F1"] = _pm(*_get(summ, m, "F1"))
            mu, sd = _get(summ, m, "FPR")
            row["FPR (%)"] = _pm(100 * mu, 100 * sd if np.isfinite(sd) else np.nan, 2)
            main_rows.append(row)
        # ---------- ablations
        abl_rows.append({"Variant": name, "W (slot)": "", "AP": "", "F1": "", "ΔAP (95% CI)": "",
                         "W (service)": ""})
        for m, label in ABL:
            if m not in summ.method.values:
                continue
            d = boot.get(m, {}).get("diff_vs_CrossPeer", {}).get("AP")
            dtxt = "reference" if m == "CrossPeer" else (f"{_f(d[0], 3)} ({_f(d[1], 3)} to {_f(d[2], 3)})" if d else "n/a")
            abl_rows.append({"Variant": label, "W (slot)": _pm(*_get(summ, m, "Wn"), 4),
                             "AP": _pm(*_get(summ, m, "AP")), "F1": _pm(*_get(summ, m, "F1")),
                             "ΔAP (95% CI)": dtxt, "W (service)": w_service(m)})
        # ---------- scoring rules
        for m in RULES:
            if m in summ.method.values:
                rule_rows.append({"Dataset": name, "Rule": DISPLAY.get(m, m), "W (slot)": _pm(*_get(summ, m, "Wn"), 4),
                                  "AP": _pm(*_get(summ, m, "AP")), "W (service)": w_service(m)})
        # ---------- per attack (first seed)
        att_rows.append({"Attack": name, "Positive source-slots": "", "Mixed service-slots": "",
                         "AP CrossPeer": "", "AP Energy": "", "AP k-NN": "",
                         "Recall CrossPeer": "", "Recall Energy": "", "Recall k-NN": ""})
        pa = first.get("per_attack", {})
        for att, v in sorted(pa.get("CrossPeer", {}).items()):
            e = pa.get("Energy", {}).get(att, {})
            kn = pa.get("kNN", {}).get(att, {})
            att_rows.append({"Attack": att, "Positive source-slots": _int(v["positive_rows"]),
                             "Mixed service-slots": _int(v["mixed_groups"]),
                             "AP CrossPeer": _f(v["AP"], 3), "AP Energy": _f(e.get("AP", np.nan), 3),
                             "AP k-NN": _f(kn.get("AP", np.nan), 3),
                             "Recall CrossPeer": _f(v["recall"], 3), "Recall Energy": _f(e.get("recall", np.nan), 3),
                             "Recall k-NN": _f(kn.get("recall", np.nan), 3)})
        # ---------- dataset statistics
        st = first["stats"]
        pr = st["periods"]
        stat_items = [("Flows used", _int(st["flows_used"])), ("Attack flows", _int(st["attack_flows"])),
                      ("Source-slots", _int(st["source_slots"])), ("Service-slots", _int(st["service_slots"])),
                      ("Services", _int(st["services"])), ("Sources", _int(st["sources"])),
                      ("Slots", _int(st["slots"])),
                      ("Fit / val / cal / test slots", " / ".join(_int(pr[p]["slots"]) for p in
                                                                  ("fit", "val", "cal", "test"))),
                      ("Test source-slots", _int(pr["test"]["source_slots"])),
                      ("Test attack source-slots", _int(pr["test"]["positive_source_slots"])),
                      ("Test mixed service-slots", _int(st["test_mixed_service_slots"])),
                      ("Test mixed slots (network-wide)", _int(st.get("test_mixed_slots", np.nan))),
                      ("Mean sources per mixed service-slot", _f(st["test_mean_sources_in_mixed"], 1)),
                      ("Mean attack sources per mixed service-slot", _f(st["test_mean_attackers_in_mixed"], 1)),
                      ("Attack sources in test", _int(st["test_attack_sources"])),
                      ("Service-slots with two or more sources (%)", _f(100 * st["groups_with_peers_fraction"], 1)),
                      ("Flows removed as clock errors", _int(st.get("time_outliers_removed", np.nan)))]
        ivs = first["split"].get("intervals", [])
        stat_items.append(("Attack intervals", str(len(ivs))))
        values[f"{short}.att.n"] = str(len(ivs))
        for i, iv in enumerate(ivs, 1):
            values[f"{short}.att.{i}.start"] = _hm(iv["start_text"])
            values[f"{short}.att.{i}.end"] = _hm(iv["end_text"])
            values[f"{short}.att.{i}.day"] = str(iv["start_text"])[:10]
            values[f"{short}.att.{i}.flows"] = f"{iv['flows']:,}"
        for proto, cnt in (st.get("attack_flows_by_protocol") or {}).items():
            values[f"{short}.stat.attack_proto{proto}"] = f"{int(cnt):,}"
        for k, v in stat_items:
            stat_rows.append({"Statistic": k, "dataset": name, "value": v})
        for key in ("flows_used", "attack_flows", "source_slots", "service_slots", "services", "sources", "slots",
                    "test_mixed_service_slots", "test_mixed_slots", "test_attack_sources", "time_outliers_removed"):
            values[f"{short}.stat.{key}"] = _int(st.get(key, np.nan))
        for p in ("fit", "val", "cal", "test"):
            values[f"{short}.stat.{p}_slots"] = _int(pr[p]["slots"])
            values[f"{short}.stat.{p}_rows"] = _int(pr[p]["source_slots"])
        values[f"{short}.stat.test_pos"] = _int(pr["test"]["positive_source_slots"])
        if pr["test"]["source_slots"]:
            values[f"{short}.stat.prevalence_pct"] = _f(100 * pr["test"]["positive_source_slots"] /
                                                       pr["test"]["source_slots"], 3)
        values[f"{short}.stat.mean_sources_mixed"] = _f(st["test_mean_sources_in_mixed"], 1)
        values[f"{short}.stat.mean_attackers_mixed"] = _f(st["test_mean_attackers_in_mixed"], 1)
        values[f"{short}.stat.peers_pct"] = _f(100 * st["groups_with_peers_fraction"], 1)
        values[f"{short}.split.test_start"] = str(first["split"]["times"]["cal"])
        values[f"{short}.enc.features"] = str(first["encoder"]["n_features"])
        if first["encoder"].get("pca_explained") is not None:
            values[f"{short}.enc.pca_pct"] = _f(100 * first["encoder"]["pca_explained"], 1)
        # ---------- runtime
        rt = first["runtime_seconds"]
        total = sum(rt.values())
        values[f"{short}.rt.total_min"] = _f(total / 60.0, 1)
        values[f"{short}.rt.throughput"] = _int(st.get("throughput_rows_per_s", np.nan))
        values[f"{short}.rt.test_stream_s"] = _f(st.get("test_stream_seconds", np.nan), 1)
        values[f"{short}.test_slots"] = _int(first.get("test_slots", np.nan))
        values[f"{short}.shift.CP"] = _int(first.get("network_shift_slots", {}).get("CrossPeer", np.nan))
        for k, v in rt.items():
            rt_rows.append({"Stage": k, "dataset": name, "seconds": round(v, 1)})
        # ---------- forecasting
        for r in main:
            for k, v in r["forecast"].items():
                fc_rows.append({"dataset": name, "seed": r["seed"], "model": k, "value": v})
        sel = [r["forecast"]["selected"] for r in main]
        values[f"{short}.fc.selected_mode"] = max(set(sel), key=sel.count)
        values[f"{short}.fc.selected_count"] = f"{sel.count(values[short + '.fc.selected_mode'])} of {len(sel)}"
        mode = values[f"{short}.fc.selected_mode"]
        values[f"{short}.fc.selected_name"] = (
            {"prior": "the benign mean", "short": "the two-slot ridge",
             "multi": "the multi-scale ridge without prototypes"}.get(mode)
            or f"the multi-scale ridge with {mode.replace('proto', '')} prototypes")
        fcd = pd.DataFrame([x for x in fc_rows if x["dataset"] == name and x["model"] != "selected"])
        if not fcd.empty:
            for k, v in fcd.groupby("model")["value"].mean().items():
                values[f"{short}.fc.{k}"] = _f(float(v), 5)
        # ---------- episodes
        for variant, bins in first.get("episodes", {}).items():
            for b, v in bins.items():
                ep_rows.append({"dataset": name, "variant": variant, "minutes": b, "recall": v["recall"],
                                "W": v["W"], "positive_rows": v["positive_rows"]})
                code = SHORT.get(variant)
                if code:
                    values[f"{short}.ep.{code}.{_bin(b)}"] = _f(v["recall"], 3)
        # ---------- per attack type (first seed): recall and AP for selected methods
        for m, code in (("CrossPeer", "CP"), ("Energy", "EN"), ("PeerKernel", "PK"), ("kNN", "KN"),
                        ("Static", "ST"), ("AE", "AE")):
            for att, v in (first.get("per_attack", {}).get(m) or {}).items():
                slug = "".join(ch for ch in att if ch.isalnum())
                values[f"{short}.pa.{code}.{slug}.recall"] = _f(v["recall"], 3)
                values[f"{short}.pa.{code}.{slug}.AP"] = _f(v["AP"], 3)
                values[f"{short}.pa.{code}.{slug}.W"] = _f(v["W"], 3) if v["mixed_groups"] >= 5 else "n/a"
                values[f"{short}.pa.{slug}.pos"] = _int(v["positive_rows"])
                values[f"{short}.pa.{slug}.mixed"] = _int(v["mixed_groups"])
        # ---------- group size
        if first.get("group_size"):
            g = pd.DataFrame(first["group_size"])
            g["dataset"] = name
            gs_frames.append(g)
            kmax = int(g["attackers"].max())
            values[f"{short}.gs.max"] = str(kmax)
            for met in ("W", "Wn", "AP", "RPn"):
                if met not in g.columns:
                    continue
                agg = g.groupby(["attackers", "method"])[met].mean()
                for (k, m), v in agg.items():
                    if m in SHORT:
                        values[f"{short}.gs.{SHORT[m]}.{k}.{met}"] = _f(v)
                        if int(k) == kmax:
                            values[f"{short}.gs.{SHORT[m]}.full.{met}"] = _f(v)
        # ---------- sensitivity
        for tag, rs in sorted(tags.items()):
            if not tag.startswith("sens__"):
                continue
            _, param, val = tag.split("__", 2)
            r = rs[0]
            row = {"dataset": name, "parameter": param, "value": val}
            for m in ("CrossPeer", "Energy"):
                mm = r["metrics"].get(m, {})
                for met in ("Wn", "AP", "W"):
                    values[f"{short}.sens.{param}.{val}.{SHORT[m]}.{met}"] = _f(mm.get(met, np.nan), 3)
                row[f"W {m}"] = _f(mm.get("W", np.nan), 3)
                row[f"Wn {m}"] = _f(mm.get("Wn", np.nan), 3)
                row[f"AP {m}"] = _f(mm.get("AP", np.nan), 3)
                row[f"F1 {m}"] = _f(mm.get("F1", np.nan), 3)
            sens_rows.append(row)
    # ---------------------------------------------------------------- write tables
    _write_table(pd.DataFrame(main_rows), tables, "main_results")
    _write_table(pd.DataFrame(abl_rows), tables, "ablation")
    if rule_rows:
        rr = pd.DataFrame(rule_rows)
        wide = rr.pivot_table(index="Rule", columns="Dataset", values=["W (slot)", "AP", "W (service)"],
                              aggfunc="first")
        wide.columns = [f"{b} {a}" for a, b in wide.columns]
        ds_order = [DATASETS[d][1] for d in ordered if d in DATASETS]
        cols = [f"{dn} {k}" for dn in ds_order for k in ("W (slot)", "AP", "W (service)") if f"{dn} {k}" in wide.columns]
        wide = wide[cols + [c for c in wide.columns if c not in cols]]
        wide = wide.reindex([DISPLAY[m] for m in RULES if DISPLAY[m] in wide.index])
        wide = wide[[c for c in wide.columns if not (wide[c].astype(str) == "n/a").all()]].reset_index()
        _write_table(wide, tables, "scoring_rules")
    _write_table(pd.DataFrame(att_rows), tables, "per_attack")
    if stat_rows:
        sw = pd.DataFrame(stat_rows).pivot_table(index="Statistic", columns="dataset", values="value", aggfunc="first")
        order = [s for s, _ in dict.fromkeys((r["Statistic"], 0) for r in stat_rows)]
        ds_order = [DATASETS[d][1] for d in ordered if d in DATASETS and DATASETS[d][1] in sw.columns]
        sw = sw[ds_order + [c for c in sw.columns if c not in ds_order]]
        _write_table(sw.reindex(order).reset_index(), tables, "dataset_stats")
    if rt_rows:
        rdf = pd.DataFrame(rt_rows)
        ds_cols = [d for d in ("CSE-CIC-IDS2018", "CIC-IDS2017") if d in set(rdf["dataset"])]
        ds_cols += [d for d in dict.fromkeys(rdf["dataset"]) if d not in ds_cols]
        out_rows = []
        for key, label in RT_ORDER:
            row = {"Stage": label}
            for d in ds_cols:
                sd = rdf[rdf["dataset"] == d]
                if key == "@gated_other":
                    v = sd.loc[sd["Stage"].str.startswith("test_gated_") & (sd["Stage"] != "test_gated_CrossPeer"), "seconds"]
                    val = v.mean() if len(v) else np.nan
                elif key == "@ablation":
                    v = sd.loc[sd["Stage"].str.startswith("ablation_"), "seconds"]
                    val = v.mean() if len(v) else np.nan
                else:
                    v = sd.loc[sd["Stage"] == key, "seconds"]
                    val = float(v.iloc[0]) if len(v) else np.nan
                row[d] = _f(val, 1)
            if any(row[d] != "n/a" for d in ds_cols):
                out_rows.append(row)
        _write_table(pd.DataFrame(out_rows), tables, "runtime")
    if fc_rows:
        fdf = pd.DataFrame([r for r in fc_rows if r["model"] != "selected"])
        fdf["value"] = fdf["value"].astype(float)
        fw = fdf.groupby(["model", "dataset"])["value"].mean().unstack()
        names = {"prior": "Benign mean (no history)", "short": "Two-slot ridge",
                 "multi": "Multi-scale ridge without prototypes"}
        def _fc_key(i):
            fixed = ["prior", "short", "multi"]
            if i in fixed:
                return (fixed.index(i), 0)
            try:
                return (len(fixed), int(str(i).replace("proto", "")))
            except ValueError:
                return (len(fixed) + 1, 0)
        fw = fw.loc[sorted(fw.index, key=_fc_key)]
        fw = fw[[d for d in ("CSE-CIC-IDS2018", "CIC-IDS2017") if d in fw.columns] +
                [c for c in fw.columns if c not in ("CSE-CIC-IDS2018", "CIC-IDS2017")]]
        fw.index = [names.get(i, i.replace("proto", "Multi-scale ridge with K = ")) for i in fw.index]
        _write_table(_map(fw, lambda v: _f(v, 5)).reset_index().rename(columns={"index": "Forecaster"}),
                     tables, "forecast_validation")
    if ep_rows:
        _write_table(pd.DataFrame(ep_rows), tables, "episodes")
    if gs_frames:
        g = pd.concat(gs_frames)
        g.to_csv(tables / "group_size_raw.csv", index=False)
        rows = []
        ds_order = {"CSE-CIC-IDS2018": 0, "CIC-IDS2017": 1}
        g = g.assign(_o=g["dataset"].map(lambda d: ds_order.get(d, 9))).sort_values(["_o", "attackers"])
        last_ds = None
        for (_, dsn, k), gk in g.groupby(["_o", "dataset", "attackers"], sort=True):
            if dsn != last_ds:   # panel row naming the capture
                rows.append({"Attack sources kept": dsn, "Measure": "",
                             **{DISPLAY.get(m, m): "" for m in GS_METHODS}})
                last_ds = dsn
            for met, lab in (("Wn", "W (slot)"), ("AP", "AP")):
                if met not in gk.columns:
                    continue
                row = {"Attack sources kept": str(int(k)), "Measure": lab}
                for m in GS_METHODS:
                    v = gk.loc[gk.method == m, met]
                    if len(v):
                        sd = v.std(ddof=1) if len(v) > 1 else np.nan
                        row[DISPLAY.get(m, m)] = _pm(float(v.mean()), float(sd), 3)
                rows.append(row)
        _write_table(pd.DataFrame(rows), tables, "group_size")
    if sens_rows:
        sdf = pd.DataFrame(sens_rows)
        keys = [_sens_key(d, prm, v) for d, prm, v in zip(sdf["dataset"], sdf["parameter"], sdf["value"])]
        sdf = sdf.iloc[sorted(range(len(sdf)), key=lambda i: keys[i])].reset_index(drop=True)
        out_s = pd.DataFrame({
            "Capture": sdf["dataset"],
            "Setting": [SENS_PARAM.get(prm, prm) for prm in sdf["parameter"]],
            "Value": [SENS_VALUE.get(str(v), str(v)) + (" (default)" if SENS_DEFAULT.get(prm) == str(v) else "")
                      for prm, v in zip(sdf["parameter"], sdf["value"])],
            "W (slot) CrossPeer": sdf["Wn CrossPeer"], "AP CrossPeer": sdf["AP CrossPeer"],
            "F1 CrossPeer": sdf["F1 CrossPeer"], "W (slot) Energy": sdf["Wn Energy"],
            "AP Energy": sdf["AP Energy"], "F1 Energy": sdf["F1 Energy"]})
        out_s.to_csv(tables / "sensitivity_raw.csv", index=False)
        disp = []
        for cap, part in out_s.groupby("Capture", sort=False):
            disp.append({c: "" for c in out_s.columns if c != "Capture"} | {"Setting": cap})
            disp += part.drop(columns="Capture").to_dict("records")
        _write_table(pd.DataFrame(disp), tables, "sensitivity")
    write_json(results / "manuscript_values.json", values)
    # ---------------------------------------------------------------- figures
    try:
        from .figures import make_all
        make_all(results, runs)
    except Exception as exc:  # noqa: BLE001
        log(f"WARNING: figure generation failed: {exc}")
    summary = ["# CrossPeer results summary", ""]
    for name in ("main_results", "ablation", "scoring_rules", "per_attack", "dataset_stats", "group_size",
                 "forecast_validation", "sensitivity", "runtime"):
        p = tables / f"{name}.md"
        if p.exists():
            summary += [f"## {name}", "", p.read_text(encoding="utf-8"), ""]
    (results / "SUMMARY.md").write_text("\n".join(summary), encoding="utf-8")
    log(f"Report written: {results / 'SUMMARY.md'}, {len(values)} manuscript values")
    return values
