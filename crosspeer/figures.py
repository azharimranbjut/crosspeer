"""Static figures for the manuscript (PNG at 300 dpi and vector PDF)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .utils import log, read_json  # noqa: E402

# Validated categorical order (fixed per entity, never cycled)
SLOT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
COLOR = {"CrossPeer": SLOT[0], "Energy": SLOT[1], "Late": SLOT[2], "PeerKernel": SLOT[3], "AE": SLOT[4],
         "IForest": SLOT[5], "kNN": SLOT[6], "AE-flow": SLOT[7], "Static": "#8a8a8a", "Service": "#b0b0b0",
         "Signed": "#5c5c5c"}
LABEL = {"CrossPeer": "CrossPeer", "Energy": "Residual energy", "Late": "Additive fusion",
         "PeerKernel": "Peer kernel only", "AE": "Autoencoder (source)", "IForest": "Isolation Forest",
         "kNN": "k-NN distance", "AE-flow": "Autoencoder (flow)", "Static": "Static Mahalanobis",
         "Service": "Service energy", "Signed": "Signed peer"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
DS_NAME = {"cicids2018": "CSE-CIC-IDS2018", "cicids2017": "CIC-IDS2017"}


def _style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "legend.frameon": False, "legend.fontsize": 7.5, "savefig.dpi": 300,
        "lines.linewidth": 1.6, "figure.dpi": 110})


def _save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", bbox_inches="tight", facecolor="white")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _first_dir(runs: dict, ds: str) -> Path | None:
    main = sorted(runs.get(ds, {}).get("main", []), key=lambda r: r["seed"])
    return Path(main[0]["_dir"]) if main else None


def fig_timeline(results: Path, runs: dict, out: Path):
    dss = [d for d in ("cicids2018", "cicids2017") if _first_dir(runs, d) and (_first_dir(runs, d) / "timeline.csv").exists()]
    if not dss:
        return
    fig, axes = plt.subplots(len(dss), 1, figsize=(7.0, 2.1 * len(dss)), squeeze=False)
    shade = {"fit": "#f4f4f4", "val": "#eaeaea", "cal": "#e0e0e0", "test": "#ffffff"}
    for ax, ds in zip(axes[:, 0], dss):
        t = pd.read_csv(_first_dir(runs, ds) / "timeline.csv")
        x = np.arange(len(t))
        for p in ("fit", "val", "cal", "test"):
            sel = np.flatnonzero(t["period"].to_numpy() == p)
            if sel.size:
                ax.axvspan(sel[0] - 0.5, sel[-1] + 0.5, color=shade[p], lw=0, zorder=0)
                narrow = (sel[-1] - sel[0] + 1) < 0.06 * len(t)
                ax.text((sel[0] + sel[-1]) / 2, 0.97, p, transform=ax.get_xaxis_transform(), ha="center",
                        va="top", fontsize=6.5, color=INK2, rotation=90 if narrow else 0)
        ax.plot(x, t["benign_sources"], color=SLOT[0], lw=1.0, label="Benign source-slots")
        ax.plot(x, t["attack_sources"], color=SLOT[1], lw=1.2, label="Attack source-slots")
        ax.set_yscale("symlog", linthresh=10)
        ax.set_ylim(0, max(float(t["benign_sources"].max()), float(t["attack_sources"].max()), 10.0) * 15)
        ax.set_ylabel("Source-slots per slot")
        ax.set_title(DS_NAME.get(ds, ds), loc="right", pad=4)
        ax.set_xlim(-0.5, len(t) - 0.5)
        ax.set_xlabel("Active slot index (chronological)")
        ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=2, borderaxespad=0)
    fig.tight_layout()
    _save(fig, out, "fig_timeline")


def fig_pr(results: Path, runs: dict, out: Path):
    from matplotlib.lines import Line2D
    from sklearn.metrics import precision_recall_curve
    dss = [d for d in ("cicids2018", "cicids2017") if _first_dir(runs, d) and (_first_dir(runs, d) / "test_scores.parquet").exists()]
    if not dss:
        return
    methods = ["CrossPeer", "PeerKernel", "Energy", "kNN", "Static", "AE", "IForest"]
    fig, axes = plt.subplots(1, len(dss), figsize=(3.5 * len(dss), 3.0), squeeze=False)
    seen = {}
    for ax, ds in zip(axes[0], dss):
        df = pd.read_parquet(_first_dir(runs, ds) / "test_scores.parquet", columns=["label"] + methods)
        y = df["label"].to_numpy().astype(bool)
        for m in methods:
            if m not in df:
                continue
            p, r, _ = precision_recall_curve(y, np.nan_to_num(df[m].to_numpy(), nan=-1e30))
            if r.size > 6000:   # thin the drawn curve; the curve itself is computed on all scores
                keep = np.unique(np.r_[0, np.linspace(0, r.size - 1, 6000).astype(int), r.size - 1])
                p, r = p[keep], r[keep]
            (ln,) = ax.plot(r, p, color=COLOR[m], lw=1.8 if m == "CrossPeer" else 1.2, label=LABEL[m],
                            zorder=3 if m == "CrossPeer" else 2)
            seen.setdefault(m, ln)
        ax.axhline(y.mean(), color=INK2, lw=0.8, ls="--")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title(DS_NAME.get(ds, ds), loc="left")
    handles = [seen[m] for m in methods if m in seen] + [Line2D([], [], color=INK2, lw=0.8, ls="--")]
    labels = [LABEL[m] for m in methods if m in seen] + ["Prevalence"]
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    _save(fig, out, "fig_pr_curves")


def fig_within_slot(results: Path, runs: dict, out: Path):
    """Network-wide ranking within slots, W (slot), per method with 95% block-bootstrap intervals."""
    methods = ["CrossPeer", "PeerKernel", "Energy", "Late", "Service", "Static", "IForest", "kNN", "AE", "AE-flow"]
    dss = [d for d in ("cicids2018", "cicids2017") if runs.get(d, {}).get("main")]
    if not dss:
        return
    fig, axes = plt.subplots(1, len(dss), figsize=(3.6 * len(dss), 3.2), squeeze=False, sharey=True)
    for ax, ds in zip(axes[0], dss):
        main = runs[ds]["main"]
        boot = sorted(main, key=lambda r: r["seed"])[0].get("bootstrap", {})
        ms = [m for m in methods if m in main[0]["metrics"]]
        vals = np.array([np.nanmean([r["metrics"][m].get("Wn", np.nan) for r in main]) for m in ms])
        lo = np.array([boot.get(m, {}).get("Wn", [np.nan, np.nan])[0] for m in ms], dtype=float)
        hi = np.array([boot.get(m, {}).get("Wn", [np.nan, np.nan])[1] for m in ms], dtype=float)
        ypos = np.arange(len(ms))[::-1]
        for yv, v, l, h, m in zip(ypos, vals, lo, hi, ms):
            if not np.isfinite(v):
                continue
            if np.isfinite(l) and np.isfinite(h):
                ax.plot([l, h], [yv, yv], color=INK2, lw=1.0, zorder=2)
            ax.scatter([v], [yv], s=34 if m == "CrossPeer" else 22, color=COLOR.get(m, "#9a9a9a"),
                       edgecolors="white", linewidths=1.0, zorder=3)
        finite = np.concatenate([vals[np.isfinite(vals)], lo[np.isfinite(lo)]])
        left = 0.5 if finite.size == 0 else max(0.0, min(0.5, float(np.floor((finite.min() - 0.02) * 20) / 20)))
        if finite.size and finite.min() > 0.9:
            left = float(np.floor((finite.min() - 0.005) * 100) / 100)
        ax.set_xlim(left, 1.0 + (1.0 - left) * 0.04)
        if left <= 0.5:
            ax.axvline(0.5, color=INK2, lw=0.8, ls="--")
        ax.set_yticks(ypos)
        ax.set_yticklabels([LABEL.get(m, m) for m in ms])
        ax.set_xlabel("W (slot): ranking probability within a slot")
        ax.set_title(DS_NAME.get(ds, ds), loc="left")
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    _save(fig, out, "fig_within_slot")


def fig_group_size(results: Path, runs: dict, out: Path):
    p = results / "tables" / "group_size_raw.csv"
    if not p.exists():
        return
    g = pd.read_csv(p)
    for ds_name, gd in g.groupby("dataset"):
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), squeeze=False)
        for ax, (met, lab) in zip(axes[0], (("Wn", "W (slot)"), ("AP", "Average precision"))):
            if met not in gd.columns:
                continue
            for m in ["CrossPeer", "PeerKernel", "Energy", "kNN", "AE"]:
                d = gd[gd.method == m].groupby("attackers")[met].agg(["mean", "min", "max"]).reset_index()
                if d.empty:
                    continue
                err = np.vstack([(d["mean"] - d["min"]).clip(lower=0), (d["max"] - d["mean"]).clip(lower=0)])
                wide = m == "kNN"   # drawn wider and underneath, so it stays visible where lines coincide
                ax.errorbar(d["attackers"], d["mean"], yerr=err, color=COLOR[m], marker="o", ms=6.5 if wide else 4.5,
                            lw=3.2 if wide else (1.8 if m == "CrossPeer" else 1.2), capsize=2, label=LABEL[m],
                            zorder=1.5 if wide else (3 if m == "CrossPeer" else 2))
            ax.set_xlabel("Attack sources kept in the test period")
            ax.set_ylabel(lab)
            ax.set_ylim(-0.02, 1.02)
        axes[0, 0].set_title(ds_name, loc="left")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=7, bbox_to_anchor=(0.5, -0.02))
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        _save(fig, out, "fig_group_size" + ("" if ds_name == "CSE-CIC-IDS2018" else "_" + ds_name.replace("-", "")))


def fig_case_study(results: Path, runs: dict, out: Path, ds: str = "cicids2018"):
    """Scores of the attacking sources and of the highest-scoring benign sources around the first attack onset,
    across the whole network (all services), as ranked by CrossPeer."""
    d = _first_dir(runs, ds) or _first_dir(runs, "cicids2017")
    if d is None or not (d / "test_scores.parquet").exists():
        return
    ds = "cicids2018" if _first_dir(runs, "cicids2018") == d else "cicids2017"
    score = "CrossPeer"
    df = pd.read_parquet(d / "test_scores.parquet", columns=["slot", "svc", "src", "label", score])
    pos = df[df["label"]]
    if pos.empty:
        return
    victim = pos["svc"].value_counts().idxmax()
    onset = int(pos.loc[pos["svc"] == victim, "slot"].min())
    slots = np.arange(onset - 20, onset + 41)
    win = df[(df["slot"] >= slots[0]) & (df["slot"] <= slots[-1])]
    per = win.groupby(["src", "slot"]).agg(score=(score, "max"), label=("label", "max")).reset_index()
    att_src = per.loc[per["label"], "src"].value_counts().index.tolist()[:12]
    ben = per[~per["src"].isin(set(per.loc[per["label"], "src"]))]
    top_ben = ben.groupby("src")["score"].max().sort_values(ascending=False).index.tolist()[:12]
    srcs = att_src + top_ben
    mat = np.full((len(srcs), slots.size), np.nan)
    lab = np.zeros((len(srcs), slots.size), dtype=bool)
    idx = {s_: i for i, s_ in enumerate(srcs)}
    for row in per[per["src"].isin(srcs)].itertuples():
        mat[idx[row.src], row.slot - slots[0]] = row.score
        lab[idx[row.src], row.slot - slots[0]] = row.label
    names = pd.read_parquet(d / "source_names.parquet").set_index("src")["name"]
    thr = np.nan
    mp = d / "metrics.json"
    if mp.exists():
        thr = read_json(mp).get("thresholds", {}).get(score, np.nan)
    fig = plt.figure(figsize=(7.0, 4.8))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 3.4], hspace=0.08)
    ax0 = fig.add_subplot(gs[0])
    n_att = per[per["label"]].groupby("slot")["src"].nunique().reindex(slots, fill_value=0)
    ax0.plot(slots - onset, n_att.to_numpy(), color=SLOT[1], lw=1.4, label="Attack sources active")
    if np.isfinite(thr):
        n_fa = per[(~per["label"]) & (per["score"] > thr)].groupby("slot")["src"].nunique().reindex(slots, fill_value=0)
        ax0.plot(slots - onset, n_fa.to_numpy(), color=SLOT[0], lw=1.2, label="Benign sources above threshold")
    ax0.set_ylabel("Sources")
    ax0.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=7)
    plt.setp(ax0.get_xticklabels(), visible=False)
    ax0.set_xlim(-20.5, 40.5)
    ax1 = fig.add_subplot(gs[1], sharex=ax0)
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", ["#f4f8fe", "#9dc8f7", "#338ced", "#1757ac", "#0e3d7e"])
    finite = mat[np.isfinite(mat)]
    vmax = np.quantile(finite, 0.98) if finite.size else 1
    im = ax1.imshow(mat, aspect="auto", cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest",
                    extent=(-20.5, 40.5, len(srcs) - 0.5, -0.5))
    rr, cc = np.nonzero(lab)
    ax1.scatter(cc - 20, rr, s=7, facecolors="none", edgecolors=SLOT[1], linewidths=0.6)
    if att_src and top_ben:
        ax1.axhline(len(att_src) - 0.5, color=INK2, lw=0.8)
    ax1.set_yticks(range(len(srcs)))
    ax1.set_yticklabels([str(names.get(s_, s_)) for s_ in srcs], fontsize=6)
    ax1.set_xlabel("Slots relative to the first attack slot")
    ax1.grid(False)
    cb = fig.colorbar(im, ax=ax1, fraction=0.025, pad=0.01)
    cb.set_label("CrossPeer score", fontsize=7)
    _save(fig, out, "fig_case_study")


def fig_episode(results: Path, runs: dict, out: Path):
    p = results / "tables" / "episodes.csv"
    if not p.exists():
        return
    e = pd.read_csv(p)
    order = ["CSE-CIC-IDS2018", "CIC-IDS2017"]
    dss = [d for d in order if d in set(e["dataset"])] + [d for d in e["dataset"].unique() if d not in order]
    fig, axes = plt.subplots(1, len(dss), figsize=(3.5 * len(dss), 2.8), squeeze=False, sharey=True)
    for ax, ds_name in zip(axes[0], dss):
        d = e[e.dataset == ds_name]
        bins = list(dict.fromkeys(d["minutes"]))
        x = np.arange(len(bins))
        for base in ("CrossPeer", "Energy"):
            for var, ls in ((base, "-"), (f"{base} [ungated]", "--")):
                dd = d[d.variant == var].set_index("minutes").reindex(bins)
                if dd["recall"].notna().any():
                    ax.plot(x, dd["recall"], color=COLOR[base], ls=ls, marker="o", ms=4,
                            label=f"{LABEL[base]}{' (ungated)' if 'ungated' in var else ''}")
        ax.set_xticks(x)
        ax.set_xticklabels([b.replace("-100000", "+") for b in bins], rotation=0)
        ax.set_xlabel("Minutes since attack onset at the service")
        ax.set_ylabel("Recall at calibrated threshold")
        ax.set_ylim(0, 1.02)
        ax.set_title(ds_name, loc="left")
    axes[0, -1].legend(loc="upper left", fontsize=7)
    fig.tight_layout()
    _save(fig, out, "fig_episode")


def fig_sensitivity(results: Path, runs: dict, out: Path):
    from matplotlib.lines import Line2D
    p = results / "tables" / "sensitivity_raw.csv"
    if not p.exists():
        return
    s = pd.read_csv(p, dtype=str, keep_default_na=False)
    if "Setting" not in s.columns or "Capture" not in s.columns:
        return
    params = list(dict.fromkeys(s["Setting"]))
    ncol = 3
    nrow = int(np.ceil(len(params) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.0, 2.25 * nrow + 0.5), squeeze=False)
    styles = {"CSE-CIC-IDS2018": ("-", "o"), "CIC-IDS2017": ("--", "s")}
    for k, prm in enumerate(params):
        ax = axes[k // ncol, k % ncol]
        d = s[s["Setting"] == prm]
        cats = list(dict.fromkeys(d["Value"]))
        pos = {c: i for i, c in enumerate(cats)}
        for i, c in enumerate(cats):
            if c.endswith("(default)"):
                ax.axvspan(i - 0.35, i + 0.35, color="#f0f0f0", zorder=0, lw=0)
        for ds_name, dd in d.groupby("Capture", sort=False):
            ls, mk = styles.get(ds_name, ("-", "o"))
            x = [pos[c] for c in dd["Value"]]
            for m, col in (("CrossPeer", COLOR["CrossPeer"]), ("Energy", COLOR["Energy"])):
                y = pd.to_numeric(dd[f"AP {m}"], errors="coerce")
                ax.plot(x, y, color=col, ls=ls, marker=mk, ms=4, lw=1.6 if m == "CrossPeer" else 1.2,
                        zorder=3 if m == "CrossPeer" else 2)
        ax.set_xticks(range(len(cats)))
        ax.set_xticklabels([c.replace(" (default)", "").replace("Address, port, protocol", "Addr., port, proto.")
                            for c in cats], fontsize=7)
        ax.set_xlim(-0.5, len(cats) - 0.5)
        ax.set_ylim(bottom=0)
        ax.set_title(prm, loc="left", fontsize=8.5)
        if k % ncol == 0:
            ax.set_ylabel("Average precision")
    for k in range(len(params), nrow * ncol):
        axes[k // ncol, k % ncol].axis("off")
    handles = [Line2D([], [], color=COLOR["CrossPeer"], lw=1.6), Line2D([], [], color=COLOR["Energy"], lw=1.2),
               Line2D([], [], color=INK2, ls="-", marker="o", ms=4), Line2D([], [], color=INK2, ls="--", marker="s", ms=4)]
    labels = ["CrossPeer", "Residual energy", "CSE-CIC-IDS2018", "CIC-IDS2017"]
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=7.5, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    _save(fig, out, "fig_sensitivity")


def make_all(results: Path, runs: dict):
    _style()
    out = results / "figures"
    for fn in (fig_timeline, fig_pr, fig_within_slot, fig_group_size, fig_case_study, fig_episode, fig_sensitivity):
        try:
            fn(results, runs, out)
        except Exception as exc:  # noqa: BLE001
            log(f"WARNING: {fn.__name__} failed: {exc}")
    log(f"Figures written to {out}")
