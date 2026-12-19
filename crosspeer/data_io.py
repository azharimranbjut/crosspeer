"""Read CICFlowMeter CSV exports into a clean, cached Parquet flow table.

Only exports that carry flow identifiers (source IP, destination IP,
destination port, protocol, timestamp) can support source ranking. The
"MachineLearningCVE" copy of CIC-IDS2017 and nine of the ten processed
CSE-CIC-IDS2018 day files lack them; those files are listed and skipped.

Known quirks handled here:
* leading spaces in CIC-IDS2017 column names and a duplicated header column;
* CIC-IDS2017 timestamps written without an AM/PM marker (afternoon hours
  appear as 1 to 5) and sometimes without seconds;
* Windows-1252 dashes in the CIC-IDS2017 web-attack labels;
* empty trailing rows, "Infinity" and "NaN" strings, and header lines repeated
  inside some CSE-CIC-IDS2018 files.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .utils import log, write_json, read_json

ID_ALIASES = {
    "flow id": "flow_id", "flowid": "flow_id",
    "source ip": "src_ip", "src ip": "src_ip", "srcip": "src_ip", "src_ip": "src_ip", "ipv4_src_addr": "src_ip",
    "source port": "src_port", "src port": "src_port", "src_port": "src_port", "l4_src_port": "src_port",
    "destination ip": "dst_ip", "dst ip": "dst_ip", "dstip": "dst_ip", "dst_ip": "dst_ip", "ipv4_dst_addr": "dst_ip",
    "destination port": "dst_port", "dst port": "dst_port", "dst_port": "dst_port", "l4_dst_port": "dst_port",
    "protocol": "protocol",
    "timestamp": "timestamp",
    "label": "label",
}
META_DROP = {"id", "attempted category", "fwd header length.1", "flow_id", "unnamed: 0"}
REQUIRED = ["src_ip", "dst_ip", "dst_port", "protocol", "timestamp", "label"]
NA_VALUES = ["", "NaN", "nan", "NAN", "Infinity", "-Infinity", "infinity", "-infinity", "inf", "-inf",
             "Inf", "-Inf", "INF", "-INF"]
TS_FORMATS = ["%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M", "%d/%m/%Y %I:%M:%S %p", "%d/%m/%Y %I:%M %p",
              "ISO8601", "%m/%d/%Y %H:%M:%S", "%m/%d/%Y %H:%M"]
BENIGN_NAMES = {"benign", "normal"}


# --------------------------------------------------------------------------- schema
def read_columns(path: Path) -> list[str]:
    return list(pd.read_csv(path, nrows=0, encoding="latin-1").columns)


def classify_columns(raw_cols: list[str]) -> tuple[dict, list[str], list[str]]:
    """Return (canonical id -> raw name, raw feature names, missing required ids)."""
    ids: dict[str, str] = {}
    feats: list[str] = []
    for raw in raw_cols:
        key = raw.strip().lower()
        if key in ID_ALIASES:
            canon = ID_ALIASES[key]
            if canon not in ids:
                ids[canon] = raw
        elif key in META_DROP:
            continue
        else:
            feats.append(raw)
    missing = [c for c in REQUIRED if c not in ids]
    return ids, feats, missing


def list_csv_files(raw_dir: Path) -> list[Path]:
    files = sorted(p for p in Path(raw_dir).rglob("*") if p.is_file() and p.suffix.lower() == ".csv")
    if not files:
        raise FileNotFoundError(f"No CSV files found under {raw_dir}")
    return files


def inspect_raw(raw_dir: str | Path) -> pd.DataFrame:
    rows = []
    for path in list_csv_files(Path(raw_dir)):
        try:
            cols = read_columns(path)
            ids, feats, missing = classify_columns(cols)
            sample = pd.read_csv(path, nrows=2000, encoding="latin-1", usecols=[ids["label"]] if "label" in ids else None)
            labels = sample.iloc[:, 0].astype(str).str.strip().value_counts().head(4).to_dict() if "label" in ids else {}
            rows.append(dict(file=str(path.relative_to(raw_dir)), size_mb=round(path.stat().st_size / 2**20, 1),
                             n_columns=len(cols), n_features=len(feats),
                             usable=not missing, missing=",".join(missing), first_labels=labels))
        except Exception as exc:  # noqa: BLE001
            rows.append(dict(file=str(path), usable=False, missing=f"read error: {exc}"))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- cleaning
def clean_labels(series: pd.Series) -> pd.Series:
    s = series.astype("string").str.strip()
    s = s.str.replace(r"\s+", " ", regex=True)
    s = s.str.replace(r"Web Attack\s*[^A-Za-z0-9 ]+\s*", "Web Attack - ", regex=True)
    s = s.str.replace(r"Web Attack - +", "Web Attack - ", regex=True)
    lower = s.str.lower()
    s = s.mask(lower.isin(BENIGN_NAMES), "BENIGN")
    return s


def detect_ts_format(values: pd.Series) -> str:
    sample = values.dropna().astype(str).str.strip()
    sample = sample[sample.str.len() > 0].head(5000)
    if sample.empty:
        raise ValueError("Timestamp column is empty")
    for fmt in TS_FORMATS:
        try:
            parsed = pd.to_datetime(sample, format=fmt, errors="coerce")
        except (ValueError, TypeError):
            continue
        if parsed.notna().mean() >= 0.995:
            return fmt
    return "mixed"


def parse_timestamps(values: pd.Series, fmt: str) -> pd.Series:
    vals = values.astype("string").str.strip()
    if fmt == "mixed":
        dt = pd.to_datetime(vals, format="mixed", dayfirst=True, errors="coerce")
    else:
        dt = pd.to_datetime(vals, format=fmt, errors="coerce")
    if getattr(dt.dt, "tz", None) is not None:
        dt = dt.dt.tz_convert(None)
    return dt


def to_epoch_seconds(dt: pd.Series) -> np.ndarray:
    return (dt - pd.Timestamp("1970-01-01")).dt.total_seconds().to_numpy(dtype=np.float64)


def find_repeated_headers(path: Path, header_line: str, limit: int | None = None) -> list[int]:
    """Line numbers (0-based, header is line 0) of header lines repeated inside the file."""
    target = header_line.strip()
    hits: list[int] = []
    with open(path, "r", encoding="latin-1", newline="") as fh:
        for i, line in enumerate(fh):
            if i and line.strip() == target:
                hits.append(i)
            if limit and i > limit:
                break
    return hits


# --------------------------------------------------------------------------- preparation
PREP_VERSION = 2  # bump when preparation changes results; older caches are rebuilt automatically


def scan_clock_hours(path: Path, ts_col: str, chunk_rows: int) -> np.ndarray:
    """Count flows per clock hour (0-23) as written in the file, reading only the timestamp column."""
    counts = np.zeros(24, dtype=np.int64)
    fmt = None
    for chunk in pd.read_csv(path, encoding="latin-1", usecols=[ts_col], dtype={ts_col: "string"},
                             chunksize=chunk_rows, keep_default_na=True):
        vals = chunk[ts_col]
        if fmt is None:
            fmt = detect_ts_format(vals)
        hrs = parse_timestamps(vals, fmt).dt.hour.dropna().to_numpy().astype(np.int64)
        counts += np.bincount(hrs, minlength=24)[:24]
    return counts


def twelve_hour_clock(hours: np.ndarray) -> bool:
    """A working-day capture written on a 12-hour clock without AM/PM shows hours 1-12 only and
    afternoon hours as 1-7; a 24-hour clock shows hours of 13 or more (or 0)."""
    return bool(hours[13:].sum() == 0 and hours[0] == 0 and hours[1:8].sum() > 0)


def _chunk_frames(path: Path, ids: dict, feats: list[str], chunk_rows: int, robust: bool, skip: list[int]):
    usecols = [ids[c] for c in REQUIRED + (["src_port"] if "src_port" in ids else [])] + feats
    if robust:
        dtypes = {c: "string" for c in usecols}
    else:
        dtypes = {c: "float32" for c in feats}
        for c in ("src_ip", "dst_ip", "timestamp", "label"):
            dtypes[ids[c]] = "string"
        for c in ("dst_port", "protocol", "src_port"):
            if c in ids:
                dtypes[ids[c]] = "float64"
    return pd.read_csv(path, encoding="latin-1", usecols=usecols, dtype=dtypes, na_values=NA_VALUES,
                       keep_default_na=True, chunksize=chunk_rows, skiprows=skip or None)


def _normalise_chunk(df: pd.DataFrame, ids: dict, feats: list[str], fmt: str | None, fix12: bool,
                     file_id: int, robust: bool) -> tuple[pd.DataFrame, str, dict]:
    stats = {"rows_in": len(df)}
    rename = {ids[c]: c for c in ids if ids[c] in df.columns}
    rename.update({f: f.strip() for f in feats})
    df = df.rename(columns=rename)
    feat_names = [f.strip() for f in feats]
    df = df[df["label"].notna() & df["src_ip"].notna() & df["dst_ip"].notna() & df["timestamp"].notna()]
    lab = df["label"].astype("string").str.strip()
    df = df[lab.str.lower() != "label"]          # repeated header rows
    if robust:
        for c in feat_names + ["dst_port", "protocol"] + (["src_port"] if "src_port" in df.columns else []):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df[feat_names] = df[feat_names].astype("float32")
    if fmt is None:
        fmt = detect_ts_format(df["timestamp"])
    dt = parse_timestamps(df["timestamp"], fmt)
    if dt.isna().mean() > 0.05:
        fmt = detect_ts_format(df["timestamp"])
        dt = parse_timestamps(df["timestamp"], fmt)
    ok = dt.notna() & df["dst_port"].notna() & df["protocol"].notna()
    stats["bad_time_or_port"] = int((~ok).sum())
    df, dt = df[ok], dt[ok]
    ts = to_epoch_seconds(dt)
    if fix12:
        ts = ts + np.where(dt.dt.hour.to_numpy() < 8, 12 * 3600.0, 0.0)
    out = pd.DataFrame({
        "src_ip": df["src_ip"].astype("string").str.strip().to_numpy(),
        "dst_ip": df["dst_ip"].astype("string").str.strip().to_numpy(),
        "src_port": (df["src_port"].fillna(-1).to_numpy().astype(np.int32) if "src_port" in df.columns
                     else np.full(len(df), -1, np.int32)),
        "dst_port": df["dst_port"].to_numpy().astype(np.int32),
        "protocol": df["protocol"].to_numpy().astype(np.int16),
        "ts": ts,
        "label": clean_labels(df["label"]).to_numpy(),
        "file_id": np.full(len(df), file_id, np.int16),
    })
    feat_block = df[feat_names].to_numpy(dtype=np.float32, copy=True)
    feat_block[~np.isfinite(feat_block)] = np.nan
    out = pd.concat([out, pd.DataFrame(feat_block, columns=feat_names)], axis=1)
    stats["rows_out"] = len(out)
    return out, fmt, stats


def prepare(cfg: dict, force: bool = False) -> Path:
    dataset = cfg["dataset"]
    raw_dir = Path(cfg["raw_dir"])
    out_dir = Path(cfg["processed_dir"]) / dataset
    flows_dir = out_dir / "flows"
    manifest_path = out_dir / "manifest.json"
    if manifest_path.exists() and not force:
        if read_json(manifest_path).get("prep_version") == PREP_VERSION:
            log(f"Prepared data found at {out_dir} (use --force to rebuild).")
            return out_dir
        log(f"Prepared data at {out_dir} come from an older preparation version; rebuilding.")
    flows_dir.mkdir(parents=True, exist_ok=True)
    for old in flows_dir.glob("*.parquet"):
        old.unlink()
    fix_cfg = str(cfg.get("fix_12h_clock", "auto")).lower()
    manifest = {"dataset": dataset, "raw_dir": str(raw_dir), "fix_12h_clock": fix_cfg,
                "prep_version": PREP_VERSION, "files": []}
    feature_sets = []
    file_id = 0
    for path in list_csv_files(raw_dir):
        cols = read_columns(path)
        ids, feats, missing = classify_columns(cols)
        entry = {"file": str(path.relative_to(raw_dir)), "n_columns": len(cols)}
        if missing:
            entry.update(usable=False, reason="missing identifier columns: " + ", ".join(missing))
            log(f"SKIP {path.name}: {entry['reason']}")
            manifest["files"].append(entry)
            continue
        log(f"Reading {path.name} ({path.stat().st_size / 2**20:.0f} MB, {len(feats)} features)")
        with open(path, "r", encoding="latin-1", newline="") as fh:
            header_line = fh.readline()
        hours = None
        if fix_cfg in ("true", "yes", "1"):
            fix12 = True
        elif fix_cfg in ("false", "no", "0"):
            fix12 = False
        else:
            hours = scan_clock_hours(path, ids["timestamp"], cfg["chunk_rows"])
            fix12 = twelve_hour_clock(hours)
            present = [h for h in range(24) if hours[h] > 0]
            log(f"  clock hours in file: {present[0] if present else '-'} to {present[-1] if present else '-'}; "
                + ("12-hour clock without AM/PM: adding 12 h to times before 08:00" if fix12
                   else "24-hour clock or morning only: times kept"))
        attempts = [(False, []), (False, None), (True, [])]
        done = False
        for robust, skip in attempts:
            if skip is None:
                skip = find_repeated_headers(path, header_line)
                log(f"  repeated header lines found: {len(skip)}")
            parts, fmt, totals, labels = [], None, {}, {}
            try:
                for k, chunk in enumerate(_chunk_frames(path, ids, feats, cfg["chunk_rows"], robust, skip)):
                    frame, fmt, st = _normalise_chunk(chunk, ids, feats, fmt, fix12, file_id, robust)
                    for key, val in st.items():
                        totals[key] = totals.get(key, 0) + val
                    for lab, cnt in frame["label"].value_counts().items():
                        labels[str(lab)] = labels.get(str(lab), 0) + int(cnt)
                    part = flows_dir / f"part-{file_id:03d}-{k:04d}.parquet"
                    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), part, compression="zstd")
                    parts.append(part)
                done = True
                break
            except (ValueError, TypeError) as exc:
                log(f"  parse attempt failed ({'robust' if robust else 'fast'} mode): {str(exc)[:160]}")
                for p in parts:
                    p.unlink(missing_ok=True)
        if not done:
            entry.update(usable=False, reason="could not parse file")
            manifest["files"].append(entry)
            continue
        ts_min = ts_max = None
        if parts:
            tcol = pa.concat_tables([pq.read_table(p, columns=["ts"]) for p in parts]).column("ts")
            if len(tcol):
                ts_min, ts_max = float(pc.min(tcol).as_py()), float(pc.max(tcol).as_py())
        entry.update(usable=True, file_id=file_id, ts_format=fmt, rows=totals, labels=labels,
                     clock_12h_fixed=fix12, raw_hour_counts=(hours.tolist() if hours is not None else None),
                     features=[f.strip() for f in feats], ts_min=ts_min, ts_max=ts_max,
                     ts_min_text=str(pd.to_datetime(ts_min, unit="s")) if ts_min is not None else None,
                     ts_max_text=str(pd.to_datetime(ts_max, unit="s")) if ts_max is not None else None)
        feature_sets.append([f.strip() for f in feats])
        manifest["files"].append(entry)
        log(f"  kept {totals.get('rows_out', 0):,} of {totals.get('rows_in', 0):,} rows; "
            f"time format {fmt}; attack labels: "
            f"{ {k: v for k, v in labels.items() if k != 'BENIGN'} }")
        file_id += 1
    if not feature_sets:
        write_json(manifest_path, manifest)
        raise RuntimeError(
            "No usable CSV files: every file lacks source/destination/timestamp columns. "
            "CrossPeer ranks sources, so it needs the flow exports with identifiers "
            "(CIC-IDS2017 'GeneratedLabelledFlows/TrafficLabelling' CSVs; the CSE-CIC-IDS2018 "
            "'Thuesday-20-02-2018_TrafficForML_CICFlowMeter.csv' file, or the corrected releases by "
            "Engelen et al. and Liu et al.). See README.md, section 'Data'.")
    common = [f for f in feature_sets[0] if all(f in s for s in feature_sets[1:])]
    manifest["features"] = common
    manifest["total_rows"] = int(sum(f.get("rows", {}).get("rows_out", 0) for f in manifest["files"]))
    write_json(manifest_path, manifest)
    log(f"Prepared {manifest['total_rows']:,} flows with {len(common)} common features -> {out_dir}")
    return out_dir


def load_manifest(cfg: dict) -> dict:
    path = Path(cfg["processed_dir"]) / cfg["dataset"] / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run 'python -m crosspeer prepare' first.")
    return read_json(path)


def part_files(cfg: dict) -> list[Path]:
    return sorted((Path(cfg["processed_dir"]) / cfg["dataset"] / "flows").glob("part-*.parquet"))


def load_identifiers(cfg: dict) -> dict:
    """Load identifier columns for all flows, in part-file order, with factorised IPs."""
    parts = part_files(cfg)
    if not parts:
        raise FileNotFoundError("No prepared parquet parts found. Run 'python -m crosspeer prepare'.")
    cols = ["src_ip", "dst_ip", "src_port", "dst_port", "protocol", "ts", "label", "file_id"]
    tables = [pq.read_table(p, columns=cols) for p in parts]
    sizes = [t.num_rows for t in tables]
    table = pa.concat_tables(tables)
    out = {"part_sizes": np.array(sizes, dtype=np.int64)}
    for c in ("src_ip", "dst_ip"):
        enc = pc.dictionary_encode(table.column(c).combine_chunks())
        out[c] = enc.indices.to_numpy(zero_copy_only=False).astype(np.int32)
        out[c + "_names"] = np.array(enc.dictionary.to_pylist(), dtype=object)
    lab = pc.dictionary_encode(table.column("label").combine_chunks())
    out["label_code"] = lab.indices.to_numpy(zero_copy_only=False).astype(np.int16)
    out["label_names"] = np.array(lab.dictionary.to_pylist(), dtype=object)
    for c in ("src_port", "dst_port", "file_id"):
        out[c] = table.column(c).to_numpy().astype(np.int32)
    out["protocol"] = table.column("protocol").to_numpy().astype(np.int16)
    out["ts"] = table.column("ts").to_numpy().astype(np.float64)
    return out


def iter_feature_blocks(cfg: dict, features: list[str], rows_mask: np.ndarray | None = None):
    """Yield (offset, float32 block) per part file in the same order as load_identifiers."""
    offset = 0
    for p in part_files(cfg):
        tbl = pq.read_table(p, columns=features)
        block = np.column_stack([tbl.column(f).to_numpy(zero_copy_only=False).astype(np.float32)
                                 for f in features]) if features else np.zeros((tbl.num_rows, 0), np.float32)
        n = block.shape[0]
        if rows_mask is not None:
            sel = rows_mask[offset:offset + n]
            yield offset, block[sel], sel
        else:
            yield offset, block, None
        offset += n
