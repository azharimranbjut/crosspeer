"""Schema-faithful mock CSV files for software testing ONLY.

The files reproduce the column layouts and formatting quirks of the
CIC-IDS2017 TrafficLabelling export and the CSE-CIC-IDS2018 20-02-2018
export, but every value is random. They exist so that the pipeline can be
tested end to end without the real data. Numbers obtained on these files mean
nothing and must never be reported.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

H17 = (" Source IP, Source Port, Destination IP, Destination Port, Protocol, Timestamp, Flow Duration,"
       " Total Fwd Packets, Total Backward Packets,Total Length of Fwd Packets, Total Length of Bwd Packets,"
       " Fwd Packet Length Max, Fwd Packet Length Min, Fwd Packet Length Mean, Fwd Packet Length Std,"
       "Bwd Packet Length Max, Bwd Packet Length Min, Bwd Packet Length Mean, Bwd Packet Length Std,"
       "Flow Bytes/s, Flow Packets/s, Flow IAT Mean, Flow IAT Std, Flow IAT Max, Flow IAT Min,Fwd IAT Total,"
       " Fwd IAT Mean, Fwd IAT Std, Fwd IAT Max, Fwd IAT Min,Bwd IAT Total, Bwd IAT Mean, Bwd IAT Std,"
       " Bwd IAT Max, Bwd IAT Min,Fwd PSH Flags, Bwd PSH Flags, Fwd URG Flags, Bwd URG Flags, Fwd Header Length,"
       " Bwd Header Length,Fwd Packets/s, Bwd Packets/s, Min Packet Length, Max Packet Length, Packet Length Mean,"
       " Packet Length Std, Packet Length Variance,FIN Flag Count, SYN Flag Count, RST Flag Count, PSH Flag Count,"
       " ACK Flag Count, URG Flag Count, CWE Flag Count, ECE Flag Count, Down/Up Ratio, Average Packet Size,"
       " Avg Fwd Segment Size, Avg Bwd Segment Size, Fwd Header Length,Fwd Avg Bytes/Bulk, Fwd Avg Packets/Bulk,"
       " Fwd Avg Bulk Rate, Bwd Avg Bytes/Bulk, Bwd Avg Packets/Bulk,Bwd Avg Bulk Rate,Subflow Fwd Packets,"
       " Subflow Fwd Bytes, Subflow Bwd Packets, Subflow Bwd Bytes,Init_Win_bytes_forward, Init_Win_bytes_backward,"
       " act_data_pkt_fwd, min_seg_size_forward,Active Mean, Active Std, Active Max, Active Min,Idle Mean,"
       " Idle Std, Idle Max, Idle Min, Label")
H18 = ("Src IP,Src Port,Dst IP,Dst Port,Protocol,Timestamp,Flow Duration,Tot Fwd Pkts,Tot Bwd Pkts,TotLen Fwd Pkts,"
       "TotLen Bwd Pkts,Fwd Pkt Len Max,Fwd Pkt Len Min,Fwd Pkt Len Mean,Fwd Pkt Len Std,Bwd Pkt Len Max,"
       "Bwd Pkt Len Min,Bwd Pkt Len Mean,Bwd Pkt Len Std,Flow Byts/s,Flow Pkts/s,Flow IAT Mean,Flow IAT Std,"
       "Flow IAT Max,Flow IAT Min,Fwd IAT Tot,Fwd IAT Mean,Fwd IAT Std,Fwd IAT Max,Fwd IAT Min,Bwd IAT Tot,"
       "Bwd IAT Mean,Bwd IAT Std,Bwd IAT Max,Bwd IAT Min,Fwd PSH Flags,Bwd PSH Flags,Fwd URG Flags,Bwd URG Flags,"
       "Fwd Header Len,Bwd Header Len,Fwd Pkts/s,Bwd Pkts/s,Pkt Len Min,Pkt Len Max,Pkt Len Mean,Pkt Len Std,"
       "Pkt Len Var,FIN Flag Cnt,SYN Flag Cnt,RST Flag Cnt,PSH Flag Cnt,ACK Flag Cnt,URG Flag Cnt,CWE Flag Count,"
       "ECE Flag Cnt,Down/Up Ratio,Pkt Size Avg,Fwd Seg Size Avg,Bwd Seg Size Avg,Fwd Byts/b Avg,Fwd Pkts/b Avg,"
       "Fwd Blk Rate Avg,Bwd Byts/b Avg,Bwd Pkts/b Avg,Bwd Blk Rate Avg,Subflow Fwd Pkts,Subflow Fwd Byts,"
       "Subflow Bwd Pkts,Subflow Bwd Byts,Init Fwd Win Byts,Init Bwd Win Byts,Fwd Act Data Pkts,Fwd Seg Size Min,"
       "Active Mean,Active Std,Active Max,Active Min,Idle Mean,Idle Std,Idle Max,Idle Min,Label")


def _features(n_feat: int, latent: np.ndarray, rng, zero_cols: list[int]) -> np.ndarray:
    W = rng.normal(0, 0.6, size=(latent.shape[1], n_feat))
    vals = np.exp(np.clip(latent @ W + rng.normal(0, 0.25, size=(latent.shape[0], n_feat)), -8, 14))
    vals[:, zero_cols] = 0.0
    return vals


def _traffic(n_flows: int, t_start: float, t_end: float, attack: dict | None, rng, clients, services, victim):
    """Benign client-service traffic plus an optional coordinated flood toward ``victim``."""
    ts = np.sort(rng.uniform(t_start, t_end, n_flows))
    svc_idx = rng.integers(0, len(services), n_flows)
    victim_share = rng.random(n_flows) < 0.12
    svc_idx[victim_share] = services.index(victim)
    cli = rng.integers(0, len(clients), n_flows)
    phase = 2 * np.pi * (ts - t_start) / 7200.0
    svc_prof = rng.normal(0, 1, size=(len(services), 6))
    cli_prof = rng.normal(0, 0.3, size=(len(clients), 6))
    latent = svc_prof[svc_idx] + cli_prof[cli] + 0.3 * np.sin(phase)[:, None] + rng.normal(0, 0.5, (n_flows, 6))
    src = np.array(clients, dtype=object)[cli]
    dst = np.array([services[i][0] for i in svc_idx], dtype=object)
    dport = np.array([services[i][1] for i in svc_idx])
    proto = np.array([services[i][2] for i in svc_idx])
    label = np.array(["BENIGN"] * n_flows, dtype=object)
    if attack:
        a0, a1, srcs, lab, n_att = attack["t0"], attack["t1"], attack["sources"], attack["label"], attack["flows"]
        ta = np.sort(rng.uniform(a0, a1, n_att))
        la = np.tile(np.array([2.5, -1.5, 1.0, -2.0, 0.5, 1.5]), (n_att, 1)) + rng.normal(0, 0.35, (n_att, 6))
        ts = np.r_[ts, ta]
        latent = np.r_[latent, la]
        src = np.r_[src, np.array(srcs, dtype=object)[rng.integers(0, len(srcs), n_att)]]
        dst = np.r_[dst, np.array([victim[0]] * n_att, dtype=object)]
        dport = np.r_[dport, np.full(n_att, victim[1])]
        proto = np.r_[proto, np.full(n_att, victim[2])]
        label = np.r_[label, np.array([lab] * n_att, dtype=object)]
        order = np.argsort(ts, kind="mergesort")
        ts, latent, src, dst, dport, proto, label = (v[order] for v in (ts, latent, src, dst, dport, proto, label))
    sport = rng.integers(1024, 65535, ts.size)
    return ts, latent, src, sport, dst, dport, proto, label


def _write(path: Path, header: str, ids: dict, feats: np.ndarray, flow_id: bool, encoding: str = "utf-8",
           extra_rows: list[str] | None = None, insert_header_at: int | None = None):
    names = [h for h in header.split(",")]
    feat_names = names[6:-1]
    df = pd.DataFrame(feats, columns=[f"f{i}" for i in range(len(feat_names))])
    for c in df.columns[:6]:
        df[c] = df[c].round(0)
    df.iloc[::997, 13] = np.inf               # "Infinity" values as in Flow Bytes/s
    df.iloc[::1499, 13] = np.nan
    lines = []
    head = ("Flow ID," if flow_id else "") + header
    lines.append(head)
    fmt_feats = df.to_numpy()
    for i in range(len(df)):
        vals = []
        for v in fmt_feats[i]:
            if np.isnan(v):
                vals.append("NaN")
            elif np.isinf(v):
                vals.append("Infinity")
            else:
                vals.append(f"{v:.6g}")
        idv = [ids["src"][i], str(ids["sport"][i]), ids["dst"][i], str(ids["dport"][i]), str(ids["proto"][i]),
               ids["ts"][i]]
        fid = f"{ids['dst'][i]}-{ids['src'][i]}-{ids['dport'][i]}-{ids['sport'][i]}-{ids['proto'][i]}"
        row = ([fid] if flow_id else []) + idv + vals + [ids["label"][i]]
        lines.append(",".join(row))
        if insert_header_at is not None and i == insert_header_at:
            lines.append(head)
    for r in extra_rows or []:
        lines.append(r)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding=encoding, newline="\n", errors="replace") as fh:
        fh.write("\n".join(lines) + "\n")


def write_mock(out: str | Path, kind: str, flows: int = 120000, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    out = Path(out)
    clients = [f"192.168.10.{i}" for i in range(3, 60)] if kind == "cicids2017" else \
        [f"172.31.{64 + i // 200}.{i % 200 + 5}" for i in range(80)]
    services = [(f"10.0.0.{i}", p, 6) for i, p in zip(range(1, 13), [80, 443] * 6)] + \
               [("192.168.10.3", 53, 17), ("8.8.8.8", 53, 17), ("10.0.1.9", 445, 6)]
    victim = ("192.168.10.50", 80, 6) if kind == "cicids2017" else ("172.31.69.25", 80, 6)
    services.append(victim)
    n_feat = len(H17.split(",")) - 7 if kind == "cicids2017" else len(H18.split(",")) - 7
    zero_cols = [35, 36, 37, 60, 61, 62] if n_feat > 62 else []
    if kind == "cicids2017":
        day1 = pd.Timestamp("2017-07-03 08:55:00").value / 1e9
        ts, lat, src, sport, dst, dport, proto, lab = _traffic(flows // 2, day1, day1 + 4 * 3600, None, rng, clients,
                                                               services, victim)
        ids = dict(src=src, sport=sport, dst=dst, dport=dport, proto=proto, label=lab,
                   ts=[pd.Timestamp(t, unit="s").strftime("%d/%m/%Y %H:%M:%S") for t in ts])
        _write(out / "TrafficLabelling" / "Monday-WorkingHours.pcap_ISCX.csv", H17, ids,
               _features(n_feat, lat, rng, zero_cols), flow_id=True)
        day5 = pd.Timestamp("2017-07-07 13:00:00").value / 1e9
        att = dict(t0=day5 + 7200, t1=day5 + 7200 + 1200, sources=["172.16.0.1"], label="DDoS", flows=flows // 8)
        ts, lat, src, sport, dst, dport, proto, lab = _traffic(flows // 2, day5, day5 + 3.5 * 3600, att, rng, clients,
                                                               services, victim)
        # 12-hour clock without AM/PM and minute resolution, as in the CIC-IDS2017 afternoon files
        ids = dict(src=src, sport=sport, dst=dst, dport=dport, proto=proto, label=lab,
                   ts=[f"{pd.Timestamp(t, unit='s').day}/{pd.Timestamp(t, unit='s').month}/2017 "
                       f"{(pd.Timestamp(t, unit='s').hour - 1) % 12 + 1}:{pd.Timestamp(t, unit='s').minute:02d}"
                       for t in ts])
        _write(out / "TrafficLabelling" / "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv", H17, ids,
               _features(n_feat, lat, rng, zero_cols), flow_id=True,
               extra_rows=["," * 84] * 50)
        # a Windows-1252 web-attack label and an ML-only copy without identifiers
        small = 3000
        day4 = pd.Timestamp("2017-07-06 09:20:00").value / 1e9
        att = dict(t0=day4 + 600, t1=day4 + 1500, sources=["172.16.0.1"], label="Web Attack \u2013 Brute Force",
                   flows=400)
        ts, lat, src, sport, dst, dport, proto, lab = _traffic(small, day4, day4 + 3600, att, rng, clients,
                                                               services, victim)
        ids = dict(src=src, sport=sport, dst=dst, dport=dport, proto=proto, label=lab,
                   ts=[f"{pd.Timestamp(t, unit='s').day}/7/2017 {pd.Timestamp(t, unit='s').hour}:"
                       f"{pd.Timestamp(t, unit='s').minute:02d}" for t in ts])
        _write(out / "TrafficLabelling" / "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv", H17, ids,
               _features(n_feat, lat, rng, zero_cols), flow_id=True, encoding="cp1252")
        ml = pd.DataFrame(_features(n_feat, lat[:500], rng, zero_cols)[:, :10], columns=[f" F{i}" for i in range(10)])
        ml.insert(0, " Destination Port", 80)
        ml[" Label"] = "BENIGN"
        (out / "MachineLearningCVE").mkdir(parents=True, exist_ok=True)
        ml.to_csv(out / "MachineLearningCVE" / "Monday-WorkingHours.pcap_ISCX.csv", index=False)
    else:
        day = pd.Timestamp("2018-02-20 08:00:00").value / 1e9
        attackers = ["18.218.115.60", "18.219.9.1", "18.219.32.43", "18.218.55.126", "52.14.136.135",
                     "18.219.5.43", "18.216.200.189", "18.218.229.235", "18.218.11.51", "18.216.24.42"]
        att = dict(t0=day + 2 * 3600 + 720, t1=day + 3 * 3600 + 1020, sources=attackers,
                   label="DDoS attacks-LOIC-HTTP", flows=flows // 5)
        ts, lat, src, sport, dst, dport, proto, lab = _traffic(flows, day, day + 10 * 3600, att, rng, clients,
                                                               services, victim)
        # the 20 February 2018 export also uses a 12-hour clock without AM/PM (afternoon hours read 01-07)
        ids = dict(src=src, sport=sport, dst=dst, dport=dport, proto=proto, label=lab,
                   ts=[pd.Timestamp(t, unit="s").strftime("%d/%m/%Y %I:%M:%S") for t in ts])
        _write(out / "Thuesday-20-02-2018_TrafficForML_CICFlowMeter.csv", H18, ids,
               _features(n_feat, lat, rng, zero_cols), flow_id=True, insert_header_at=len(ts) // 2)
        no_id = pd.DataFrame(_features(n_feat, lat[:400], rng, zero_cols)[:, :8], columns=[f"F{i}" for i in range(8)])
        no_id.insert(0, "Timestamp", "14/02/2018 08:31:01")
        no_id.insert(0, "Protocol", 6)
        no_id.insert(0, "Dst Port", 80)
        no_id["Label"] = "Benign"
        no_id.to_csv(out / "Wednesday-14-02-2018_TrafficForML_CICFlowMeter.csv", index=False)
    return out
