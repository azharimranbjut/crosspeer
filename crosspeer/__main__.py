"""Command-line interface: python -m crosspeer <command> [options]."""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

from .config import load_config, set_dotted

DEFAULT_SWEEPS = {
    "slot_seconds": [30, 60, 120, 300],
    "encoder.dim": [8, 16, 32],
    "encoder.type": ["pca", "ae"],
    "service_key": ["dst_ip_port_proto", "dst_ip"],
    "gating.max_lockout_minutes": [15, 60, 240],
    "forecast.spans": [[2, 8], [2, 8, 32], [4, 16, 64]],
}


def _cfg(args) -> dict:
    cfg = load_config(getattr(args, "config", None), getattr(args, "override", None) or [])
    if getattr(args, "raw", None):
        cfg["raw_dir"] = args.raw
    if getattr(args, "device", None):
        cfg["device"] = args.device
    if getattr(args, "resume", False):
        cfg["resume"] = True
    if getattr(args, "quick", False):
        cfg["quick"]["enabled"] = True
        cfg["seeds"] = cfg["seeds"][:1]
    return cfg


def cmd_inspect(args):
    import pandas as pd
    from .data_io import inspect_raw
    df = inspect_raw(args.raw)
    with pd.option_context("display.max_colwidth", 80, "display.width", 200):
        print(df.to_string(index=False))
    usable = int(df["usable"].sum()) if "usable" in df else 0
    print(f"\n{usable} of {len(df)} CSV files carry the identifiers CrossPeer needs.")
    if usable == 0:
        print("These files cannot support source ranking (no source IP, destination IP or timestamp). "
              "See README.md, section 'Data', for the identifier-bearing exports.")


def cmd_prepare(args):
    from .data_io import prepare
    prepare(_cfg(args), force=args.force)


def cmd_run(args):
    from .experiment import run_experiment
    cfg = _cfg(args)
    seeds = args.seeds if args.seeds else cfg["seeds"]
    cfg["seeds"] = list(seeds)
    for s in seeds:
        run_experiment(cfg, int(s), tag=args.tag, light=args.light)


def _sweep_values(cfg: dict, param: str, values):
    if param == "slot_seconds" and "2017" in cfg["dataset"]:
        values = [v for v in values if v >= 60]   # CIC-IDS2017 timestamps have minute resolution in some files
    return values


def cmd_sensitivity(args):
    from .experiment import run_experiment
    base = _cfg(args)
    sweeps = {args.param: [_parse(v) for v in args.values]} if args.param else DEFAULT_SWEEPS
    for param, values in sweeps.items():
        for v in _sweep_values(base, param, values):
            cfg = copy.deepcopy(base)
            set_dotted(cfg, param, v)
            tag = f"sens__{param}__{_tagify(v)}"
            run_experiment(cfg, int(args.seed), tag=tag, light=True)


def cmd_all(args):
    from .data_io import prepare
    from .experiment import run_experiment
    from .report import build_report
    cfg = _cfg(args)
    prepare(cfg, force=args.force)
    for s in cfg["seeds"]:
        run_experiment(cfg, int(s), tag="main")
    if not args.skip_sensitivity:
        for param, values in DEFAULT_SWEEPS.items():
            for v in _sweep_values(cfg, param, values):
                c = copy.deepcopy(cfg)
                set_dotted(c, param, v)
                run_experiment(c, int(cfg["seeds"][0]), tag=f"sens__{param}__{_tagify(v)}", light=True)
    build_report(cfg["results_dir"])


def cmd_report(args):
    from .report import build_report
    build_report(args.results)


def cmd_fill(args):
    from .fill_manuscript import fill
    fill(args.template, args.values, args.out, args.results)


def cmd_mock(args):
    from .mock_data import write_mock
    write_mock(args.out, args.kind, args.flows, args.seed)


def cmd_selftest(args):
    from .selftest import main as st_main
    sys.exit(st_main(quick=not args.full))


def _parse(v: str):
    import yaml
    return yaml.safe_load(v)


def _tagify(v) -> str:
    return str(v).replace(" ", "").replace("[", "").replace("]", "").replace(",", "-")


def _utf8_streams():
    """Windows pipes default to a legacy code page; make printing of non-ASCII text safe everywhere."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def main(argv=None):
    _utf8_streams()
    p = argparse.ArgumentParser(prog="crosspeer", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, raw=True):
        sp.add_argument("--config", "-c", help="YAML configuration file")
        sp.add_argument("--override", "-o", nargs="*", help="dotted overrides, e.g. slot_seconds=120")
        sp.add_argument("--device", help="auto | cuda | cpu | mps")
        if raw:
            sp.add_argument("--raw", help="folder with the raw CSV files (overrides raw_dir)")

    sp = sub.add_parser("inspect", help="list CSV files and whether they carry identifiers")
    sp.add_argument("--raw", required=True)
    sp.set_defaults(func=cmd_inspect)

    sp = sub.add_parser("prepare", help="convert raw CSV files to cached Parquet")
    common(sp)
    sp.add_argument("--force", action="store_true")
    sp.set_defaults(func=cmd_prepare)

    sp = sub.add_parser("run", help="run the full evaluation for one dataset")
    common(sp)
    sp.add_argument("--seeds", nargs="*", type=int)
    sp.add_argument("--tag", default="main")
    sp.add_argument("--light", action="store_true", help="CrossPeer, PeerKernel, Energy and Late only")
    sp.add_argument("--quick", action="store_true", help="short window around the first attack, one seed")
    sp.add_argument("--resume", action="store_true", help="skip runs already finished with the same settings")
    sp.set_defaults(func=cmd_run)

    sp = sub.add_parser("sensitivity", help="one-at-a-time parameter sweeps (light runs)")
    common(sp)
    sp.add_argument("--param")
    sp.add_argument("--values", nargs="*", default=[])
    sp.add_argument("--seed", default=0, type=int)
    sp.add_argument("--quick", action="store_true")
    sp.add_argument("--resume", action="store_true", help="skip runs already finished with the same settings")
    sp.set_defaults(func=cmd_sensitivity)

    sp = sub.add_parser("all", help="prepare, main runs, sensitivity sweeps and report for one dataset")
    common(sp)
    sp.add_argument("--force", action="store_true")
    sp.add_argument("--skip-sensitivity", action="store_true")
    sp.add_argument("--quick", action="store_true")
    sp.add_argument("--resume", action="store_true", help="skip runs already finished with the same settings")
    sp.set_defaults(func=cmd_all)

    sp = sub.add_parser("report", help="aggregate all runs into tables, figures and manuscript values")
    sp.add_argument("--results", default="results")
    sp.set_defaults(func=cmd_report)

    sp = sub.add_parser("fill-manuscript", help="replace {{tokens}} in the manuscript template")
    sp.add_argument("--template", default="manuscript/CrossPeer_Manuscript_Revised.docx")
    sp.add_argument("--values", default="results/manuscript_values.json")
    sp.add_argument("--results", default="results")
    sp.add_argument("--out", default="manuscript/CrossPeer_Manuscript_Filled.docx")
    sp.set_defaults(func=cmd_fill)

    sp = sub.add_parser("mock-data", help="write schema-faithful mock CSVs (software tests only)")
    sp.add_argument("--out", required=True)
    sp.add_argument("--kind", choices=["cicids2017", "cicids2018"], required=True)
    sp.add_argument("--flows", type=int, default=120000)
    sp.add_argument("--seed", type=int, default=0)
    sp.set_defaults(func=cmd_mock)

    sp = sub.add_parser("selftest", help="unit tests and an end-to-end smoke test on mock data")
    sp.add_argument("--full", action="store_true")
    sp.set_defaults(func=cmd_selftest)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
