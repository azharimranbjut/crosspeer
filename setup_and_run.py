#!/usr/bin/env python3
"""CrossPeer: one-step setup and full study on your own GPU (Windows, Linux or macOS).

    Windows : double-click RUN_ME_windows.bat
    Other   : python3 setup_and_run.py

Steps (running it again continues where the previous run stopped):
  1. creates .venv, installs PyTorch with CUDA for your NVIDIA driver and requirements.txt
  2. downloads the identifier-bearing CIC files if data/raw does not have them yet
  3. runs the self-test (unit tests and a smoke test on mock data)
  4. runs CSE-CIC-IDS2018 and CIC-IDS2017: 5 seeds, baselines, ablations, bootstrap,
     group-size experiment and sensitivity sweeps
  5. writes results/ (tables, figures, SUMMARY.md) and manuscript/CrossPeer_Manuscript_Filled.docx

Progress: logs/status.json (current step) and logs/run_<time>.log (full output).
Only the Python standard library is needed to start this script.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / "logs"
VENV = ROOT / ".venv"
TORCH_INDEX = "https://download.pytorch.org/whl/{tag}"
CUDA_TAGS = ["cu132", "cu131", "cu130", "cu129", "cu128", "cu126", "cu124", "cu121", "cu118"]
CHILD_ENV = {"PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}

DATA = {
    "cicids2018": {
        "title": "CSE-CIC-IDS2018, 20 February 2018 (the export with IP addresses)",
        "dir": ROOT / "data" / "raw" / "CSE-CIC-IDS2018",
        "min_usable": 1,
        "url": ("https://cse-cic-ids2018.s3.ca-central-1.amazonaws.com/Processed%20Traffic%20Data%20for%20ML%20"
                "Algorithms/Thuesday-20-02-2018_TrafficForML_CICFlowMeter.csv"),
        "file": "Thuesday-20-02-2018_TrafficForML_CICFlowMeter.csv",
        "extract": False,
        "source": "official CSE-CIC-IDS2018 bucket on AWS Open Data (no account needed)",
        "manual": ("Download 'Thuesday-20-02-2018_TrafficForML_CICFlowMeter.csv' (folder 'Processed Traffic Data for "
                   "ML Algorithms') from https://www.unb.ca/cic/datasets/ids-2018.html (AWS) or the Kaggle copy "
                   "'02-20-2018.csv' with 84 columns, and put it in data/raw/CSE-CIC-IDS2018/."),
    },
    "cicids2017": {
        "title": "CIC-IDS2017 GeneratedLabelledFlows (TrafficLabelling, 8 CSV files with IP addresses)",
        "dir": ROOT / "data" / "raw" / "CIC-IDS2017" / "TrafficLabelling",
        "min_usable": 8,
        "url": "https://huggingface.co/datasets/bencorn/CICIDS2017/resolve/main/csvs/GeneratedLabelledFlows.zip",
        "file": "GeneratedLabelledFlows.zip",
        "extract": True,
        "source": "Hugging Face mirror of the CIC distribution (bencorn/CICIDS2017)",
        "manual": ("Download CSVs/GeneratedLabelledFlows.zip from https://www.unb.ca/cic/datasets/ids-2017.html "
                   "(short form), put the zip in data/raw/CIC-IDS2017/ and run this script again. The "
                   "MachineLearningCVE files (79 columns, e.g. Kaggle chethuhn/network-intrusion-dataset) cannot "
                   "be used because they have no IP addresses or timestamps."),
    },
}


class StepError(RuntimeError):
    pass


# ----------------------------------------------------------------------------- logging and status
class Logger:
    def __init__(self) -> None:
        LOGS.mkdir(parents=True, exist_ok=True)
        self.path = LOGS / f"run_{dt.datetime.now():%Y%m%d_%H%M%S}.log"
        self.fh = open(self.path, "a", encoding="utf-8")
        self.status = {"started": _now(), "updated": _now(), "step": "starting", "done": [], "failed": [],
                       "warnings": [], "log": str(self.path.relative_to(ROOT)), "finished": False, "host": {}}
        self._write_status()

    def __call__(self, msg: str = "") -> None:
        self.raw(f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}\n")

    def raw(self, text: str) -> None:
        try:
            sys.stdout.write(text)
            sys.stdout.flush()
        except Exception:  # noqa: BLE001  (console closed or unencodable)
            pass
        self.fh.write(text)
        self.fh.flush()

    def step(self, name: str) -> None:
        self.status["step"] = name
        self._write_status()
        self("")
        self(f"===== {name} =====")

    def done(self, name: str) -> None:
        self.status["done"].append(name)
        self._write_status()

    def fail(self, name: str, why: str) -> None:
        self.status["failed"].append({"step": name, "reason": why})
        self._write_status()
        self(f"FAILED: {name}: {why}")

    def warn(self, msg: str) -> None:
        self.status["warnings"].append(msg)
        self._write_status()
        self(f"WARNING: {msg}")

    def set(self, **kw) -> None:
        self.status.update(kw)
        self._write_status()

    def _write_status(self) -> None:
        self.status["updated"] = _now()
        tmp = LOGS / "status.json.tmp"
        tmp.write_text(json.dumps(self.status, indent=2), encoding="utf-8")
        tmp.replace(LOGS / "status.json")


def _now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def _env() -> dict:
    env = os.environ.copy()
    env.update(CHILD_ENV)
    return env


def run_logged(cmd: list, log: Logger) -> int:
    """Run a command, streaming its output to the console and the log file."""
    cmd = [str(c) for c in cmd]
    log(f"$ {' '.join(cmd)}")
    proc = subprocess.Popen(cmd, cwd=ROOT, env=_env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace", bufsize=1)
    assert proc.stdout is not None
    for line in proc.stdout:
        log.raw(line)
    return proc.wait()


def run_console(cmd: list, log: Logger) -> int:
    """Run a command attached to the console (keeps pip's progress bars visible)."""
    cmd = [str(c) for c in cmd]
    log(f"$ {' '.join(cmd)}")
    return subprocess.call(cmd, cwd=ROOT, env=_env())


# ----------------------------------------------------------------------------- host helpers
def single_instance():
    LOGS.mkdir(parents=True, exist_ok=True)
    fh = open(LOGS / ".lock", "a+")
    try:
        if os.name == "nt":
            import msvcrt
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("Another CrossPeer run is already active in this folder. Close it first, or wait for it to finish.")
        sys.exit(3)
    return fh


def keep_awake(log: Logger) -> None:
    """Ask the OS not to sleep while this process runs (released automatically when it exits)."""
    try:
        if os.name == "nt":
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # continuous | system
            log("The PC will not go to sleep while the study runs (the screen may still turn off).")
        elif sys.platform == "darwin" and shutil.which("caffeinate"):
            subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
            log("caffeinate keeps the Mac awake while the study runs.")
    except Exception as exc:  # noqa: BLE001
        log(f"Could not keep the computer awake ({exc}); disable sleep in the power settings for long runs.")


def disable_quick_edit() -> None:
    """A click in a Windows console with QuickEdit on pauses the program until a key is pressed."""
    if os.name != "nt":
        return
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        handle = k32.GetStdHandle(-10)  # STD_INPUT_HANDLE
        mode = ctypes.c_uint32()
        if k32.GetConsoleMode(handle, ctypes.byref(mode)):
            k32.SetConsoleMode(handle, (mode.value & ~0x0040) | 0x0080)  # clear QUICK_EDIT, set EXTENDED_FLAGS
    except Exception:  # noqa: BLE001
        pass


def memory_gb() -> float | None:
    try:
        if os.name == "nt":
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
            ms = MS()
            ms.dwLength = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
            return ms.ullTotalPhys / 2**30
        if hasattr(os, "sysconf"):
            return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except Exception:  # noqa: BLE001
        pass
    return None


def free_gb(path: Path) -> float:
    path.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(path).free / 2**30


def nvidia_info() -> dict | None:
    exe = shutil.which("nvidia-smi")
    if not exe and os.name == "nt":
        for cand in (r"C:\Windows\System32\nvidia-smi.exe",
                     r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe"):
            if Path(cand).exists():
                exe = cand
                break
    if not exe:
        return None
    try:
        head = subprocess.run([exe], capture_output=True, text=True, timeout=60).stdout
        gpus = subprocess.run([exe, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=60).stdout.strip().splitlines()
    except Exception:  # noqa: BLE001
        return None
    m = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", head)
    return {"cuda": (int(m.group(1)), int(m.group(2))) if m else None, "gpus": [g.strip() for g in gpus if g.strip()]}


def tag_version(tag: str) -> tuple[int, int]:
    digits = tag[2:]
    return int(digits[:-1]), int(digits[-1])


# ----------------------------------------------------------------------------- python environment
def venv_python() -> Path:
    return VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


TORCH_PROBE = r"""
import json
try:
    import torch
    d = {"version": torch.__version__, "cuda": bool(torch.cuda.is_available()),
         "mps": bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())}
    if d["cuda"]:
        p = torch.cuda.get_device_properties(0)
        d["gpu"] = p.name
        d["gpu_mem_gb"] = round(p.total_memory / 2**30, 1)
        x = torch.randn(1024, 1024, device="cuda")
        d["cuda_ok"] = bool(torch.isfinite(x @ x).all().item())
except Exception as exc:
    d = {"error": repr(exc)}
print("TORCH_PROBE " + json.dumps(d))
"""


def probe_torch(py: Path | str) -> dict:
    try:
        out = subprocess.run([str(py), "-c", TORCH_PROBE], capture_output=True, text=True, timeout=600,
                             env=_env(), cwd=ROOT).stdout
    except Exception as exc:  # noqa: BLE001
        return {"error": repr(exc)}
    for line in out.splitlines():
        if line.startswith("TORCH_PROBE "):
            return json.loads(line[len("TORCH_PROBE "):])
    return {"error": "probe produced no output"}


def ensure_venv(args, log: Logger) -> Path:
    py = venv_python()
    if py.exists():
        log(f"Using the existing environment {VENV}")
        return py
    base = probe_torch(sys.executable)
    reuse = args.system_site_packages or bool(base.get("cuda"))
    if base.get("cuda"):
        log(f"Your base Python already has PyTorch {base['version']} with CUDA; the environment will reuse it.")
    cmd = [sys.executable, "-m", "venv", str(VENV)] + (["--system-site-packages"] if reuse else [])
    if run_logged(cmd, log) != 0 or not py.exists():
        raise StepError("Could not create the virtual environment (python -m venv). On Linux install python3-venv.")
    run_logged([py, "-m", "pip", "install", "--upgrade", "pip"], log)
    return py


def ensure_torch(py: Path, args, log: Logger) -> dict:
    st = probe_torch(py)
    if st.get("cuda") and st.get("cuda_ok", True):
        log(f"PyTorch {st['version']} with CUDA on {st.get('gpu')} ({st.get('gpu_mem_gb')} GB).")
        return st
    if st.get("mps") and sys.platform == "darwin":
        log(f"PyTorch {st['version']} with Apple MPS.")
        return st
    nv = nvidia_info()
    if nv:
        log(f"NVIDIA GPU(s): {'; '.join(nv['gpus']) or 'found'}; driver supports CUDA "
            f"{'.'.join(map(str, nv['cuda'])) if nv['cuda'] else 'unknown'}")
    if args.torch_index:
        candidates = [args.torch_index]
    elif nv and nv["cuda"]:
        candidates = [TORCH_INDEX.format(tag=t) for t in CUDA_TAGS if tag_version(t) <= nv["cuda"]]
    elif nv:
        candidates = [TORCH_INDEX.format(tag=t) for t in CUDA_TAGS]
    elif sys.platform == "darwin":
        candidates = [None]
    else:
        if "version" in st and args.allow_cpu:
            log.warn(f"No NVIDIA GPU found; continuing with PyTorch {st['version']} on the CPU (slow).")
            return st
        if not args.allow_cpu:
            raise StepError("No NVIDIA GPU was found (nvidia-smi is missing). Install or update the NVIDIA driver "
                            "from https://www.nvidia.com/Download/index.aspx, restart, and run this again. "
                            "To run on the CPU anyway (many hours), add --allow-cpu.")
        candidates = [TORCH_INDEX.format(tag="cpu")]
    if "version" in st:
        log(f"Replacing PyTorch {st['version']} (no GPU support) with a CUDA build.")
        run_console([py, "-m", "pip", "uninstall", "-y", "torch"], log)
    for url in candidates:
        log(f"Installing PyTorch from {url or 'PyPI'} (about 2.5 GB for CUDA builds) ...")
        cmd = [py, "-m", "pip", "install", "torch"] + (["--index-url", url] if url else [])
        if run_console(cmd, log) != 0:
            log("That build is not available for this Python or platform; trying the next one.")
            continue
        st = probe_torch(py)
        if st.get("cuda") or st.get("mps") or (url and url.endswith("/cpu")):
            log(f"PyTorch {st.get('version')} installed; CUDA={st.get('cuda')} GPU={st.get('gpu', '-')}")
            return st
        log(f"PyTorch installed but the GPU is not usable ({st}); trying an older CUDA build.")
        run_console([py, "-m", "pip", "uninstall", "-y", "torch"], log)
    raise StepError("Could not install a PyTorch build that uses your GPU. Update the NVIDIA driver, or install "
                    "PyTorch yourself with the command from https://pytorch.org/get-started/locally/ inside .venv "
                    "and run this again (or pass --torch-index URL). Python 3.11 or 3.12 is the safest choice.")


def ensure_packages(py: Path, log: Logger) -> None:
    if run_console([py, "-m", "pip", "install", "-r", ROOT / "requirements.txt"], log) != 0:
        raise StepError("pip could not install requirements.txt (see the messages above).")
    code = "import numpy, pandas, pyarrow, scipy, sklearn, matplotlib, yaml, docx, tabulate; print('IMPORTS_OK')"
    out = subprocess.run([str(py), "-c", code], capture_output=True, text=True, env=_env(), cwd=ROOT)
    if "IMPORTS_OK" not in out.stdout:
        raise StepError(f"Packages installed but cannot be imported:\n{out.stderr[-2000:]}")


# ----------------------------------------------------------------------------- data
def count_usable(py: Path, folder: Path) -> int:
    if not folder.exists():
        return 0
    code = ("import sys\nfrom crosspeer.data_io import inspect_raw\ndf = inspect_raw(sys.argv[1])\n"
            "print('USABLE', int(df['usable'].sum()) if 'usable' in df else 0)")
    out = subprocess.run([str(py), "-c", code, str(folder)], capture_output=True, text=True, env=_env(), cwd=ROOT)
    m = re.search(r"USABLE (\d+)", out.stdout)
    return int(m.group(1)) if m else 0


def _total_from_headers(resp, offset: int) -> int | None:
    cr = resp.headers.get("Content-Range")
    if cr and "/" in cr and cr.rsplit("/", 1)[1].strip().isdigit():
        return int(cr.rsplit("/", 1)[1])
    cl = resp.headers.get("Content-Length")
    if cl and cl.isdigit():
        return int(cl) + (offset if resp.status == 206 else 0)
    return None


def download(url: str, dest: Path, log: Logger, attempts: int = 40) -> bool:
    """HTTP(S) download with resume, retries and progress; returns False on a permanent error."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(1, attempts + 1):
        offset = part.stat().st_size if part.exists() else 0
        headers = {"User-Agent": "CrossPeer-setup/2.0"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=90) as resp:
                if offset and resp.status == 200:
                    log("The server restarted the download from the beginning.")
                    offset = 0
                total = _total_from_headers(resp, offset)
                if total and attempt == 1:
                    need = (total - offset) / 2**30 + 1.0
                    if free_gb(dest.parent) < need:
                        raise StepError(f"Not enough free disk space for {dest.name}: need about {need:.1f} GB.")
                    log(f"Downloading {dest.name}: {total / 2**30:.2f} GB from {url.split('/')[2]}")
                done, t_last, t0, got = offset, 0.0, time.time(), 0
                with open(part, "ab" if offset else "wb") as fh:
                    while True:
                        chunk = resp.read(4 * 2**20)
                        if not chunk:
                            break
                        fh.write(chunk)
                        done += len(chunk)
                        got += len(chunk)
                        now = time.time()
                        if now - t_last > 10:
                            rate = got / max(now - t0, 1e-6) / 2**20
                            if total:
                                eta = (total - done) / max(rate * 2**20, 1)
                                msg = (f"  {done / 2**30:6.2f} / {total / 2**30:.2f} GB  {rate:6.1f} MB/s  "
                                       f"about {eta / 60:5.1f} min left")
                            else:
                                msg = f"  {done / 2**30:6.2f} GB  {rate:6.1f} MB/s"
                            log(msg)
                            t_last = now
            if total and part.stat().st_size < total:
                raise ConnectionError(f"connection closed at {part.stat().st_size} of {total} bytes")
            part.replace(dest)
            log(f"Saved {dest.relative_to(ROOT)} ({dest.stat().st_size / 2**30:.2f} GB)")
            return True
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and part.exists():  # requested range beyond the end: the file is complete
                part.replace(dest)
                return True
            if exc.code in (401, 403, 404, 410, 451):
                log(f"The server refused the download ({exc.code} {exc.reason}).")
                return False
            log(f"HTTP error {exc.code}; retry {attempt}/{attempts} shortly.")
        except StepError:
            raise
        except Exception as exc:  # noqa: BLE001  (network hiccups: resume)
            log(f"Download interrupted ({exc}); resuming, attempt {attempt}/{attempts}.")
        time.sleep(min(60, 5 * attempt))
    return False


def extract_csvs(zip_path: Path, out_dir: Path, log: Logger) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    with zipfile.ZipFile(zip_path) as zf:
        for m in zf.infolist():
            name = m.filename.replace("\\", "/")
            base = name.rsplit("/", 1)[-1]
            if m.is_dir() or not base.lower().endswith(".csv") or "__MACOSX" in name or base.startswith("._"):
                continue
            target = out_dir / base  # flattened: no path from the archive is used
            if target.exists() and target.stat().st_size == m.file_size:
                n += 1
                continue
            tmp = out_dir / (base + ".part")
            with zf.open(m) as src, open(tmp, "wb") as dst:
                shutil.copyfileobj(src, dst, 16 * 2**20)
            tmp.replace(target)
            n += 1
            log(f"  extracted {base} ({m.file_size / 2**20:.0f} MB)")
    return n


def ensure_data(name: str, py: Path, args, log: Logger) -> int:
    spec = DATA[name]
    folder: Path = spec["dir"]
    folder.mkdir(parents=True, exist_ok=True)
    n = count_usable(py, folder)
    if n >= spec["min_usable"]:
        log(f"{spec['title']}: {n} usable file(s) in {folder.relative_to(ROOT)}")
        return n
    if spec["extract"]:
        for z in sorted(folder.parent.glob("*.zip")) + sorted(folder.glob("*.zip")):
            log(f"Extracting CSV files from {z.name} ...")
            try:
                extract_csvs(z, folder, log)
            except zipfile.BadZipFile:
                log(f"{z.name} is not a complete zip file; it will be downloaded again.")
                z.unlink()
        n = count_usable(py, folder)
        if n >= spec["min_usable"]:
            return n
    if args.no_download:
        log.warn(f"{spec['title']}: {n} usable file(s); downloading was switched off. {spec['manual']}")
        return n
    url = os.environ.get(f"CROSSPEER_URL_{name.upper()}", spec["url"])
    target = (folder.parent if spec["extract"] else folder) / spec["file"]
    log(f"{spec['title']} is missing; downloading from the {spec['source']}.")
    if not download(url, target, log):
        log.warn(f"Automatic download of {spec['file']} failed. {spec['manual']}")
        return count_usable(py, folder)
    if spec["extract"]:
        log(f"Extracting CSV files from {target.name} ...")
        extract_csvs(target, folder, log)
    n = count_usable(py, folder)
    log(f"{spec['title']}: {n} usable file(s) after download.")
    if n < spec["min_usable"]:
        log.warn(f"{spec['title']}: only {n} of {spec['min_usable']} expected file(s) are usable. {spec['manual']}")
    return n


# ----------------------------------------------------------------------------- main
def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", default="cicids2018,cicids2017", help="comma-separated, in run order")
    ap.add_argument("--quick", action="store_true", help="smoke run: 4-hour window around the first attack, 1 seed")
    ap.add_argument("--skip-sensitivity", action="store_true", help="skip the one-at-a-time parameter sweeps")
    ap.add_argument("--skip-selftest", action="store_true")
    ap.add_argument("--no-download", action="store_true", help="never download data")
    ap.add_argument("--setup-only", action="store_true", help="prepare environment and data, then stop")
    ap.add_argument("--device", help="cuda | cpu | mps (default: automatic)")
    ap.add_argument("--allow-cpu", action="store_true", help="run on the CPU when no GPU is available (slow)")
    ap.add_argument("--torch-index", help="PyTorch wheel index URL to use instead of automatic selection")
    ap.add_argument("--system-site-packages", action="store_true", help="let .venv see the base Python packages")
    args = ap.parse_args()

    lock = single_instance()  # noqa: F841  (held until exit)
    disable_quick_edit()
    log = Logger()
    t_start = time.time()
    log(f"CrossPeer setup and run in {ROOT}")
    log(f"Python {platform.python_version()} on {platform.platform()}")
    if sys.version_info < (3, 10):
        log("Python 3.10 or newer is required (3.11 or 3.12 recommended): https://www.python.org/downloads/")
        return 2
    ram = memory_gb()
    nv = nvidia_info()
    log.set(host={"platform": platform.platform(), "python": platform.python_version(),
                  "ram_gb": round(ram, 1) if ram else None, "nvidia": nv,
                  "free_disk_gb": round(free_gb(ROOT), 1)})
    if ram and ram < 15:
        log.warn(f"The PC has {ram:.0f} GB of RAM; CSE-CIC-IDS2018 may need about 12 GB. If memory runs out, "
                 "close other programs or pass smaller encoder.max_fit_flows / forecast.max_fit_groups.")
    if free_gb(ROOT) < 15:
        log.warn(f"Only {free_gb(ROOT):.0f} GB free on this drive; data, caches and results need about 15 GB.")
    keep_awake(log)

    try:
        log.step("1/5 Python environment and GPU")
        py = ensure_venv(args, log)
        st = ensure_torch(py, args, log)
        ensure_packages(py, log)
        log.set(torch=st)
        log.done("environment")

        log.step("2/5 Data")
        usable = {}
        for name in [d.strip() for d in args.datasets.split(",") if d.strip()]:
            if name not in DATA:
                raise StepError(f"Unknown dataset {name}; choose from {', '.join(DATA)}")
            usable[name] = ensure_data(name, py, args, log)
        log.set(usable_files=usable)
        log.done("data")
        if args.setup_only:
            log("Setup finished (--setup-only).")
            log.set(finished=True, step="setup finished")
            return 0

        if not args.skip_selftest:
            log.step("3/5 Self-test (mock data, about 1-2 minutes)")
            if run_logged([py, "-m", "crosspeer", "selftest"], log) != 0:
                raise StepError("The self-test failed; see the log above. Nothing was run on the real data.")
            log.done("selftest")

        results = "results_quick" if args.quick else "results"
        if args.quick:
            log("Quick check: one seed in a 4-hour window around the first attack of each capture. Results go to "
                "results_quick/ and are never used for the manuscript.")
        log.step("4/5 Experiments")
        for name, n in usable.items():
            if n == 0:
                log.fail(name, "no usable data files")
                continue
            log.set(step=f"4/5 Experiments: {name}")
            cmd = [py, "-m", "crosspeer", "all", "-c", f"configs/{name}.yaml", "--resume"]
            cmd += ["--quick", "-o", f"results_dir={results}"] if args.quick else []
            cmd += ["--skip-sensitivity"] if args.skip_sensitivity else []
            cmd += ["--device", args.device] if args.device else []
            t0 = time.time()
            rc = run_logged(cmd, log)
            if rc != 0:
                log.fail(name, f"exit code {rc} (see the log)")
            else:
                log.done(f"experiments:{name}")
                log(f"{name} finished in {(time.time() - t0) / 3600:.2f} h")

        log.step("5/5 Report and manuscript")
        if any(Path(ROOT / results).glob("*/main/seed_*/metrics.json")):
            if run_logged([py, "-m", "crosspeer", "report", "--results", results], log) == 0:
                log.done("report")
                if args.quick:
                    log("Quick check finished: see results_quick/SUMMARY.md. The manuscript is filled only by the "
                        "full run (RUN_ME_windows.bat or setup_and_run.py without --quick).")
                elif not (ROOT / "manuscript" / "CrossPeer_Manuscript_Revised.docx").exists():
                    log("No manuscript template in manuscript/, so the fill step is skipped. "
                        "Tables and figures are in results/.")
                elif run_logged([py, "-m", "crosspeer", "fill-manuscript"], log) == 0:
                    log.done("manuscript")
            else:
                log.fail("report", "see the log")
        else:
            log.fail("report", "no finished runs")
    except StepError as exc:
        log.fail(log.status.get("step", "setup"), str(exc))
        log.set(finished=True)
        return 1
    except KeyboardInterrupt:
        log.fail(log.status.get("step", "run"), "interrupted; run again to continue")
        return 130

    hours = (time.time() - t_start) / 3600
    log("")
    log(f"All steps finished in {hours:.2f} h.")
    if log.status["failed"]:
        log("Some steps failed: " + "; ".join(f"{f['step']}: {f['reason']}" for f in log.status["failed"]))
    if args.quick:
        log("Quick-check results: results_quick/SUMMARY.md (for checking only). Next: the full run.")
    else:
        log("Results: results/SUMMARY.md, results/tables, results/figures")
        if (ROOT / "manuscript" / "CrossPeer_Manuscript_Filled.docx").exists():
            log("Manuscript: manuscript/CrossPeer_Manuscript_Filled.docx")
    log.set(finished=True, step="finished", hours=round(hours, 2), mode="quick" if args.quick else "full")
    return 0 if not log.status["failed"] else 1


if __name__ == "__main__":
    sys.exit(main())
