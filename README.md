# CrossPeer on CIC-IDS2017 and CSE-CIC-IDS2018

Code for the manuscript *CrossPeer: Calibrated cross-scale peer agreement for ranking attack sources during DDoS incidents*.

CrossPeer ranks the sources that reach a service within one time slot (a *service-slot*). It forecasts the
service's normal behavior from its own history, whitens every source's residual, scores each source by
leave-one-out agreement with its peers, fuses that evidence with the source's own residual energy on a
calibrated probability scale, and keeps alerted traffic out of the history. Everything runs on the GPU with
PyTorch and falls back to the CPU.

## 0. Quick start

**Windows:** double-click `RUN_ME_windows.bat` and keep the window open.
**Linux or macOS:** `python3 setup_and_run.py`
**Claude Code:** open a terminal in this folder, start `claude`, and ask: *"Follow CLAUDE.md and run the
full study on my GPU."*

The launcher installs PyTorch with CUDA for your NVIDIA driver (about 2.5 GB), downloads the two data exports
described below if they are missing (about 4 GB for CSE-CIC-IDS2018 and 0.3 GB zipped for CIC-IDS2017), runs
the self-test, both datasets and the sensitivity sweeps, and writes the results and the filled manuscript.
Progress is in `logs/status.json` and `logs/run_*.log`. Starting it again skips everything already finished.
Python 3.10 to 3.13 is required (3.12 recommended) and about 15 GB of free disk space.

After a code change to the report or figures, double-click `REBUILD_REPORT_windows.bat` (or run
`python -m crosspeer report --results results`). It rebuilds the tables, figures and manuscript values from the
finished runs in about a minute and runs no experiment.

## 1. The data requirement that matters most

Source ranking needs **source IP, destination IP, destination port, protocol and timestamp** for every flow.

| Dataset | Usable export | Not usable |
|---|---|---|
| CIC-IDS2017 | `GeneratedLabelledFlows.zip` → `TrafficLabelling/*.csv` (8 files, 85 columns) | `MachineLearningCVE` / `MachineLearningCSV` (79 columns, no IPs, no timestamps). The Kaggle mirror `chethuhn/network-intrusion-dataset` is this version. |
| CSE-CIC-IDS2018 | `Thuesday-20-02-2018_TrafficForML_CICFlowMeter.csv` (84 columns; called `02-20-2018.csv` on some mirrors) | The other nine processed day files (80 columns, no IPs) |

Check any folder before running:

```bash
python -m crosspeer inspect --raw data/raw/CSE-CIC-IDS2018
python -m crosspeer inspect --raw data/raw/CIC-IDS2017
```

Files without identifiers are listed and skipped; the run stops with an explanation if none is usable.

### Getting the files

* **CIC-IDS2017** (identifier-bearing CSVs): official page <https://www.unb.ca/cic/datasets/ids-2017.html>
  (short registration form, then `CSVs/GeneratedLabelledFlows.zip`). Some Kaggle mirrors include the
  `TrafficLabelling` folder, for example `kaggle datasets download -d sadaqatrehman/cic-data-set`; confirm with
  `inspect` that the files have 85 columns. Put the 8 CSVs in `data/raw/CIC-IDS2017/TrafficLabelling/`.
* **CSE-CIC-IDS2018**: your Kaggle mirror can be fetched with
  `kaggle datasets download -d primus11/cic-ids-2018-dataset -p data/raw/CSE-CIC-IDS2018 --unzip`.
  If it does not contain the 20 February 2018 file with 84 columns, take it from the official AWS bucket:
  ```bash
  aws s3 cp --no-sign-request "s3://cse-cic-ids2018/Processed Traffic Data for ML Algorithms/Thuesday-20-02-2018_TrafficForML_CICFlowMeter.csv" data/raw/CSE-CIC-IDS2018/
  ```
* **Corrected releases** (optional): Engelen et al. (CIC-IDS2017) and Liu et al. (CSE-CIC-IDS2018) published
  re-extracted, relabelled flows with full identifiers at <https://intrusion-detection.distrinet-research.be/>.
  They load without changes; their 2018 release carries identifiers for every day.

## 2. Installation

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
# 1) PyTorch with CUDA, matching your driver (see https://pytorch.org/get-started/locally/), e.g.
pip install torch --index-url https://download.pytorch.org/whl/cu124
# 2) everything else
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
python -m crosspeer selftest        # unit tests + end-to-end run on schema-faithful MOCK data (about 1 minute)
```

Python 3.10 or newer. Tested with pandas 2.x and 3.x, NumPy 2.x and PyTorch 2.x.

## 3. Running the study

```bash
# one dataset, step by step
python -m crosspeer prepare -c configs/cicids2018.yaml          # CSV -> Parquet cache (once, a few minutes)
python -m crosspeer run -c configs/cicids2018.yaml --quick       # 4-hour window around the first attack, 1 seed
python -m crosspeer run -c configs/cicids2018.yaml               # full run, seeds 0-4
python -m crosspeer sensitivity -c configs/cicids2018.yaml       # one-at-a-time sweeps (light runs)
python -m crosspeer report                                       # tables, figures, manuscript values
python -m crosspeer fill-manuscript                              # writes manuscript/CrossPeer_Manuscript_Filled.docx

# or everything for both datasets (environment already set up)
python run_all.py
```

Add `--resume` to `run` or `all` to skip runs that already finished with the same settings.

Settings can be overridden on the command line, e.g. `-o slot_seconds=120 encoder.dim=32 device=cpu`.

## Results at a glance

The finished runs behind the paper are in `results/` (every `metrics.json`, the tables in `results/tables`,
the figures in `results/figures` and all tables in one file, `results/SUMMARY.md`). Per source-slot score
files are not included because of their size; `python -m crosspeer all` recreates them.

| Capture | Within-slot ranking W (slot) | AP | Note |
|---|---|---|---|
| CSE-CIC-IDS2018, CrossPeer | 0.9957 | 0.032 | recall 0.996 at 1.41% benign alert rate |
| CSE-CIC-IDS2018, k-NN distance | 1.0000 | 0.936 | strongest ranker on this capture |
| CIC-IDS2017, CrossPeer | 0.7703 | 0.030 | botnet recall 0.311 (k-NN: 0.000) |
| CIC-IDS2017, k-NN distance | 0.9151 | 0.112 | strongest ranker on this capture |

Peer agreement helps when several sources act together and carries no evidence for a solitary attacker;
a static k-nearest-neighbor score remains a strong baseline. Both exports record time on a 12-hour clock
without AM or PM markers, which `crosspeer/data_io.py` detects and corrects per file.

Approximate time on a desktop GPU: preparation 3 to 8 min per dataset, one full seed 10 to 20 min,
five seeds plus sweeps 2 to 3 h per dataset. Peak memory stays below about 12 GB of RAM for CSE-CIC-IDS2018;
lower `encoder.max_fit_flows`, `forecast.max_fit_groups` or `chunk_rows` if needed.

## 4. Protocol (fixed before testing)

* Attack intervals come from the labels (flows < 5 min apart merged, intervals with ≥ 100 flows kept).
* Benign flows before the first interval minus a 10-minute guard band are split chronologically into
  fit (70 %), validation (15 %) and calibration (15 %); the rest of the capture is the test period.
* Fit: flow transform, PCA encoder, K-means prototypes, ridge forecaster, static baselines.
  Validation: prototype count, whitening covariance, flow-count scaling.
  Calibration: tail models and thresholds (99th percentile of benign scores).
* No attack label is used before testing. Addresses and ports never enter the features.

## 5. Outputs

```
results/<dataset>/main/seed_<k>/metrics.json        every number of one run
results/<dataset>/main/seed_0/test_scores.parquet   per source-slot scores (first seed)
results/tables/*.csv|*.md                           tables used by the manuscript
results/figures/*.png|*.pdf                         figures used by the manuscript
results/manuscript_values.json                      every reported number, keyed by name
results/SUMMARY.md                                  all tables in one file
```

`fill-manuscript` can insert these values, tables and figures into a Word template with `{{TOKENS}}`; the
manuscript itself is not part of this repository, and the step is skipped when no template is present.

## 6. Methods compared

* **CrossPeer** (proposed): fused peer kernel and residual energy, alert-gated history.
* Forecast-based rules sharing CrossPeer's forecast and whitening: residual energy, service energy,
  additive fusion, signed and cosine peer agreement, peer kernel only, centered second moment, uncentered
  kernel, kernel with the focal source.
* Static detectors on the same source descriptors: Mahalanobis (Ledoit-Wolf), Isolation Forest, k-NN distance,
  source autoencoder, flow autoencoder with max pooling.
* Ablations: without gating, whitening, count scaling, size standardization, prototypes, long history,
  temporal reference, leave-one-out, centering, energy fusion.
* Group-size experiment: all rows of randomly chosen attacking hosts are removed from the test period and the
  remaining traffic is scored again (1, 2, 4, 6, 8 hosts and the full group; 5 draws each).

## 7. Layout

```
crosspeer/            package (data_io, splits, features, hierarchy, forecast, whitening, scoring, stream,
                      baselines, metrics, experiment, report, figures, fill_manuscript, mock_data, selftest)
configs/              dataset configurations
simulation/           the controlled simulation study of the peer kernel, reproducible on the CPU
tests/                pytest wrappers for the unit tests
setup_and_run.py      one-step setup (GPU PyTorch, data download) and full study, resumable
RUN_ME_windows.bat    double-click launcher for setup_and_run.py on Windows
REBUILD_REPORT_windows.bat  rebuilds tables and figures from finished runs (no experiments)
run_all.py            full pipeline for both datasets in a ready environment
CLAUDE.md             runbook for Claude Code
```

`mock_data.py` writes files with the real column layouts and formatting quirks but random values. They exist
only to test the software. Never report numbers obtained from them.

## Citation

If you use this code, please cite the accompanying article (under review):
A. Imran, CrossPeer: Calibrated cross-scale peer agreement for ranking attack sources during DDoS incidents.

## Data

CIC-IDS2017 and CSE-CIC-IDS2018 are published by the Canadian Institute for Cybersecurity and are not
redistributed here. `setup_and_run.py` downloads the two exports the study needs (see section 1).
