# CLAUDE.md — runbook for this repository

This repository evaluates **CrossPeer** (source ranking during DDoS incidents) on CIC-IDS2017 and
CSE-CIC-IDS2018. `results/` holds the finished runs reported in the paper. When a Word template is present at
`manuscript/CrossPeer_Manuscript_Revised.docx` (not part of the public repository), the pipeline also fills it
with the measured results. Read README.md for background. Report progress to the user briefly.

## Fastest path (do this unless the user asks otherwise)

```bash
python setup_and_run.py        # Windows without python on PATH: py -3.12 setup_and_run.py
```

It creates `.venv`, installs PyTorch with CUDA for the installed NVIDIA driver, downloads the two
identifier-bearing data exports if `data/raw` lacks them, runs the self-test, runs both datasets (5 seeds,
baselines, ablations, bootstrap, group-size experiment, sensitivity sweeps), builds `results/` and writes
`manuscript/CrossPeer_Manuscript_Filled.docx`. A second start skips finished parts.

The full run takes hours. Start it as a **background** command (your shell tool times out on long commands),
then check `logs/status.json` and the end of the newest `logs/run_*.log` every few minutes. Useful options:
`--quick` (4-hour window, 1 seed, as a smoke run), `--setup-only`, `--skip-sensitivity`, `--datasets cicids2018`,
`--no-download`, `--torch-index URL`.

If a step fails: read the log, find the cause, fix it (code, data or environment), and start the script again.
Tell the user what failed and what you changed.

## Non-negotiable rules

1. **Never invent, estimate or round up a result.** Every number in the manuscript must come from files in
   `results/` produced by this code on the real datasets. If something did not run, leave the placeholder and
   say so.
2. **Mock data is for software tests only.** `python -m crosspeer selftest` and `mock-data` use random values.
   Never copy their numbers anywhere.
3. **Report what the data show.** If CrossPeer does not compare favorably with a baseline on a metric or a
   dataset, state it plainly in the text and adjust the claims (abstract, highlights, conclusion). A manuscript
   that still contains placeholders or unverified values must never be submitted.
4. **Do not tune on the test period.** Hyperparameters in `crosspeer/config.py` and `configs/*.yaml` were fixed
   before testing. If you change any of them after seeing test results, rerun everything and disclose the change
   in the manuscript. Bug fixes that change results also require a full rerun (delete the affected
   `results/<dataset>` folder first or the resume logic may keep old runs with identical settings).
5. Do not delete `results/` of earlier runs without asking the user.

## Windows notes

* In Git Bash (Claude Code's shell on Windows) the environment's interpreter is `.venv/Scripts/python.exe`;
  in PowerShell or cmd it is `.venv\Scripts\python.exe`.
* `RUN_ME_windows.bat` is the double-click version of `setup_and_run.py` for the user.
* If PyTorch reports no CUDA, run `nvidia-smi`; update the NVIDIA driver or pass a matching
  `--torch-index https://download.pytorch.org/whl/cuXXX`.

## Manual steps (what setup_and_run.py does)

```bash
python -m venv .venv && .venv/Scripts/python.exe -m pip install --upgrade pip    # Linux/macOS: .venv/bin/python
.venv/Scripts/python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu126   # match the driver
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m crosspeer selftest
.venv/Scripts/python.exe -m crosspeer inspect --raw data/raw/CSE-CIC-IDS2018
.venv/Scripts/python.exe -m crosspeer inspect --raw data/raw/CIC-IDS2017/TrafficLabelling
.venv/Scripts/python.exe -m crosspeer all -c configs/cicids2018.yaml --resume
.venv/Scripts/python.exe -m crosspeer all -c configs/cicids2017.yaml --resume
.venv/Scripts/python.exe -m crosspeer report
.venv/Scripts/python.exe -m crosspeer fill-manuscript
```

Data (if the automatic download fails):
* CSE-CIC-IDS2018: `Thuesday-20-02-2018_TrafficForML_CICFlowMeter.csv` (84 columns) in
  `data/raw/CSE-CIC-IDS2018/`. Official copy: AWS bucket `cse-cic-ids2018`, folder
  `Processed Traffic Data for ML Algorithms` (`aws s3 cp --no-sign-request ...`). The other nine day files
  have no IP addresses and are skipped.
* CIC-IDS2017: the 8 CSV files of `GeneratedLabelledFlows.zip` (TrafficLabelling, 85 columns) in
  `data/raw/CIC-IDS2017/TrafficLabelling/`. The MachineLearningCVE files (79 columns, e.g. Kaggle
  chethuhn/network-intrusion-dataset) have no IP addresses or timestamps and cannot be used.

Check the log after the first seed of each dataset: split times, number of test mixed service-slots, number of
attack sources in the test period (CSE-CIC-IDS2018 should show several; CIC-IDS2017 typically one per service
because of address translation), finite thresholds and metrics, and the number of flows removed as clock errors.
`data/processed/<dataset>/manifest.json` lists skipped files, time formats and label counts.

If memory runs out, lower `encoder.max_fit_flows`, `forecast.max_fit_groups` or `chunk_rows` with
`-o key=value`, rerun, and mention the setting in the paper.

## Sanity checks before writing anything

* `Service` must have W (service) = 0.5 exactly on both datasets (Proposition 1).
* `Energy [ungated]` and `Late [ungated]` must have identical W (service) values (Proposition 1).
* `calibration_alert_rate` in metrics.json should be close to 0.01 for every method.
* `stats.test_mixed_service_slots`: if it is small (below about 30) for a dataset, W (service) rests on few
  service-slots; say so and lean on W (slot) and AP for that dataset. Do not switch the main configuration
  (for example to `service_key=dst_ip`) after seeing results; that setting is already reported as a
  sensitivity analysis.

## Fill the manuscript

This section applies only when `manuscript/` holds the Word template; the public repository does not include it.

`python -m crosspeer fill-manuscript --out manuscript/CrossPeer_Manuscript_Filled.docx` lists any placeholder
without a value (left red) and every `[[AUTHOR: ...]]` note. Write each note from `results/SUMMARY.md`,
`results/tables/*.csv` and the figures, then delete the note marker and remove the yellow highlight. Also update
the highlights and the cover letter if they quote numbers.

### Writing conventions for this manuscript

* US English. No em dashes or en dashes in prose (use commas, colons, parentheses or "to").
* Short, natural sentences in a measured academic tone.
* Hedged comparisons ("compares favorably with", "was higher than"), never "outperforms" or "state of the art"
  unless every relevant comparison supports it; always give the numbers and intervals.
* No internal section cross-references such as "in Section 5"; references to tables, figures and equations
  are fine.
* Frame limitations as directions for future work. No rebuttal-style or meta commentary in the body text.
* No italic mini-headings inside paragraphs.
* When a confidence interval of a difference includes zero, describe the difference as not distinguishable
  at this sample size.

## Useful facts

* Entry point: `python -m crosspeer --help`. Configuration defaults: `crosspeer/config.py`.
* Main metrics: W (service) = within service-slot ranking probability; W (slot) = within network-wide slot;
  R-Prec; AP; AUROC; precision, recall, F1 and FPR at the calibrated threshold.
* Token names: `{{C18.CP.W}}` = CSE-CIC-IDS2018, CrossPeer, W. Method codes are in `crosspeer/report.py`
  (`SHORT`). `{{C18.d.EN.W}}` = CrossPeer minus residual energy, paired bootstrap.
* The controlled simulation is reproduced by `simulation/experiment.py`; its numbers are in the paper and were
  verified against `simulation/results/summary.csv`.
