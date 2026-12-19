# CrossPeer

Supplement for “Cross-Scale Peer Agreement for Source Ranking in DDoS Detection” by Azhar Imran, AI Applications Chair, University of Nizwa, Oman.

This archive studies synthetic vectors only. It contains no network traffic, records from CIC datasets, or reproduction of FTG-Net-E or CrossAD. The scripts operate on local numerical arrays. They cannot infer intent or identify a real attack. The accompanying manuscript describes the use of OpenAI ChatGPT and Codex in study design, implementation, analysis, figures and drafting.

## Verify the results

The tested environment used CPython 3.12.16 on Linux. Start in the extracted folder. An isolated Python environment is recommended. The software install needs a package source. The analysis itself works offline.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python verify.py
python verify.py --rerun
python figures.py
```

On Windows use the environment's Scripts directory for activation. The short verification checks the algebra, permutation invariance, singleton handling, historical mask, matched observations, reported totals, selection results and selected metrics. The full check launches a new experiment in a temporary folder and compares all three numerical output files at relative and absolute tolerances of 1e-9. Hardware, linear algebra libraries and clustering ties may change some last digits. The figures script writes PNG and vector PDF versions to figures. For a separate full run use `python experiment.py --out new_run`. The default output path of experiment.py is results. A shorter diagnostic run, such as `python experiment.py --repeats 2 --out smoke_test`, is not the paper evaluation.

## What is included

- experiment.py generates, fits, calibrates and scores the 40 fresh evaluation replications. Its SHA-256 appears in SHA256SUMS.txt.
- results/runs.csv has a row per replication, condition and scoring rule. There are 19 rules in the aligned case and nine in each other condition. The rows are paired across methods.
- results/summary.csv gives means, sample standard deviations, 95% percentile intervals and paired CrossPeer minus comparator differences. For error rates negative differences favor CrossPeer. Intervals use entire replications, 10,000 draws and seed 3107.
- results/validation.csv records validation losses for each prototype count and linear comparator in each run. Columns mse_8, mse_32 and mse_64 refer to candidate sizes. K is the selected size and MSE is the selected loss.
- results/versions.json records the numerical environment. requirements.txt also pins plotting and thread-control dependencies.
- figures.py regenerates Figure 1 from a programmatic diagram, Figure 2 from the first 48 post-history slots of trajectory 0 in run 0, and Figure 3 from the locked summary statistics.
- verify.py checks output consistency and supports a complete rerun.
- development/signed and development/polynomial preserve the two exploratory series. These earlier scripts have their own results folders, versions and naming conventions. Do not pool them with the evaluation. The signed pilot's Peer is the signed score. In the polynomial pilot CrossPeer labels the uncentered prototype and Centered2 is the candidate subsequently retained. Only the root results directory supplies the reported evaluation.

## Design

For evaluation replication r in 0 through 39, base seed b = 102031 + 10r. Seeds b, b+1, b+2 and b+3 generate fitting, selection, calibration and test trajectories. K-means and Isolation Forest use b+4. The heavy-tail multiplier uses b+8. Pilot bases were 62031 and 82031. Each test condition uses the same test seed within a run. Conditions are dependent and must not be counted as independent replications. No state crosses trajectory boundaries. K-means uses five starts and ridge regression uses a penalty of 1 with an unpenalized intercept.

To recreate the raw numerical arrays, import generate from experiment and call generate(102034, 12, 'aligned') for evaluation run 0. The returned arrays are the source features, positive labels, focal group mask, episode position and independent group mask. The first 32 slots initialize history. The fixed unit is one source at one service in one slot. No slot duration in wall time is assumed.

## Conditions

- aligned uses eight sources with the same vector of length 3.5. A matched independent event is also present in every block.
- opposed uses opposite signs on the same axis for two groups of four.
- sparse reduces the focal group to two and leaves the independent group at eight.
- weak uses focal length 1.75 with unchanged independent changes.
- drift increases the background angular frequency after slot 64.
- tails applies a separate unit-covariance Student t disturbance with five degrees of freedom to each source and slot.
- independent replaces every coordinated group with independent displacements, all labeled benign.
- common relabels the exact aligned features as benign. The number of alerts must be identical to the aligned case.

## Variables

W is the mean within-slot tie-adjusted pairwise ranking probability. AP is average precision over all evaluated source-slots in one run. W0 to W3 and R0 to R3 are position-specific ranking and recall. fpr is the fraction of all negatives that receive alerts. decoy_rate restricts the denominator to the independently shifted comparison group. focal_rate is the alert rate among the designated focal sources even when those labels are benign. The count columns include alerts and observed positive labels. Empty cells in all-negative conditions represent metrics or class counts the script does not compute there. All decisions in those conditions are negative in ground truth, so false positives equal alerts. Thresholds are the higher empirical 99th percentile on the calibration trajectories, with strict exceedance. Tables 3 and 5 express FPR as a percentage.

## Scoring-rule key

| Key | Computation |
| --- | --- |
| Raw | Squared source norm before forecasting |
| Snapshot | Signed peer comparison before forecasting |
| Service | Squared norm of mean residual assigned to all sources |
| Energy | Squared source residual norm |
| Isolation | Negative Isolation Forest score on the residual |
| Late | Sum of energy and service scores divided by their respective training standard deviations |
| Inclusive | Signed comparison including the current source |
| Cosine | Signed peer comparison of normalized residuals |
| Short and Linear | Signed peer scores with a short or multiscale linear forecast |
| Peer | Signed comparison excluding the current source |
| Second | Uncentered squared dot product divided by the feature dimension |
| Short2 and Linear2 | Full centered score with short or multiscale linear forecast |
| Static2 | Full centered score with zero forecast |
| Inclusive2 | Full centered score including the current source |
| Uncentered | Kernel score with uncentered outer products |
| Covariance | Centered second term only |
| CrossPeer | Full excluded-source, centered two-term score |

The numerical run logs are reproducibility evidence for a controlled simulation. No values are assumed competitive results from real benchmarks.
