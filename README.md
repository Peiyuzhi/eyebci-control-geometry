# Control Geometry in Evaluating EEG Ocular Artifact Removal

EyeBCI is the analysis code and small result archive for the paper submitted to ICASSP 2027 (manuscript 15711). The archive contains participant-level outcomes, simulated cell results, figure inputs, run records, and fitted geometry operators. Obtain raw recordings separately.

Records are archived byte-for-byte; absolute paths inside them are historical paths on the authors' machine and do not affect recomputation.

## Installation

    git clone https://github.com/Peiyuzhi/eyebci-control-geometry.git
    cd eyebci-control-geometry

From the repository root, use Python 3.13 and uv. The historical geometry run used Python 3.13.9 on macOS arm64. The archive check was tested with Python 3.13.11 in a fresh environment.

    EYEBCI_VENV=../eyebci-venv
    uv --no-config venv --python 3.13 "$EYEBCI_VENV"
    uv --no-config pip install --python "$EYEBCI_VENV/bin/python" --default-index https://pypi.org/simple -r requirements.txt
    source "$EYEBCI_VENV/bin/activate"

For raw Eye-BCI preparation or ERP CORE, install with **requirements-eeg.txt**. For ICA use **requirements-ica.txt**. The recorded ICA versions are MNE 1.12.1, mne-icalabel 0.9.0 and PyTorch 2.9.1. The run records give no version for pandas, used in Eye-BCI preparation, or pybv, used by the optional synthetic ERP I/O check. **requirements-selftest.txt** includes pybv.

To draw Fig. 1, have `rsvg-convert` from librsvg and `gs` from Ghostscript on your PATH. Figures 1 and 2 use Times New Roman. Set `MPLCONFIGDIR` to place Matplotlib's cache outside the repository. The quick check requires only **requirements.txt** and uses no system rendering tools.

## Quick check

    python -B quick_check.py

Expected output starts with `Archive SHA-256: 35/35 match`, lists `Paper item | Paper | Recomputed | Match`, and ends with `PASS: 151/151 paper checks matched`. The command exits with status 0. A checksum or numerical mismatch produces a nonzero exit.

The validator uses the analysis functions in this repository to recompute participant contrasts, bootstrap intervals, ERP sign-flip and Holm tests, and retention calls. For Table 1 it averages 18 conditions within each of the 20 historical seeds. It uses the historical participant and seed order, 20,000 participant-bootstrap draws and seed 2026090299. Expected values come from the submitted numerical macros and the archived Fig. 2 plot values. Comparison uses the published display precision. The command requires no EEG recordings or network access.

## Data

| Data | Download and version | Expected input |
| --- | --- | --- |
| Eye-BCI | Original [Synapse accession syn64005218](https://doi.org/10.7303/syn64005218) cited by the [dataset paper](https://doi.org/10.1038/s41597-025-04861-9). The preparation code uses the BDF conversions from [MI record 18970793](https://zenodo.org/records/18970793) and [ME record 18971758](https://zenodo.org/records/18971758). Download and unpack the selected participant archives. | MI S01–S15 for fitting and ME S16, S18, S20, S21, S22, S23, S25, S28, S29, S30 and S31 for evaluation. Keep BDF, sync, Tobii and annotation files under Sxx/Sessxx directories. The derived NPZ digests are in `figure_data/eye_full.json` and the geometry input record. |
| ERP CORE P3 | At the [ERP CORE download page](https://erpinfo.org/erp-core) or the [OSF P3 component](https://osf.io/etdkz/), choose **P3 Raw Data and Scripts Only**. The run used the 2026-09-05 OSF snapshot. The exact file digests are in `experiments/EXP006-erpcore-confirm/data_manifest.json`. | Extract the raw EEGLAB files and their companions. Set `ERP_DATA_ROOT` to the extracted P3 directory. Use the included checksum manifest and official exclusions. |
| BNCI 2014-001 | On the [BNCI data portal](https://bnci-horizon-2020.eu/database/data-sets), choose **Four class motor imagery (001-2014)**, the MAT release of BCI Competition IV dataset 2a. Download A01T.mat/A01E.mat through A09T.mat/A09E.mat. | Put the 18 MAT files directly in `BNCI_DATA_ROOT`. Their exact sizes and digests are in `figure_data/bnci.json`. |

Set `MI_RAW` and `ME_RAW` to the downloaded paradigm directories, then prepare the local Eye-BCI inputs as follows.

    export EYEBCI_DERIVED_ROOT="$PWD/../data/derived"
    python -B scripts/prep_local.py --src "$MI_RAW" --paradigm MI --out "$EYEBCI_DERIVED_ROOT" --workers 4
    python -B scripts/prep_local.py --src "$ME_RAW" --paradigm ME --out "$EYEBCI_DERIVED_ROOT" --workers 4

## Paper item to script to output file

Set `OUT` to a directory for generated files. These figure and table commands read the shipped archive.

    OUT="$PWD/../eyebci-output"
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

| Paper item | Script and arguments | Output and archive input |
| --- | --- | --- |
| Fig. 1, construction | `python -B build_overview.py --out "$OUT/figures"` | `figures/F0_construction.pdf` under OUT, using the submitted editable `assets/F0_construction.svg`. Arm construction is implemented in `geometry.py` and `src/method/`. |
| Fig. 2(a), ocular probe | `python -B build_fig2.py --out "$OUT/figures"` | `figures/F1_arm_contrasts.pdf` under OUT. Panel (a) reads `figure_data/plot_data.json` and the geometry r0003 metrics. |
| Fig. 2(b), whitened vs. Euclidean | `python -B build_fig2.py --out "$OUT/figures"` | Same PDF. Panel (b) reads the two endpoints in `experiments/EXP001-geometry/runs/r0003/metrics.json`. |
| Fig. 2(c), Pz by ocular-event stratum | `python -B build_fig2.py --out "$OUT/figures"` | Same PDF. Panel (c) reads `experiments/EXPA01-erp-eye-strata/runs/r0001/metrics.json` and `experiments/EXPB01-ica-iclabel/runs/r0003/metrics.json`. |
| Table 1 and seed quartiles | `python -B describe_seeds.py --out "$OUT/table1"` | `table1.tex`, `table1_numbers.tex`, `seed_quartiles.tex`, `seed_means.csv` and `seed_summary.json` from `figure_data/simulation.json`. Load `table1_numbers.tex` before `table1.tex` in a LaTeX document with booktabs. |
| §§4.1–4.2, Eye-BCI contrasts | `python -B quick_check.py` | Standard output. Uses per-seed Eye-BCI records and per-participant geometry JSON. |
| §4.4, ERP CORE, ICA and BNCI | `python -B quick_check.py` | Standard output. Uses `figure_data/erp.json`, the stratified ERP and ICA archives, and `figure_data/bnci.json`. |

Use these entries to recompute from recordings or synthetic signals. See the limits below before starting a long run.

| Analysis | Command | Historical output |
| --- | --- | --- |
| Geometry (§4.1) | `PYTHONHASHSEED=0 python -B run_validation.py --out "$OUT/geometry"` | `experiments/EXP001-geometry/runs/r0003/` contains metrics, participant JSON and operator matrices. |
| Eye-BCI full labels (§4.2) | `python -B scripts/run_eyebci_full_label_audit.py --out "$OUT/eye_full.json" --null-permutations 1000 --workers 3` | `figure_data/eye_full.json` |
| Eye-BCI count-matched labels (§4.2) | `python -B scripts/run_eyebci_shared_audit.py --out "$OUT/eye_matched.json" --null-permutations 1000 --workers 3` | `figure_data/eye_matched.json` |
| Eye-BCI session-wide locked energy (§4.1) | `python -B scripts/run_surrogate_energy_removal.py --out "$OUT/surrogate_energy.json" --workers 3` | `figure_data/surrogate_energy.json` |
| Known-truth grid (§4.3, Table 1) | `python -B scripts/run_mechanism_grid.py --out "$OUT/simulation.json" --null-permutations 250 --n-seeds 20 --workers 3` | `figure_data/simulation.json` |
| ERP CORE replication (§4.4) | `python -B scripts/run_erpcore_replication.py --data-root "$ERP_DATA_ROOT" --data-manifest experiments/EXP006-erpcore-confirm/data_manifest.json --official-exclusions experiments/EXP006-erpcore-confirm/official_exclusions.json --out "$OUT/erp/metrics.json" --workers 3` | `figure_data/erp.json` |
| ERP CORE strata (§4.4) | `python -B scripts/run_strata.py --out "$OUT/erp-strata" --workers 4` | `experiments/EXPA01-erp-eye-strata/runs/r0001/metrics.json` |
| ERP CORE ICA (§4.4) | `python -B scripts/run_iclabel_refconsistent.py --out "$OUT/ica"` | `experiments/EXPB01-ica-iclabel/runs/r0003/metrics.json` |
| BNCI task retention (§4.4) | `python -B scripts/run_bnci_retention.py --out "$OUT/bnci.json"` | `figure_data/bnci.json` |

## Thresholds

[config/thresholds.yaml](config/thresholds.yaml) lists values, units, code locations, sources and the earliest date verified in the cited records. A date of `not recorded` means no dated source was verified for that setting. It covers the ±0.4 s event guard, ±0.01 probe equivalence band, −0.63 µV ERP retention boundary, 30-participant confirmation floor, and rank rule `k = max(1, round(6C/46))`. It also records the −0.01 BNCI noninferiority boundary, signal windows, diagonal loading, resampling counts and seeds.

The cited analysis plans and amendments are available from the authors on request. An English version will be added in a later release. The authors checked the dates against those records.

## Known limitations

- **Eye-BCI geometry.** Refitting on the local machine stops at the historical `filter drift` assertion. The fitted-filter SHA-256 differs from the archived value and the cause is unresolved. The historical run took 1,853 s. Archive-based numerical checks and figures work independently of refitting. Raw-to-derived preparation, the full-label audit, the count-matched-label audit (`run_eyebci_shared_audit.py`), and the session-wide locked-energy analysis (`run_surrogate_energy_removal.py`) were not rerun. The archived session-wide locked-energy run took 201 s. The archived full-label result has no wall-clock field.
- **ERP CORE.** Download the raw P3 snapshot before running the replication, strata or ICA. These recordings were unavailable for this check. Historical times were 12,484 s for the replication, 64 s for the strata and 491 s for ICA. The 24 retained participants fell below the 30-participant confirmation floor. The archive and figures use the exploratory results.
- **BNCI.** A clean-environment end-to-end run matched all 18 input digests and all 214 numeric fields in the checked analysis blocks. It took 34.9 s locally compared with 26.6 s historically.
- **Simulation.** Table 1 was recomputed from all 360 archived cells. One cell was rerun with its original seed, conditions and 250 null permutations. Its 21 ground-truth values differed by at most 4.11e-15. The full grid took 7,608 s historically and was not rerun here.
- **Precision and rendering.** The archive check compares rounded values at the printed precision, with exact counts and SHA-256 digests. End-to-end comparisons use an absolute tolerance of `1e-12`. The Fig. 1 PDF is a new export of the submitted vector. Renderer and font differences can change PDF bytes and text extraction positions. The render commands were tested with librsvg 2.63.4, Ghostscript 10.08.0 and Matplotlib 3.10.9.

## Additional analyses

These post-submission sensitivity analyses use archived participant and simulation results. The second script independently recomputes the geometry, ERP retention and simulation checks. Run from the repository root after installing the main requirements.

    python -B experiments/restat_A/restat.py --out "$OUT/restat/results.json"
    python -B experiments/restat_B/restat_b.py --out "$OUT/restat/results_b.json"

The reference outputs are [results.json](experiments/restat_A/results.json) and [results_b.json](experiments/restat_B/results_b.json). In these two copies `<local>/` marks path metadata replaced with a placeholder and a repository-relative file name.

### Ocular probe and locked energy

Means and 95% intervals are shown for all participants and after excluding S16. The leave-one-out column gives the range of means obtained by omitting each participant in turn. The probe ranges come from the independent recalculation in [results_b.json](experiments/restat_B/results_b.json).

| Endpoint | Contrast | All 11 participants | Without S16 (n = 10) | Leave-one-out mean range |
| --- | --- | --- | --- | --- |
| Locked energy | Whitened − Euclidean | 0.1719 [0.0385, 0.4083] | 0.0590 [0.0317, 0.0917] | [0.0590, 0.1882] |
| Locked energy | Whitened − uniform | 0.0049 [−0.1067, 0.2079] | −0.0936 [−0.1121, −0.0757] | [−0.0936, 0.0199] |
| Probe excess | Whitened − Euclidean | −0.0336 [−0.0629, −0.0081] | −0.0356 [−0.0673, −0.0076] | [−0.0397, −0.0231] |
| Probe excess | Euclidean − uniform | 0.0220 [0.0054, 0.0404] | 0.0243 [0.0064, 0.0435] | [0.0158, 0.0257] |
| Probe excess | Whitened − uniform | −0.0115 [−0.0428, 0.0197] | −0.0113 [−0.0457, 0.0228] | [−0.0205, −0.0011] |

### Equivalence-band sensitivity

The recorded classification uses a closed equivalence band. The two ERP co-primary contrasts also use the recorded Holm and direction checks.

| Contrast | 95% interval | ±0.005 | ±0.01 | ±0.02 |
| --- | --- | --- | --- | --- |
| Whitened − Euclidean | [−0.0629, −0.0081] | Difference | Difference | Difference |
| Euclidean − uniform | [0.0054, 0.0404] | Difference | Difference | Difference |
| Whitened − uniform | [−0.0428, 0.0197] | Unresolved | Unresolved | Unresolved |
| Guarded − uniform (full event labels) | [−0.0308, 0.0094] | Unresolved | Unresolved | Unresolved |
| Guarded − uniform (median, full event labels) | [−0.0313, 0.0010] | Unresolved | Unresolved | Unresolved |
| Guarded − uniform (prior count-matched labels) | [−0.0237, 0.0136] | Unresolved | Unresolved | Unresolved |
| Magnitude of Euclidean − uniform, minus magnitude of guarded − uniform | [−0.0185, 0.0092] | Unresolved | Unresolved | Equivalent |
| Supervised − uniform | [−0.1405, −0.0206] | Difference | Difference | Difference |
| Circular − uniform | [−0.0108, 0.0214] | Unresolved | Unresolved | Unresolved |
| Raw − uniform | [−0.0676, 0.0604] | Unresolved | Unresolved | Unresolved |
| Fp1 − uniform | [−0.0642, 0.0258] | Unresolved | Unresolved | Unresolved |
| Supervised − raw | [−0.1729, 0.0109] | Unresolved | Unresolved | Unresolved |
| Euclidean − raw | [−0.0432, 0.0936] | Unresolved | Unresolved | Unresolved |
| Uniform − raw | [−0.0604, 0.0676] | Unresolved | Unresolved | Unresolved |
| Guarded − raw | [−0.0737, 0.0546] | Unresolved | Unresolved | Unresolved |
| Supervised − guarded | [−0.1257, −0.0068] | Difference | Difference | Difference |
| Supervised − circular | [−0.1377, −0.0344] | Difference | Difference | Difference |
| Supervised − Fp1 | [−0.0940, −0.0282] | Difference | Difference | Difference |
| Euclidean − guarded | [0.0157, 0.0534] | Difference | Difference | Difference |
| ERP guarded − uniform (co-primary) | [−0.0019, 0.0138] | Unresolved | Unresolved | Equivalent |
| ERP supervised − uniform (co-primary) | [−0.2633, −0.1499] | Difference | Difference | Difference |
| ERP random rank − uniform (exploratory) | [0.0027, 0.0196] | Difference | Difference | Equivalent |

### ERP retention margins

A pass requires a 95% lower bound above the negative margin and a one-sided p-value below 0.05.

| Arm | Mean difference and 95% interval (µV) | 0.30 µV | 0.50 µV | 0.63 µV | 0.80 µV | 1.00 µV |
| --- | --- | --- | --- | --- | --- | --- |
| LS-EOG | 0.3336 [0.0416, 0.7033] | Pass | Pass | Pass | Pass | Pass |
| Supervised EOG | 0.1066 [−0.3510, 0.5655] | Fail | Pass | Pass | Pass | Pass |
| Uniform | −0.6192 [−0.8169, −0.4298] | Fail | Fail | Fail | Fail | Pass |
| Guarded | −0.7232 [−0.9170, −0.5368] | Fail | Fail | Fail | Fail | Pass |
| Circular | −0.3558 [−0.4597, −0.2569] | Fail | Pass | Pass | Pass | Pass |
| Random rank | −1.0765 [−1.3599, −0.8058] | Fail | Fail | Fail | Fail | Fail |
| ICA eye | 0.5725 [0.1311, 1.1196] | Pass | Pass | Pass | Pass | Pass |
| ICA tutorial | 0.2643 [−0.2003, 0.7471] | Pass | Pass | Pass | Pass | Pass |

At 0.30 µV, the one-sided p-value for supervised EOG was 0.0508, and its lower bound was below −0.30 µV.

### Simulation uncertainty and prespecified criteria

Each seed averages 18 conditions. The table reports means and 95% t intervals across 20 seed means.

| Method | Residual ocular energy (ρ) | Brain distortion (δ) | Cost (U) |
| --- | --- | --- | --- |
| Raw | 1.0000 [1.0000, 1.0000] | 0.0000 [0.0000, 0.0000] | 1.0000 [1.0000, 1.0000] |
| LS-EOG | 0.0218 [0.0163, 0.0273] | 0.0052 [0.0041, 0.0064] | 0.0270 [0.0206, 0.0334] |
| Uniform GEVD (rank 4) | 0.4935 [0.4348, 0.5521] | 0.1370 [0.1141, 0.1599] | 0.6305 [0.5734, 0.6875] |
| Guarded GEVD (rank 4) | 0.9979 [0.9970, 0.9988] | 0.0434 [0.0401, 0.0467] | 1.0413 [1.0377, 1.0449] |
| Random rank 4 | 0.8657 [0.8142, 0.9171] | 0.1454 [0.1209, 0.1698] | 1.0110 [0.9637, 1.0583] |
| Oracle rank 4 | 0.0754 [0.0430, 0.1078] | 0.2121 [0.1766, 0.2477] | 0.2875 [0.2511, 0.3239] |
| Oracle rank 12 | 0.0554 [0.0260, 0.0848] | 0.3885 [0.3577, 0.4192] | 0.4439 [0.4068, 0.4810] |

Paired differences use seed-matched 95% t intervals. A miss is a failure to identify a true improvement over the random-rank baseline. The miss row was computed from the archived per-cell miss rates using the same seed grouping and interval calculation. [Simulation archive](figure_data/simulation.json)

| Paired comparison | Mean difference and 95% interval | Seeds with positive difference |
| --- | --- | --- |
| Guarded − raw U | 0.0413 [0.0377, 0.0449] | 20 |
| Uniform − raw U | −0.3695 [−0.4266, −0.3125] | 0 |
| Random rank 4 − raw U | 0.0110 [−0.0363, 0.0583] | 13 |
| Guarded − uniform false-benefit rate | 0.0208 [−0.0859, 0.1275] | 12 |
| Guarded − uniform misranking rate (M1) | −0.1048 [−0.1483, −0.0612] | 3 |
| Guarded − uniform miss rate | −0.1352 [−0.2422, −0.0282] | 5 |

Guarded and uniform mean rates were misranking 0.3860 vs. 0.4907, false benefits 0.4718 vs. 0.4509, misses 0.3757 vs. 0.5109. The false-benefit denominator was small. In 208 of 360 runs, it included just one of the five judged methods.

The mechanism criterion applied Spearman tests across nine (occupancy, SD ratio) group medians. Load is occupancy × squared ocular-to-background SD ratio. Both trends had to reach ρ ≥ 0.7 and p < 0.05.

| Trend with load | Spearman ρ | p-value |
| --- | --- | --- |
| Uniform ocular covariance share | 0.9667 | 2.155e-05 |
| Misranking gap (uniform − guarded) | 0.5378 | 0.1353 |

The misranking-gap trend fell short of the mechanism criterion. The utility criterion required guarded to reduce both the misranking and false-benefit rates by at least 0.05 and to increase the miss rate by at most 0.05 versus uniform. Misranking and misses met their requirements. False benefits did not, so the utility criterion was not met.

### Simulation cost weights

The table gives the mean cost at each weighting. Lower costs indicate better performance under that weighting.

| Method | ρ+δ | 0.25ρ+0.75δ | 0.75ρ+0.25δ |
| --- | --- | --- | --- |
| Raw | 1.0000 | 0.2500 | 0.7500 |
| LS-EOG | 0.0270 | 0.0094 | 0.0176 |
| Uniform GEVD (rank 4) | 0.6305 | 0.2261 | 0.4043 |
| Guarded GEVD (rank 4) | 1.0413 | 0.2820 | 0.7593 |
| Random rank 4 | 1.0110 | 0.3254 | 0.6856 |
| Oracle rank 4 | 0.2875 | 0.1779 | 0.1096 |
| Oracle rank 12 | 0.4439 | 0.3052 | 0.1387 |

| Cost difference | ρ+δ | 0.25ρ+0.75δ | 0.75ρ+0.25δ |
| --- | --- | --- | --- |
| Guarded − raw | 0.0413 | 0.0320 | 0.0093 |
| Oracle rank 4 − rank 12 | −0.1564 | −0.1273 | −0.0291 |

Sensitivity analyses for the 0.4 s protection window and the rank rule require refitting. They were not run because refitting on the local system did not reproduce the archived filter hashes.

## License

The [MIT License](LICENSE) applies only to the code in this repository. Follow the relevant dataset terms when reusing result records and fitted geometry operators derived from public datasets. Third-party software is installed separately and is not distributed with this repository.

| Dataset | License and official source |
| --- | --- |
| Eye-BCI original Synapse release | CC0 1.0 Universal. [Synapse record](https://www.synapse.org/Synapse:syn64005218) · [DOI rights metadata](https://api.datacite.org/dois/10.7303/syn64005218) |
| Eye-BCI Motor Imagery BDF, v1 | CC0 1.0 Universal. [Zenodo record 18970793](https://zenodo.org/records/18970793) |
| Eye-BCI Motor Execution BDF, v1 | CC0 1.0 Universal. [Zenodo record 18971758](https://zenodo.org/records/18971758) |
| ERP CORE P3 | The ERP CORE sharing notice specifies CC BY-SA 4.0. The OSF P3 metadata lists CC BY 4.0. See the official pages for the applicable terms. [ERP CORE sharing notice](https://erpinfo.org/erp-core) · [OSF P3 record](https://osf.io/etdkz/) · [OSF license metadata](https://api.osf.io/v2/licenses/563c1cf88c5e4a3877f9e96a/) |
| BNCI Horizon 2020 001-2014 | CC BY-ND 4.0. [BNCI Horizon 2020 data catalogue](https://bnci-horizon-2020.eu/database/data-sets) |
