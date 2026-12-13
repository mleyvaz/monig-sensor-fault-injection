# Fault injection for normal-inverse-gamma sensor fusion

Code and results of

> M. Y. Leyva-Vázquez and F. Smarandache, "Does Post Hoc Evidence Weighting Protect a Sensor Array from a Failing
> Sensor? A Fault-Injection Test of Evidential Regression Fusion Against Consensus and Belief-Function Rules".

Known faults (steps, spikes, drifts, stuck values, and faults shared by a majority of the sources) are injected into the
inputs of evidential regressors trained on two real sensor networks, the Intel Berkeley Research Lab network and
SensEURCity (Zagreb). The evidence-weighted fusion of the sources (MoNIG) is compared with the mean, the median, a Huber
estimate, a range gate followed by the median, Brooks-Iyengar fusion and belief-function rules.

## Contents

| Path | What it holds |
|---|---|
| `experiments/48_nel2_v11_injection/` | The study of the article: code, pre-registration, amendments, results |
| ` ├ PREREGISTRO_v11.md` | Hypotheses, settings and analysis fixed before any code was written (7 Nov 2026) |
| ` ├ README.md` | Dated amendments 1-5 and execution notes |
| ` ├ results/` | `summary48.json` (pre-registered run), `48b/` (same windows, revision analyses), `48c/` (confirmation on new windows), per-window results of every run |
| ` ├ results/manifest/` | Replication manifest: windows, seeds, checkpoint hashes, and every cell of 48b and 48c as CSV |
| ` └ results/TABLES.md` | Every table of the article and its supplement, written by `make_tables.py` |
| `experiments/47_nel2_v10/` | Training of the SensEURCity models (`s8_train.py`); the saved models are in `results/models/` |
| `experiments/46_nel2_v9_review_reanalysis/` | Intel and SensEURCity reference runs whose rows the injection must reproduce before any fault is added |
| `experiments/42_nel2_senseurcity/prep.py` | Preprocessing of SensEURCity |
| `experiments/16_*` to `20_*` | Data loading, network, training loop and splits imported by the scripts above |
| `nel/`, `tests/` | Fusion operators and their unit tests |
| `COMMIT_LOG_exp48.txt` | Hash and date of each commit of the design, code and results |

Seeds and hyperparameters are constants in the `run.py` of experiments 16-20 and 42 and in `s8_train.py`; seeds and
windows of every injected cell are also listed in `results/manifest/manifest48.json`.

## Installation

Python 3.11 or later (the results were computed with 3.14 on a CPU).

    pip install -r requirements.txt

## Reproducing the tables

**1. From the recorded summaries (seconds, no data needed).**

    cd experiments/48_nel2_v11_injection
    python make_tables.py          # -> results/TABLES.md

| Article | Source in `results/` | Script that computes it |
|---|---|---|
| Tables 1, 2 | `summary48.json`, `48b/summary48b.json` | `analyze48.py`, `analyze48b.py b` |
| Tables 3, 4 | `48b/summary48b.json` | `analyze48b.py b` |
| Table 5 | `summary48.json`, `48b/summary48b.json` | `analyze48.py`, `analyze48b.py b` |
| Figure 1 | `48b/summary48b.json` | `make_fig48b.py` |
| Confirmation on new windows | `48c/summary48c.json` | `analyze48b.py c` |
| Tables S1-S7 | `48b/summary48b.json` | `analyze48b.py b` |
| Tables S8, S9 | `48b/grid48.json` | `grid48.py` |
| Table S10 | `48b/secondary48.json` | `secondary48.py` |

**2. From the per-row predictions (minutes).** The fused and source predictions of every row (`48b/*_rows.npz`,
`48c/*_rows.npz`) are too large for this repository and are archived at Zenodo
([10.5281/zenodo.25139971](https://doi.org/10.5281/zenodo.25139971), file `per_row_predictions_v1.0.0.zip`). Unzip
that file over the root of this repository, then run `analyze48b.py b`, `analyze48b.py c` and `grid48.py`. `analyze48.py` (the pre-registered
analysis), `make_fig48b.py`, `secondary48.py` and `gate_fallback48b.py` need only the files already here.

**3. From the raw data (hours).** Raw data are public and are not redistributed.

    python download_data.py --senseurcity        # Intel Lab and SensEURCity (4.9 GB); see DATA.md
    python experiments/42_nel2_senseurcity/prep.py data/raw/senseurcity/senseurcity_data_v02
    git clone https://github.com/yongchand/RELIABLE-BA experiments/47_nel2_v10/third_party/RELIABLE-BA
    git -C experiments/47_nel2_v10/third_party/RELIABLE-BA checkout fec924ff7c9fd439415ff0c8baa8a3bda34d240b
    bash experiments/48_nel2_v11_injection/run_all.sh

The injection uses the saved SensEURCity models; the Intel models are small and are retrained from their seeds inside
`intel48.py`. Before injecting anything, each script checks that the uninjected predictions equal the recorded reference
rows (`experiments/46_*/results/rows/`; the SensEURCity rows are in the Zenodo archive). RELIABLE-BA (MIT licence) is
needed only for the learned fusions of Table S10. To retrain the SensEURCity models, run
`python experiments/47_nel2_v10/s8_train.py D1` and the same with `D2`; MoNIG with its published objective also needs the authors' code
(`github.com/MaHuanAAA/MoNIG`, commit `2be09ed`) in `experiments/46_nel2_v9_review_reanalysis/third_party/MoNIG_official`.

## Reading the results

* The hypotheses, settings and analysis of `summary48.json` were fixed in advance. Everything in `48b/` is post hoc, and
  the README of the experiment says so for each analysis. The rules, windows and criteria of `48c/` were fixed before
  that run.
* The 256-bin frame pre-registered for the belief-function rules proved numerically inadequate (Amendment 5). The
  article reports the corrected frame (`*_fine`); the 256-bin values are kept in Table S1.

## Licence

Code: MIT (`LICENSE`). Results and documentation: CC BY 4.0. The raw data keep the licences of their providers
(`DATA.md`).
