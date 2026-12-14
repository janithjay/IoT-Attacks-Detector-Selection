# Detector Selection for a Low-Cost Out-of-Band Power Watchdog Against On-Device IoT Attacks

Analysis code for the paper of the same name (ICISE 2026, Paper ID 38), by R.M.J. Jayashan, G.A.D.T.P. Jayawardena, H.M.D.S. Herath and B.V.K.I. Vidanage, Faculty of Computing, General Sir John Kotelawala Defence University.

The paper tests the open design choices of a power watchdog (which one-class detector to run, how to calibrate its threshold, how long the persistence rule should be, and how much memory each detector needs) on the public PowerTrace-IoT dataset. The firmware and camera data of the watchdog itself are in a separate repository: [Malware-Detection-System](https://github.com/janithjay/Malware-Detection-System).

## Data

Download PowerTrace-IoT from Zenodo (https://doi.org/10.5281/zenodo.20347924) and unzip it so that the folders sit here:

```
data/PowerTrace-IoT_dataset/train_12h/
data/PowerTrace-IoT_dataset/test_48h/
```

Only the power files are used.

## Setup

```
pip install -r requirements.txt
```

The persistence counter and CUSUM are written in C for speed. Build them once:

- Linux or macOS: `gcc -O3 -shared -fPIC -o libcounter.so counter.c`
- Windows (MinGW-w64 gcc, for example from MSYS2): `gcc -O3 -shared -o counter.dll counter.c`

## Running

Run every command from this folder.

| Step | Command | Output |
|---|---|---|
| 1 | `python cr_flags.py main` | `flags_main.pkl` (all detectors, seeds and persistence lengths) |
| 2 | `python cr_flags.py calib` | `flags_calib.pkl` (calibration variants) |
| 3 | `python cr_flags.py loo` | `flags_loo.pkl` (leave-one-node-out) |
| 4 | `python cr_flags.py sens` | `flags_sens.pkl` (SVM sensitivity, ablation, tanh autoencoder) |
| 5 | `python cr_analyze.py` | `results/results_cr.json`, the numbers in the paper's tables and text |
| 6 | `python cr_diag.py`, `python extra_e2.py`, `python loo_val.py` | `results/diag.json`, `results/extra_e.json`, `results/loo_val.json` (node 3 spikes, feature set E, leave-one-node-out on day 1) |
| 7 | `python make_figs.py`, `python make_tables.py` | figures and LaTeX tables in `figures/` |

Steps 1 to 4 take a few hours on a two-core CPU. No GPU is needed. The `results/` folder already holds the outputs used in the paper, so steps 6 and 7 can be run without repeating steps 1 to 5 (except `make_figs.py`, which also needs `flags_main.pkl`).

`run_experiments.py` is the script behind the version first submitted for review. It is kept for comparison, and `cr_lib.py` reuses its data loading.

## Protocol in short

- Models are trained on normal readings of the 12 h session only: the first 75 % (in time) fits each detector and the last 25 % sets its threshold at the 99th percentile.
- The 48 h session is split at its midpoint. Day 1 is the validation day, used to choose the persistence length K, the detector and the calibration method. Day 2 is the test day and is scored once.
- Windows are 5 readings (10 s) moved by one reading (2 s). An episode counts as detected if an alarm fires between its start and 60 s after its end; every other alarm is a false alarm.

## Tested with

Python 3.13, NumPy 2.5, pandas 3.0, scikit-learn 1.9, SciPy 1.18 and Matplotlib 3.11. The autoencoder is scikit-learn's `MLPRegressor`.

## Citation

R. M. J. Jayashan, G. A. D. T. P. Jayawardena, H. M. D. S. Herath and B. V. K. I. Vidanage, "Detector selection for a low-cost out-of-band power watchdog against on-device IoT attacks," presented at the SCU Int. Conf. on Intelligent Systems and Engineering (ICISE 2026), Sri Lanka, Dec. 2026.
