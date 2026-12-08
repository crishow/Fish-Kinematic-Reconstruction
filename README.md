# Core computational methods for fish kinematic reconstruction

This package implements the mathematical methods described in the revised manuscript and Supplementary Notes S3–S4. It is a newly assembled, equation-based implementation, not an archived copy of the original experimental software. Its analytical software tests do not establish reproduction of the reported experimental results. Historical implementation equivalence must be assessed by the authors before submission.

## Installation and software check

Use Python 3.10+ and install `python -m pip install -r requirements.txt`. Run `python self_test.py` and `python run_core.py --help`. Tested with Python and NumPy 2.3.5, SciPy 1.17.0, OpenCV 4.13.0 and PyTorch 2.10.0 CPU. The tests use analytical inputs only; no experimental data are included. No network or model weights are required for these core computations.

## Components

- `ci.py`: grayscale conversion, Otsu separability, Sobel count, normalization, temporal intensity variation, weighted CI and optional calibration routines.
- `routing.py`: EMA and strict Schmitt thresholds; equality retains the previous state. `equivalent_beta` preserves exponential time scale.
- `calibration.py`: fit the CI–amplitude relation to supplied measurements, compute R² and engineering critical CI. No fitted paper results are hard-coded.
- `reconstruction.py`: joint cubic B-spline optimization with geometric and reactive-force-based penalties; input starts from extracted midlines rather than raw video segmentation.
- `metrics.py`: amplitude, frequency, St, errors, acceleration, PSD, IoU, matched-frame RMSE, tracking rate, descriptive statistics.
- `run_core.py`: command-line entry points. `config.json` contains manuscript-confirmed settings.

## Experimental inputs and execution

Experimental data are not included. Request the actual data and historical settings from the corresponding author. The following are input contracts, not supplied datasets. Paths are user-provided. Run commands from the package directory.

### CI and routing

`python run_core.py ci --help`

Input NPZ: `frames` uint8 [T,H,W] grayscale or [T,H,W,3] BGR. Pass `--roi X Y W H` (pixels), `--emax E` (actual calibrated count) and either `--first-raw` (only if actual initial value is the first raw CI) or `--previous-ci C` and `--previous-mode Efficient|Robust` for continuation. For continuation also include `previous_frame` in NPZ. Output CSV gives features, raw/smoothed CI and mode. No automatic assumption about original ROI, Emax or initialization is made. This evaluates routing decisions, not YOLOv8/SAM 2 inference.

### CI–amplitude calibration

`python run_core.py calibrate calibration.csv fit.json`

CSV columns: `ci`, `amplitude_reference_mm`, `amplitude_estimate_mm`. Each row must be a genuine matched calibration observation. Use the same raw/smoothed CI aggregation as the experiment. The feature-weight grid function also accepts actual candidate weights and labelled features; no grid or reference images are invented.

### Joint reconstruction

`python run_core.py reconstruct --help`

Input NPZ: `raw_m` [T,M,2], `s_m` [M] increasing from zero to reference length, `diameter_m` [M] dorsoventral height, scalar `u_bulk_m_s`, scalar `rho_kg_m3`, `yc_m` [T], `theta_rad` [T]. Optional `initial_controls` [T,15,2] allows the actual warm-start state, and `reference_h_m` [T,M] permits acceleration comparison. Supply actual joint window and `--max-iter`. Output NPZ contains reconstructed midlines, lateral displacement, reactive-force proxy, controls, separate loss terms, stopping status, and optional residual statistics. A max-iteration stop is not a convergence claim.

The equation-based solver uses SI coordinates, clamped uniform cubic splines, central differences with one-sided boundary stencils, trapezoidal quadrature in space, and a sum of per-frame objectives; yaw and centroid coordinates are supplied as fixed inputs. Least squares initializes each frame if no initial controls are supplied. The actual knot placement, temporal stencil, loss normalization, initialization/warm-start, coordinate scale and optimizer settings need to match the historical program for numerical equivalence. The reported weights are retained, not retuned. Their effect depends on units and discretization. The supplied solver does not validate the EBT force proxy as a physical force measurement. The caller must select the actual quasi-planar analysis intervals.

### Kinematic evaluation

`python run_core.py windows trajectories.npz window_metrics.json`

NPZ: `reference_tail_mm` and `estimated_tail_mm` matched vectors, `windows` [W,2] integer start and exclusive end for actual five-cycle windows, `u_bulk_m_s` scalar or [W]. Output per-window A, f, St, signed amplitude error, absolute relative St error and sequence average. Window selection is supplied by the caller, not inferred. Acceleration uses second central differences and excludes endpoints; verify historical stencil before claiming exact reproduction. `metrics.py` also exposes Welch PSD and reference-based accuracy functions. For tracking, supply actual validity arrays (pose confidence >=0.50; adaptive valid mask and finite tail coordinate). Undefined jointly valid RMSE is NaN, not zero.

### Ablation summaries

`python run_core.py ablation ablation_sequences.csv table1.json`

CSV columns: `configuration` (Baseline/A1/A2/A3/A4), `sequence_id`, `miou_pct`, `full_system_fps`, `acceleration_residual_sd_mm_s2`, `mean_absolute_relative_st_error_pct`. Use one row per actual sequence per configuration. Output n, mean and sample SD. No experimental results are reconstructed from published summary statistics.

## Scope

Core numerical implementation only. Actual calibration, annotation, visual inference, training, video timing and experimental data are needed to reproduce the article's results. Do not characterize this package as the exact original software or a verified full-pipeline reproduction until checked against the actual research records. Authors should resolve the remaining settings and run real-data comparisons before sharing it as the research implementation.
