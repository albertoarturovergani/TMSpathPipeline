# REST features

The notebook `20261209_REST_v1.ipynb` uses [report61](REST61.md) by default. That guide covers the 61 report measures, saved files and reproducibility checks.

## Custom mode for separate analyses

The examples below describe the earlier feature selection API. Passing explicit lists activates this mode. Save exploratory results in a folder separate from the report.

```python
temporal = ["hjorth"]
connectivity = []
spectral = []

rest_results, json_data = tmsr.extractRestFeatures(
    postICA_rest=rest_final,
    json_data=json_data,
    experiment_dir=experiment_dir,
    sub=sub,
    temporal=temporal,
    connectivity=connectivity,
    spectral=spectral,
    save=True,
)
```

This example extracts only Hjorth mobility and complexity. A selector names a group of measures and can produce several features.

## Available selectors

| Family | Selector | Outputs with the default bands and references |
|---|---|---|
| `spectral` | `fooof_aperiodic` (alias `aperiodic`) | FOOOF exponent and offset (2) |
| | `relative_power` | Relative power in five bands (5) |
| | `corrected_power` | Power corrected for the aperiodic component (5) |
| | `fooof_periodic` (alias `peaks`) | Peak frequency, height and bandwidth in five bands (15) |
| | `fooof` | Combines `fooof_aperiodic` and `fooof_periodic` without duplicating results (17) |
| | `absolute_power` | Absolute power in five bands (5, optional) |
| `connectivity` | `wpli2_debiased` | Debiased wPLI² across five bands × two references (10) |
| | `imcoh` (alias `imcoh_abs`) | Absolute imaginary coherence across five bands × two references (10) |
| | `psi` | Phase slope index across five bands × two references (10, optional) |
| | `gc` | Left-to-right, right-to-left and net Granger causality (GC) across six bands × two references (36, optional) |
| | `trgc` | Net GC corrected for time reversal across six bands × two references (12, optional) |
| `temporal` | `lz` | Normalized Lempel–Ziv complexity (1) |
| | `hjorth` | Mobility and complexity (2) |
| | `permutation_entropy` | Permutation entropy (1) |
| | `sample_entropy` | Sample entropy (1) |
| | `acf_decay` | First time the autocorrelation crosses 1/e (1) |
| | `rms_variability` | Robust RMS variability (1) |
| | `rest_pcist` | Arithmetic mean and sample standard deviation of the primary PCIst values for 100 averages of 100 REST trials each (2). The diagnostics store the baseline sweep separately. |

The five default bands are delta (1–4 Hz), theta (4–8 Hz), alpha (8–13 Hz), beta (13–30 Hz) and gamma (30–40 Hz). GC and TRGC also include the full 1–40 Hz range. Connectivity uses the average reference and current source density (CSD). Each region of interest (ROI) is a group of sensors.

The original notebook selection in this mode produced **56 features** across three domains, with 27 spectral, 20 connectivity and 9 temporal or complexity measures. Adding `gc` and `trgc` expands this panel to **104 features**.

Use the selector names to combine measures across families.

```python
temporal = ["hjorth"]
connectivity = ["psi"]
spectral = ["fooof"]
```

The global PSI feature averages the absolute values over the 15 pairs of six ROIs. It summarizes the strength of the phase slope index. Aggregation removes the net direction of individual connections.

## Lists, options and compatibility

- Passing at least one list makes the selection explicit. In this mode, `[]` or `None` disables a family. For example, passing only `temporal=["hjorth"]` enables just the Hjorth measures.
- Unrecognized names raise an error.
- Names are case-insensitive. Spaces and hyphens become underscores, so `FOOOF Aperiodic` and `fooof_aperiodic` are equivalent. Selection metadata use canonical names for aliases. Repeating a measure or selecting it both directly and through `fooof` produces one calculation and one set of columns.
- Omitting all three lists or setting all three to `None` preserves the earlier function behavior. The `rest_compute_*` flags, pre- and post-ICA comparison and PCIst aligned to TEP triggers belong to this older mode.
- In selection mode, the three lists control the calculations. Passing `preICA_rest` or `pcist_module_name` leaves pre- and post-ICA comparisons and TEP-trigger analyses disabled.
- When `rest_pcist` is selected, the `pcist_*` settings in `json_data` define the primary calculation and baseline sweep, as in TEP. Select `temporal=["rest_pcist"]` explicitly. The `do_pcist` flag alone cannot activate it.

Group calculation options by family.

```python
feature_options = {
    "spectral": {"fooof_window_seconds": 4.0, "fit_range": [4.0, 40.0]},
    "connectivity": {"n_epochs": 10},
    "temporal": {"pcist_windows": 100, "pcist_replicates": 100, "pcist_seed": 42},
}
# Pass feature_options=feature_options to the same call.
```

Keep the configuration consistent across participants. Invalid names or values raise an error. Omit `feature_options` to use the defaults.

## Methods and interpretation

In this mode, REST FOOOF uses 4 s windows at the native sampling rate and fits 4–40 Hz. The TEP settings differ, as described below.

- `relative_power` and `absolute_power` use the earlier SciPy procedure with 4 s Hamming windows at 128 Hz, 50% overlap, a 1024-point FFT and PSD in µV²/Hz.
- Connectivity uses MNE and MNE-Connectivity on 10 disjoint 8 s windows with average reference and CSD.
- Lempel–Ziv complexity uses AntroPy on 8 s windows.
- Hjorth measures, entropies, autocorrelation (ACF) and RMS use 5 s windows at 256 Hz. AntroPy computes the entropies. Explicit NumPy/SciPy formulas compute Hjorth measures, ACF and RMS.
- REST PCIst retains the sampling rate of the final signal. Diagnostics record the windows and aggregation procedures.

For historical recordings, the high-pass value in the file header may differ from the nominal processing setting. Check the actual filters when interpreting the lower end of the delta band and regions near the 45 Hz low-pass cutoff. Limiting the FOOOF fit to 4–40 Hz does not refilter the signal or recover attenuated frequencies. A numerical result alone cannot establish fit quality or biological validity.

`rest_pcist` forms 100 replicates. Each averages 100 spontaneous EEG trials. The algorithm computes PCIst on every average and summarizes the distribution. This **exploratory** measure uses no stimulus. It differs from the null or control PCIst aligned to TEP triggers and has not been validated as a perturbational measure.

An undetected peak yields `None`. GC and TRGC values remain missing when data rank or conditioning is insufficient, and diagnostics record the reason. Both the 56-column and 104-column panels can therefore contain missing values.

## REST FOOOF with 4 s windows and a 4–40 Hz fit

For `fooof_aperiodic`, `fooof_periodic` and the fit used by `corrected_power`, version `rest-selected-1.6` defaults to `fooof-rest-2.0`. PSD estimation and fitting use the final `Raw` sampling rate and **V²/Hz** without resampling, rereferencing or additional filtering. The **4–40 Hz** range determines which points FOOOF fits. It leaves the input signal unchanged.

This mode retains interpolated EEG channels and excludes only those still listed in `raw.info["bads"]`. Each finite segment free of BAD/EDGE annotations is processed separately. Welch windows never cross a join, an excluded interval or a nonfinite sample. The algorithm skips segments shorter than the requested window without concatenating segments or shortening the window.

SciPy Welch uses **4 s Hann windows**, 50% overlap, arithmetic averaging, `nperseg=round(4 * Fs)` and `nfft=nperseg`, with no zero padding. The global PSD is a weighted mean of segment PSDs. Each segment's weight is its number of complete windows, giving every window equal weight. For sampling rates of 128, 512 and 4096 Hz, the frequency spacing is **0.25 Hz**. The recorded sample counts, overlap and duration reflect any rounding required for a fractional sampling rate. At least one complete window and three frequency bins in the fit range are required. The upper limit cannot exceed the native Nyquist frequency.

FOOOF uses `aperiodic_mode="fixed"` and the remaining library defaults, including peak criteria and the maximum peak count. The algorithm does not impose extra peak thresholds or limits to speed up processing.

```python
feature_options = {
    "spectral": {
        "fooof_window_seconds": 4.0,
        "fit_range": [4.0, 40.0],
    },
    "temporal": {"pcist_windows": 100, "pcist_replicates": 100, "pcist_seed": 42},
}
```

`fooof_window_seconds` accepts a finite positive duration or `None`. The options `sfreq`, `window_seconds`, `overlap` and `nfft` affect only `relative_power` and `absolute_power`, which retain the earlier Hamming procedure. The legacy fields `rest_features_aperiodic_fmin/fmax` do not set the fit range in selection mode.

The keys `fooof|offset` and `fooof|exponent` retain their original aggregation, the arithmetic mean across channels with valid fits. Offset is in **log10(V²/Hz)**. Individual fits are in `rest_results["diagnostics"]["spectral"]["channels"]`. The aliases are `intercept=offset`, `slope=exponent`, `fiterror=error`, `r2=r_squared` and `n_resonances=n_peaks`. The `slope` field represents the model's `exponent` parameter. The fitted straight line in log–log space has the opposite sign. Periodic peaks come from the same fit. Within each band, only channels with a detected peak contribute their dominant peak to the summary. An absent peak remains `None`.

`corrected_power` subtracts the aperiodic model from the same native PSD, then converts the result to µV²/Hz for integration over each band. The output is in **µV²**. Negative values are retained. The 4–40 Hz fit does not fully cover the 1–4 Hz delta band. Its four FOOOF features (`corrected_power`, `peak_cf`, `peak_pw` and `peak_bw`) remain **`None` with the reason in the diagnostics**. No extrapolation is performed. Relative and absolute delta power retain separate calculations. The panel retains the original **56 keys** even when some values are missing. Absent peaks and failed fits can also produce missing values. Diagnostics record fit errors, R² and channel counts without applying an automatic R² threshold.

With `save=True`, a FOOOF calculation also writes `5.Extra/FE/<sub>_REST_fooof_channels.csv`. The columns are `channel`, `channel_index`, `intercept`, `slope`, `fiterror`, `r2`, `n_resonances`, `status` and `reason`. The path is recorded in `rest_results["files"]["fooof_channels_csv"]` and the `REST_fooof_channels_csv` field of the parameters JSON. These details add no scalar features. Metadata in `rest_results["diagnostics"]["spectral"]["fooof"]` include the effective fit range, units, `welch.nperseg`, `nfft`, window count, frequency grid and included and excluded segments.

The REST and TEP defaults **use different input windows**. A post hoc TEP fit over 4–40 Hz uses a window spanning one epoch (about 0.8 s). Matching the fit range still leaves different input signals and frequency resolutions. The TEP notebook's separate procedure uses 1024-sample Welch windows and the full fit range. It remains unchanged.

Use both settings below to reproduce that historical TEP procedure explicitly.

```python
feature_options = {
    "spectral": {"fooof_window_seconds": None, "fit_range": None},
}
```

Only when **both** values are `None` does the method become `fooof-tep-1.0` with `equivalent_to_tep=True`. This procedure uses 1024-sample Welch windows on concatenated clean segments, SciPy's fallback for short inputs and a fit over all positive frequencies. Equivalence applies to the algorithm and configuration given identical input. Spontaneous REST data, TEP epochs and channel-level aggregation remain different. Setting just one option to `None` does not activate this mode.

Version 1.5 used that full-range procedure by default. A still earlier REST method used 128 Hz, a 1–40 Hz fit and PSD in µV²/Hz. Converting from µV²/Hz to V²/Hz reduces the offset by 12 for an otherwise identical spectrum and fit. The unit conversion cannot account for changes in PSD estimates, windows or fit range. For comparable results, repeat extraction for every participant with the same version and configuration. PCIst remains at `rest-pcist-3.2`, with the same notebook lists and flags.

## REST PCIst trial averages, primary baseline and sweep

The **9 December 2026** update introduced `common/tmspath_pcist.py` so REST and TEP share the logic for constructing a baseline grid within the requested limits. Both pipelines read the same `pcist_*` keys and call the original `calc_PCIst` core separately. The notebook uses **100 trials per average and 100 replicates**. The number of REST trials is independent of the TEP trial count. The core receives the channels × time matrix of each replicate average for two calculations.

1. **Primary PCIst.** A fixed baseline yields one PCIst value for each average of 100 trials. Across the 100 averages, `rest_pcist|mean` and `rest_pcist|std` are the **arithmetic mean and sample standard deviation (SD)** of valid primary results. The SD uses `ddof=1`, with divisor `n_valid - 1`, and requires at least two valid replicates. With one valid replicate the mean is available, the SD is `None` and the group status is `partial`.
2. **Baseline sweep.** The core estimates PCIst for each baseline on the grid. For each replicate the diagnostics retain the sweep rows, median and interquartile range (IQR) of valid values across the six baselines. Across replicates, the summary reports the **arithmetic mean and sample SD of the replicate medians**. Individual IQRs remain in the replicate details. This SD also uses `ddof=1` and is unavailable with fewer than two valid medians. Sweep statistics are separate from the primary mean and SD and add no columns to the **56-feature panel**.

The following example sets the shared parameters in `json_data`.

```python
json_data.update({
    "pcist_baseline_window_ms": (-150.0, -10.0),
    "pcist_response_window_ms": (10.0, 300.0),
    "pcist_k": 1.2,
    "pcist_min_snr": 1.1,
    "pcist_max_var": 99.0,
    "pcist_n_steps": 100,
    "pcist_embed": False,
    "pcist_baseline_corr": False,
    "pcist_baseline_sweep": True,
    "pcist_baseline_sweep_start_ms": -300.0,
    "pcist_baseline_sweep_end_ms": -10.0,
    "pcist_baseline_sweep_step_ms": 50.0,
    "pcist_baseline_sweep_min_duration_ms": 50.0,
})
feature_options = {
    "temporal": {"pcist_windows": 100, "pcist_replicates": 100, "pcist_seed": 42},
}
```

With these settings, every sweep baseline ends at −10 ms. The start times are −60, −110, −160, −210, −260 and −300 ms. The grid includes the −300 ms limit and stops before −310 ms. Setting `pcist_baseline_sweep=False` disables the sweep only. The primary calculation remains active if the list includes `rest_pcist`.

PCIst uses the sampling rate of the final REST `Raw` without resampling to 256 Hz. Trial limits come from `epochs_timewindow_min/max` in `json_data`, in seconds. With the notebook settings of −0.4 and +0.4 s, the sample indices run from `round(-0.4 * Fs)` to `round(0.4 * Fs)`, including both endpoints and zero. This mode retains channels already interpolated in the final signal. Channels still listed in `raw.info["bads"]` are excluded. When any are excluded, the average reference is recomputed over the remaining channels. Otherwise, the final reference is preserved. Historical bad-channel lists in the JSON do not remove previously interpolated channels. The signal remains in volts. Using the final sampling rate can increase runtime and memory requirements, particularly at high sampling rates with the sweep enabled.

Each average is centered over the interval specified in seconds by `baseline_cor_tmin/max` in `json_data`. The current notebook uses [−150, 0] ms, including both endpoints under the MNE convention. The flag `pcist_baseline_corr` controls an additional correction inside the core. The core's time masks exclude the right endpoint.

`feature_options["temporal"]` uses `pcist_windows=100` trials per average, `pcist_replicates=100` averages, `pcist_seed=42` and `pcist_max_level=2`. The API accepts other positive integers for the trial and replicate counts. The scientific notebook sets both to 100. A replicate needs exactly the requested number of trials. An incomplete selection remains unavailable.

Sampling prioritizes disjoint trials distributed over the signal and uses dyadic offsets when needed. Diagnostics record the seed, windows and overlaps for each replicate. Replicates may reuse individual trials or entire trial sets. The procedure records the number of distinct sets and assumes no independence between replicates. If trial cancellation produces an exactly zero average, the core's valid zero PCIst result is retained. Calculation errors and nonfinite results remain missing.

Sweep results are in `rest_results["diagnostics"]["temporal"]["groups"]["rest_pcist"]["baseline_sweep"]`. The diagnostic list `replicates` contains details for each replicate.

```python
pcist_diagnostics = rest_results["diagnostics"]["temporal"]["groups"]["rest_pcist"]
baseline_sweep = pcist_diagnostics["baseline_sweep"]
sweep_mean = baseline_sweep["mean"]     # Arithmetic mean of the replicate medians.
sweep_std = baseline_sweep["std"]       # Sample SD of the same medians, ddof=1.
```

The feature CSV exports `rest_pcist|mean` and `rest_pcist|std`. The JSON also retains the sweep. The metadata field `method_version` is `rest-selected-1.6` for the overall result and `rest-pcist-3.2` for the `rest_pcist` diagnostic group. Both the group and the outer sweep summary record `std_ddof=1`.

Version 3.2 retains the arithmetic mean and replaces the previous between-replicate IQR with the sample SD. There is no alias for the old key. The two versions measure dispersion differently. Earlier results from single windows also have a different core input and interpretation from results on trial averages. To compare participants consistently, repeat extraction for all participants with the same version and configuration.

## Outputs

- `rest_results["metrics"]` contains a dictionary of participant-level values with explicit keys for the measure, band and reference.
- `rest_results["diagnostics"]` contains the configuration, quality checks and reasons for missing values.
- `save=True` writes `<sub>_REST_selected_features_summary.json` and `<sub>_REST_selected_features.csv` in `5.Extra/FE` and records results in the parameters JSON. A FOOOF run also saves a CSV of channel-level fits.
- `save=False` returns the results in memory without writing files.

Extraction works on copies of the input signal and is independent of working folders from earlier analyses.

## Provenance and checks

The implementations draw on the following scripts from the `ChatGPT/TMSpath` analysis workspace. The paths document provenance only. The pipeline does not import these scripts at runtime.

- `work/rest_current_20261119/compute.py` covers the spectrum, Lempel–Ziv complexity and GC/TRGC.
- `work/rest_reviewed_<subject>_20261112/compute.py` covers band definitions and power integration.
- `work/analysis_dashboard/connectivity_compute.py` covers ROIs, windows, references, connectivity and PSI aggregation.
- `work/rest_temporal_features_20261120/temporal.py` contains six temporal measures.
- `prepare_subject` in `work/rest_microstates_20261120/microstates.py` prepares the signal for those six measures.
- `work/rest_pcist_pilot_20261119/pcist_windows.py` covers sampling and REST PCIst.

From the repository root, with the scientific dependencies installed, run the synthetic tests below.

```bash
python -m unittest discover -s scripts/tests -p "test_rest_selected_*.py" -v
python -m unittest discover -s scripts/tests -p "test_rest_fooof_*.py" -v
```

These tests check selection, saved outputs, formulas, counts, BAD/EDGE annotations and preservation of the input signal. The FOOOF tests also verify window weighting, separation of segments and explicit legacy mode. The tests use no participant recordings.
