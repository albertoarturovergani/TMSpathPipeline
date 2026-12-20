# REST · 61-feature report profile

The `20261209_REST_v1.ipynb` notebook runs the `report61` profile on the final, reviewed FIF and its matching parameters. It reloads the saved signal at the precision used for the report matrix. It computes the values directly from the recording without reading an existing dataframe.

Profile `rest-selected-report61-20261217-hp01` uses a 0.1 Hz high-pass filter before channel selection and ICA and again in the final filter. The final low-pass cutoff remains 45 Hz. The 61 feature keys, FOOOF settings, frequency bands and PCIst parameters are unchanged.

To switch from the 15 December profile with a 0.5 Hz high-pass cutoff, reprocess the original recording in a new analysis folder. A FIF already filtered at 0.5 Hz cannot recover previously attenuated frequencies. Repeat the review if the ICA decomposition changes. The profile checks the filter declared in the parameters and requires an average reference.

## Repeat feature extraction only

From the `scripts` folder, use the project's Python 3.12 environment to check a participant's parameter file.

```powershell
python -m rest.rest61_from_fif "../data/SUB001/REST/processing/SUB001REST_pars.json"
```

With no additional options, the command compares the computed measures against the existing summary and leaves the files unchanged. Add `--save` to update the results and figures. Before replacing them, the command archives the previous versions in `5.Extra/FE/report61_history/<run_id>`. The notebook saves new results directly.

## Protocol

- **Input signal.** The final REST signal uses an average reference, a nominal 0.1–45 Hz passband and the original 4096 Hz sampling rate. FIF high-pass metadata may differ from the nominal setting. The profile excludes currently marked bad channels, channels previously marked as bad and interpolated channels.
- **Spectral measures (27).** Welch's method uses a 128 Hz sampling rate, 512-sample Hamming windows, 256 samples of overlap, a 1024-point FFT and a 0.125 Hz frequency grid. Fixed-mode FOOOF fits the PSD in µV²/Hz over 1–40 Hz. Relative power uses total power over 1–40 Hz as the denominator. For valid fits, corrected power integrates the PSD minus the aperiodic background on a linear scale.
- **Connectivity (20).** The profile computes debiased wPLI² and absolute imaginary coherence with average reference and current source density (CSD). The five frequency bands have boundaries at 1, 4, 8, 13, 30 and 40 Hz.
- **Temporal and complexity measures (14).** These include the mean and sample standard deviation of global, left and right PCIst, plus Δ = left mean (SX) − right mean (DX). The procedure uses seed 42 for 100 replicates, each averaging 100 epochs. Both sides use the same intervals and only homologous pairs with two valid electrodes. The global calculation includes midline channels. The baseline sweep is stored separately.
- **Connectivity requirements.** Each recording needs 10 valid 8 s epochs with 4 s margins at each end of the segments and at least one valid channel in each of the six regions of interest (ROIs). If either requirement fails, the profile preserves all 61 keys and marks all 20 connectivity values as missing. The summary records the status `partial` and the reason in `diagnostics.connectivity.qc`. Spectral and temporal measures remain available wherever they can be estimated.
- **Missing peaks.** A band without a detected peak has three missing values. The outputs use `null` in JSON, empty cells in CSV and `NaN` in dataframes.

The ordered keys and reference versions are in `rest/rest61_protocol.json`. The pipeline checks numerical dependencies and the PCIst code version before extraction. Use the same environment and restart the kernel after module updates. Changes to the signal, ICA component selection, excluded channels or annotations can affect results. Starting again from ASCII with different review decisions may yield different values for the same participant.

## Outputs

`5.Extra/FE` contains two identical copies of the summary, the 61-feature CSV, the channel-level fit CSV, the configuration, spectral arrays in NPZ format and detailed PCIst results. The processing folder contains the summary figures, side panel and provenance records. Quality-control plots generated before feature extraction retain their own settings.

The pandas and JSON files in `DECODING` have two main keys, `preprocessing_features` and `extracted_neural_features`. The technical fields are excluded from the predictors. The aggregate report files capture the cohort at the time of the analysis. Recalculating one participant leaves these files intact.
