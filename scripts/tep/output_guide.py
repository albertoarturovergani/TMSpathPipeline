"""One short, portable file guide per TEP session."""

from pathlib import Path
import warnings


_TITLE = "TEP output guide"
_GUIDE = {
    "1.basic": (
        "*_events_scalplayout.png shows the electrode positions.",
        "*_trigger_check.csv and .png show trigger timing per trial and the EEG alignment check.",
        "1.psd* to 4.psd* compare spectra before and after pulse removal, band-pass and notch filtering.",
        "PSD_epochs, tep_epochs and topo_epochs show spectra, mean responses and scalp maps.",
    ),
    "2.trials": (
        "preDetrend/ and postDetrend/ contain *_tepVar_* plots of trial variability per channel.",
    ),
    "3.detrend": (
        "offsetTimes_df and histogram_toffsetmax describe the fitted offsets.",
        "Zslope*, histo_Zslope*, mean_Zslope* and outlier_Zslope* show slopes and outliers by window.",
        "tabStatDetrend* summarizes fits. PSD, tep, topo and examples/ show the correction.",
    ),
    "4.postICA": (
        "Each timestamp identifies one run. components/ contains individual ICA reports.",
        "*_eigenvalueDist and *_AUTO_* show the initial screening. *_FINAL_* and",
        "*_ICA_selection_summary.json record the retained and rejected components.",
        "PSD_final, tep_final*, topo_final and *_butterfly* show final spectra and responses.",
        "*_scalpmaptime* and GIFs show how scalp activity evolves over time.",
    ),
    "5.Extra": (
        "FE/*_features_summary.csv and .json collect the extracted features.",
        "FE/StandardFeatures/ holds *_FE_scalarMetrics tables and plots, plus *_FE_STEP plots.",
        "FE/PCIst/ holds the score (*_summary.json), component contributions, matrices (*_full.npz),",
        "plots and any baseline sweep. FE/NaturalFrequency/ holds time-frequency maps and spectra.",
        "FE/Fingerprint/ holds optional response profiles.",
    ),
    "6.FOOOF": (
        "Each processing stage has per-channel spectral fits (chan_*), summary_plots_hbar.png and CSV/PKL tables.",
    ),
    "7.pkls": (
        "*_raw.pkl is the filtered recording. *_epochs.pkl and *_detrendedEpochs.pkl are epoch sets.",
        "Timestamped *_ica_model.pkl and *_ICA_corrected_raw.pkl store the model and corrected epochs.",
        "*_postICA_final.pkl holds the latest final EEG epochs. Timestamped *_final.pkl keeps each run.",
    ),
}


def write_output_guide(experiment_dir):
    """Refresh counts only for this run, preserving any unrelated user-written info.txt."""
    root = Path(experiment_dir)
    target = root / "info.txt"
    if target.exists():
        with target.open("rb") as f:
            if f.readline(128).rstrip() != _TITLE.encode():
                warnings.warn(f"Kept existing {target}. No output guide was written.", stacklevel=2)
                return None
    lines = [
        _TITLE,
        "Counts include subfolders. * stands for a variable part of the name.",
        "Only enabled steps produce files. Counts refresh when you save the results.",
        "",
        "Session folder",
        "  *_pars.json contains settings, event and ICA decisions, file paths and integrity hashes.",
        "  *_TEP_final_summary.png shows the mean TEP and scalp maps at selected peaks.",
    ]
    for name, descriptions in _GUIDE.items():
        folder = root / name
        count = sum(p.is_file() for p in folder.rglob("*"))
        suffix = "file" if count == 1 else "files"
        lines.extend(["", f"{name}/  ({count} {suffix})"])
        lines.extend("  " + text for text in descriptions)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return target
