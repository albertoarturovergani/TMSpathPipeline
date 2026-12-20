"""Resume a trusted TEP run without overwriting its original decisions or outputs."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import pickle
import re
import tempfile
import time

from .session_setup import normalize_tep_side


def _identity(params):
    subject = str(params.get("subject") or params.get("subject_id") or "").strip().upper()
    if not subject or subject in (".", "..") or re.search(r'[\\/:*?"<>|\x00-\x1f]', subject):
        raise ValueError("Invalid TEP subject")
    if str(params.get("subject_id", subject)).strip().upper() != subject:
        raise ValueError("Conflicting subject and subject_id")
    side = normalize_tep_side(params)
    recording = str(params.get("recording_name", subject + side)).strip().upper()
    if recording != subject + side:
        raise ValueError("The recording name does not match the subject and stimulation side")
    return subject, side


def _read_params(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError("Expected a TEP parameters JSON object")
    return data


def record_restart(json_data, pkl_path):
    """Bind the saved epochs to the pre-ICA JSON before running any ICA steps."""
    pkl_path = Path(pkl_path)
    subject, side = _identity(json_data)
    with pkl_path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    json_data["detrended_checkpoint"] = {
        "filename": pkl_path.name, "sha256": digest, "subject": subject,
        "side": side, "analysis_id": json_data.get("analysis_id"),
    }


def _find_params(pkl, explicit):
    if pkl.parent.name != "7.pkls" or not pkl.name.endswith("_detrendedEpochs.pkl"):
        raise ValueError("Select 7.pkls/<subject>_detrendedEpochs.pkl")
    root = pkl.parent.parent
    if explicit is None:
        candidates = [p for p in root.glob("*_pars*.json") if p.is_file()]
        if not candidates:
            raise FileNotFoundError(f"No parameters JSON in {root}")
        if len(candidates) != 1:
            raise ValueError("Multiple parameters JSON files. Select params_path explicitly.")
        explicit = candidates[0]
    params = Path(explicit).expanduser().resolve(strict=True)
    if params.parent != root or params.suffix.lower() != ".json":
        raise ValueError("The JSON must belong to the same analysis folder as 7.pkls")
    return params


def _verified_epochs(pkl, data):
    """Check the file against both checkpoint and legacy hashes before unpickling."""
    subject, side = _identity(data)
    if pkl.name != f"{subject}_detrendedEpochs.pkl":
        raise ValueError("Subject mismatch between JSON and PKL filename")
    expected = []
    checkpoint = data.get("detrended_checkpoint")
    if checkpoint is not None:
        binding = (pkl.name, subject, side, data.get("analysis_id"))
        if tuple(checkpoint.get(k) for k in ("filename", "subject", "side", "analysis_id")) != binding:
            raise ValueError("The checkpoint is for another session, subject or stimulation side")
        expected.append(checkpoint.get("sha256"))

    # Historical exports use native Windows or POSIX separators in relative keys.
    for name, info in data.get("pkl_hashes", {}).items():
        if name.replace("\\", "/") == "7.pkls/" + pkl.name:
            expected.append(info.get("sha256"))
    if not expected:
        raise ValueError("No matching SHA-256 in the JSON. Select the corresponding verified export.")
    with pkl.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if any(value != actual for value in expected):
            raise ValueError("SHA-256 mismatch between detrended epochs and parameters")
        stream.seek(0)
        epochs = pickle.load(stream)  # Only for trusted local pipeline artifacts.

    from mne import BaseEpochs

    if not isinstance(epochs, BaseEpochs) or not epochs.preload or not len(epochs):
        raise ValueError("Expected preloaded, nonempty MNE epochs")
    if data.get("epochs_final_ch_names", epochs.ch_names) != epochs.ch_names:
        raise ValueError("Channel order differs from the original analysis")
    if data.get("do_prepare_epochs", True) and "r_sfreq" in data:
        if float(data["r_sfreq"]) != float(epochs.info["sfreq"]):
            raise ValueError("Resampled frequency differs from the recorded value")
    if data.get("trials_wise", True) and len(epochs) != data.get("epochs_final_trials", len(epochs)):
        raise ValueError("Trial count differs from the original analysis")
    if set(data.get("bad_trials", [])) & set(epochs.selection):
        raise ValueError("A rejected trial appears in the saved epochs")
    if "epochs_final_trial_ids" in data:
        ids = data["epochs_final_trial_ids"]
        expected_ids = ids if data.get("trials_wise", True) else ids[:1]
        if expected_ids != epochs.selection.tolist():
            raise ValueError("Epoch selection differs from the original analysis")
    if "retained_trial_ids" in data:
        selected = set(epochs.selection)
        retained = [i for i in data["retained_trial_ids"] if i in selected]
        if retained != epochs.selection.tolist():
            raise ValueError("Event IDs differ from the saved decisions")
    if "bad_channels" in data and set(data["bad_channels"]) != set(epochs.info["bads"]):
        raise ValueError("Bad channels differ from the saved epochs")
    return epochs, subject, side, actual


# Discard results from the source ICA run, retaining the requested feature settings.
_OUTPUT_PREFIXES = (
    "postICA_", "final_", "finalization_", "feature_", "feat_", "feats_",
    "standard_features_", "TEP_final_", "TEP_natural_frequency_", "TEP_fingerprint_",
    "PCIst", "pkl_", "saveLoadTestFinal_", "pipeline_",
)
_OUTPUT_KEYS = {
    "cn_final", "mneEpochArrayFinal", "gif_final_butterfly_topomap",
    "channels_interpolated_after_ica", "channel_interpolation_timing", "reference_after_ica",
    "TEP_edf_filter_metadata",
    "detrended_checkpoint", "batch_provenance", "expected_event_samples", "expected_event_codes",
}


def load_restart(pkl_path, params_path=None, *, output_parent=None):
    """Load *trusted* local epochs and start a fresh run next to the source analysis.

    Never open a third-party pickle. Matching a checksum verifies pairing only.
    An explicit output_parent follows the notebook's mainDir/<subject> convention.
    """
    pkl = Path(pkl_path).expanduser().resolve(strict=True)
    params = _find_params(pkl, params_path)
    saved = _read_params(params)
    epochs, subject, side, digest = _verified_epochs(pkl, saved)
    from .tmspath_utils import directorySetup

    current = {
        k: v for k, v in saved.items()
        if k not in _OUTPUT_KEYS and not k.startswith(_OUTPUT_PREFIXES)
        and (not k.startswith("ICA_") or k == "ICA_seed")
    }
    current.setdefault("do_features_extraction", current.get("do_standard_features", True))
    current.setdefault("do_fooof_features", False)
    current.setdefault("do_ica", True)
    from common.eeg_filters import sync_ascii_filter_info
    sync_ascii_filter_info(epochs, current)
    source = params.parent
    parent = source.parent if output_parent is None else Path(output_parent).expanduser().resolve() / subject
    if parent.is_relative_to(source):
        raise ValueError("Choose an output folder outside the source analysis")
    parent.mkdir(exist_ok=True, parents=True)
    stamp = datetime.now().strftime("%Y%m%d%H%M%S")
    dest = Path(tempfile.mkdtemp(prefix=f"{stamp}_{subject}{side}_restart_", dir=parent))
    current.update(
        date=stamp, start_time=time.time(), subject=subject, subject_id=subject,
        hemispheric_stimulation=side, emispheric_stimulation=side,
        experiment_dir=str(dest), output_directory=str(dest), analysis_id=dest.name,
        mainDir=str(parent.parent if parent.name.upper() == subject else parent),
        restart_source={"analysis_id": saved.get("analysis_id"), "params": str(params),
                        "epochs": str(pkl), "sha256": digest},
    )
    current, experiment_dir, sub = directorySetup(current)
    return epochs, current, Path(experiment_dir), sub


def reuse_rejections(json_data, params_path):
    """Restore rejection decisions after loading the recording, before computeBasicSteps."""
    path = Path(params_path).expanduser().resolve(strict=True)
    saved = _read_params(path)
    if _identity(saved) != _identity(json_data):
        raise ValueError("Subject or stimulation side differs from the saved decisions")
    for key in ("sourceData", "dataType", "sfreq", "intertrial_n_trials", "intertrial_times_s", "ch_names"):
        if key in saved and key in json_data and saved[key] != json_data[key]:
            raise ValueError(f"{key} differs from the saved session")
    # Staged copies may have moved. Preserve the recording name across platforms.
    if saved.get("input_file_stem") and json_data.get("input_file_stem"):
        names = [str(d["input_file_stem"]).replace("\\", "/").split("/")[-1] for d in (saved, json_data)]
        if names[0] != names[1]:
            raise ValueError("The input recording differs from the saved session")
    trials = saved.get("bad_trials")
    channels = saved.get("bad_channels")
    if not isinstance(trials, list) or not all(type(i) is int and i >= 0 for i in trials):
        raise ValueError("Expected zero-based bad_trials in the parameters JSON")
    if not isinstance(channels, list) or not all(isinstance(c, str) and c.strip() for c in channels):
        raise ValueError("Expected a bad_channels list in the parameters JSON")
    if "ch_names" in json_data and not set(channels).issubset(json_data["ch_names"]):
        raise ValueError("Unknown channel in the saved decisions")
    if "intertrial_n_trials" in json_data and any(i >= json_data["intertrial_n_trials"] for i in trials):
        raise ValueError("Invalid trial ID for the loaded recording")
    current = dict(json_data, bad_trials=sorted(set(trials)), bad_channels=sorted(set(channels)),
                   do_chan_trials_selection_automatic=False, reuse_trial_decisions=True,
                   rejection_source_json=str(path))
    for name in ("event_samples", "event_codes"):
        current.pop("expected_" + name, None)
        if "trial_" + name in saved:
            current["expected_" + name] = saved["trial_" + name]
    return current
