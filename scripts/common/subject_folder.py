"""Choose a participant directory in a notebook, without loading EEG or writing output."""

from pathlib import Path
import re


def _pick_directory(start):
    # Import Qt only for a user-requested dialog. Reuse an existing notebook application.
    from PyQt5 import QtWidgets
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    return QtWidgets.QFileDialog.getExistingDirectory(
        app.activeWindow(), "Select the participant or recording folder", str(start)
    )


def _rest_recording(folder, params):
    # Accept both the flat study layout and <participant>/REST. Never search POST or SHAM.
    nested = [p for p in folder.iterdir() if p.is_dir() and p.name.upper() == "REST"]
    site, kind = params["sourceData"], params["dataType"]
    suffix = {"ASCII": ".edf", "VHDR": ".vhdr", "FIF": ".fif"}.get(kind)
    if site == "SIMS":
        suffix = ".fif"
    if suffix is None:
        raise ValueError(f"Unsupported REST recording type ({kind}).")
    matches = []
    for location in [folder, *nested]:
        for path in location.iterdir():
            if not path.is_file() or path.suffix.lower() != suffix:
                continue
            match = re.fullmatch(r"(.+?)[ _.-]*REST", path.stem, re.IGNORECASE)
            if match and not re.search(r"(?:POST|SHAM|EMISFERO(?:SX|DX))$", match[1], re.I):
                matches.append((path, match[1].upper()))
    if not matches:
        raise FileNotFoundError(f"No participant REST recording (*REST{suffix}) in {folder}.")
    if len(matches) != 1:
        raise ValueError("Multiple REST recordings found. Select a single recording folder or set open_file_gui = False.")
    path, subject_id = matches[0]
    parent = path.parent.parent if path.parent.name.upper() == "REST" else path.parent
    if re.fullmatch(r"(CP|PP|SUB)\d+", parent.name, re.I) and parent.name.upper() != subject_id:
        raise ValueError("The participant folder and REST recording have different IDs.")
    if suffix == ".vhdr" and not path.with_suffix(".vhdr").is_file():
        raise ValueError("On case-sensitive systems the REST loader requires a .vhdr suffix.")
    if suffix == ".edf":
        partners = [p for p in path.parent.iterdir() if p.is_file()
                    and p.name.casefold() == path.with_suffix(".asc").name.casefold()]
        if not partners:
            raise FileNotFoundError(f"Missing ASCII partner for {path.name}.")
        if len(partners) != 1:
            raise ValueError(f"Multiple ASCII files match {path.name}.")
        if not path.with_suffix(".asc").is_file() or not path.with_suffix(".EDF").is_file():
            raise ValueError("On case-sensitive systems the REST loader requires matching .asc and .EDF suffixes.")
    return path, subject_id


def choose_subject_folder(params, *, pick=None):
    """Derive paths from one selection, retaining the configured acquisition type and TEP side."""
    start = Path(params.get("mainDir") or ".").expanduser()
    while not start.is_dir() and start != start.parent:
        start = start.parent
    chosen = (pick or _pick_directory)(start.resolve())
    if not chosen:
        raise RuntimeError("Folder selection cancelled. No data loaded. Run the parameter cell again.")
    folder = Path(chosen).expanduser().resolve(strict=True)
    if not folder.is_dir():
        raise NotADirectoryError(folder)
    if folder.name.upper() in {"POST", "SHAM"}:
        raise ValueError("Choose the participant folder, not a POST or SHAM session.")
    cfg = dict(params)
    for key in ("experiment_dir", "output_directory", "input_file", "input_file_stem", "ascii_file",
                "analysis_id", "subject_id", "recording_name"):
        cfg.pop(key, None)
    if cfg["eeg_type"] == "tep":
        from tep.session_setup import resolve_tep_session
        if folder.name.upper() == "REST":
            raise ValueError("Choose the participant folder containing the TEP recording.")
        cfg.update(mainDir=str(folder.parent), inputDir=str(folder), subject=folder.name,
                   use_session_dialogs=False)
        try:
            cfg = resolve_tep_session(cfg)
        except ValueError as exc:
            if "Multiple recordings match" in str(exc):
                raise ValueError(f"Set open_file_gui = False, then specify inputDir and input_file. {exc}") from exc
            raise
        print("TEP recording:", cfg["input_file"], "| Side:", cfg["hemispheric_stimulation"])
    elif cfg["eeg_type"] == "rest":
        path, subject_id = _rest_recording(folder, cfg)
        cfg.update(mainDir=str(path.parent), subject=path.stem, subject_id=subject_id,
                   input_file=str(path))
        # The optional legacy trigger control must never use the notebook's example ID.
        participant = path.parent.parent if path.parent.name.upper() == "REST" else path.parent
        for side in ("SX", "DX"):
            key = f"tep_{side.lower()}_file"
            name = f"{subject_id}EMISFERO{side}.EDF"
            choices = [p for p in participant.iterdir() if p.is_file() and p.name.casefold() == name.casefold()]
            cfg[key] = str(choices[0]) if len(choices) == 1 else None
            cfg.pop(key + "_resolved", None)
    else:
        raise ValueError("Expected a TEP or REST notebook.")
    return cfg
