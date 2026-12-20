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


_PARTICIPANT_ID = re.compile(r"[A-Z]+[0-9]+", re.I)


def _participant_folder(recording_dir):
    """Keep the participant ID when the selected directory is a visit such as SUB001/1."""
    if recording_dir.name.isdecimal() and _PARTICIPANT_ID.fullmatch(recording_dir.parent.name):
        return recording_dir.parent
    return recording_dir


def _recording_folder(folder, modality):
    """Look one level down only when the participant has no direct recording."""
    if not _PARTICIPANT_ID.fullmatch(folder.name):
        return folder
    entries = list(folder.iterdir())
    visits = [p for p in entries if p.name.isdecimal() and p.is_dir()]
    if not visits:
        return folder
    # Preserve a directly selected recording. Never switch visits to find a missing side.
    if any(p.suffix.lower() in {".edf", ".asc", ".vhdr", ".fif"} and p.is_file()
           for p in entries):
        return folder
    if modality == "rest" and any(p.name.upper() == "REST" and p.is_dir() for p in entries):
        return folder
    if len(visits) > 1:
        names = ", ".join(sorted(p.name for p in visits))
        raise ValueError(f"Multiple sessions for {folder.name} ({names}). "
                         "Select the numbered folder for the required session.")
    return visits[0]


_TEP_STEM = re.compile(r"([A-Z]+[0-9]+)[ _-]*(?:EMISFERO[ _-]*)?(?:SX|DX)", re.I)
_STUDY_ID = re.compile(r"(?:CP|PP|SUB|CV|PA)[0-9]+", re.I)


def _tep_identity(folder, params):
    """Use labelled TEP files for identity. The session resolver checks side and ASCII pairing."""
    participant = _participant_folder(folder)
    if params.get("sourceData") == "SIMS" or params.get("dataType", "ASCII").upper() != "ASCII":
        return participant.name, participant.parent

    ids = {match[1].upper() for p in folder.iterdir()
           if p.suffix.lower() == ".edf" and p.is_file()
           and (match := _TEP_STEM.fullmatch(p.stem))}
    if not ids:  # Keep the existing workflow for site-specific, unlabelled recordings.
        return participant.name, participant.parent
    if len(ids) != 1:
        raise ValueError("TEP recordings from multiple participants. Select a folder for one participant.")
    subject = ids.pop()
    for location in (folder, folder.parent):
        if location.name.upper() == subject:
            return subject, location.parent
        if _STUDY_ID.fullmatch(location.name):
            raise ValueError(f"Participant folder {location.name} and TEP recording {subject} have different IDs.")
    # A standalone recording folder has no participant directory above it.
    return subject, folder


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
            # A recording number in SUB001REST2 belongs to the stem, not the participant ID.
            match = re.fullmatch(r"(.+?)[ _.-]*REST(?:[ _.-]*[0-9]+)?", path.stem, re.IGNORECASE)
            if match and not re.search(r"(?:POST|SHAM|EMISFERO[ _-]*(?:SX|DX))$", match[1], re.I):
                matches.append((path, match[1].upper()))
    if not matches:
        raise FileNotFoundError(f"No participant REST recording (*REST{suffix} or numbered variant) in {folder}.")
    if len(matches) != 1:
        raise ValueError("Multiple REST recordings found. Select a single recording folder or set open_file_gui = False.")
    path, subject_id = matches[0]
    recording_dir = path.parent.parent if path.parent.name.upper() == "REST" else path.parent
    parent = _participant_folder(recording_dir)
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


_START_FILE = Path(__file__).resolve().parents[2] / "data" / "folder_picker_start.txt"


def _start_directory(params):
    """Use a local starting folder for the dialog without changing analysis paths."""
    try:
        preferred = Path(_START_FILE.read_text(encoding="utf-8-sig").strip()).expanduser()
        if preferred.is_absolute() and preferred.is_dir():
            return preferred
    except (OSError, ValueError, RuntimeError):
        # The preference is optional and its drive may be disconnected.
        pass
    start = Path(params.get("mainDir") or ".").expanduser()
    while not start.is_dir() and start != start.parent:
        start = start.parent
    return start.resolve()


def choose_subject_folder(params, *, pick=None):
    """Derive paths from one selection, retaining the configured acquisition type and TEP side."""
    chosen = (pick or _pick_directory)(_start_directory(params))
    if not chosen:
        raise RuntimeError("Folder selection cancelled. No data loaded. Run the parameter cell again.")
    folder = Path(chosen).expanduser().resolve(strict=True)
    if not folder.is_dir():
        raise NotADirectoryError(folder)
    if folder.name.upper() in {"POST", "SHAM"}:
        raise ValueError("Choose the participant folder, not a POST or SHAM session.")
    folder = _recording_folder(folder, params["eeg_type"])
    cfg = dict(params)
    for key in ("experiment_dir", "output_directory", "input_file", "input_file_stem", "ascii_file",
                "analysis_id", "subject_id", "recording_name"):
        cfg.pop(key, None)
    if cfg["eeg_type"] == "tep":
        from tep.session_setup import resolve_tep_session
        if folder.name.upper() == "REST":
            raise ValueError("Choose the participant folder containing the TEP recording.")
        subject, output_parent = _tep_identity(folder, cfg)
        cfg.update(mainDir=str(output_parent), inputDir=str(folder), subject=subject,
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
        recording_dir = path.parent.parent if path.parent.name.upper() == "REST" else path.parent
        for side in ("SX", "DX"):
            key = f"tep_{side.lower()}_file"
            name = re.compile(rf"{re.escape(subject_id)}[ _-]*EMISFERO[ _-]*{side}\.EDF", re.I)
            choices = [p for p in recording_dir.iterdir() if name.fullmatch(p.name) and p.is_file()]
            cfg[key] = str(choices[0]) if len(choices) == 1 else None
            cfg.pop(key + "_resolved", None)
    else:
        raise ValueError("Expected a TEP or REST notebook.")
    return cfg
