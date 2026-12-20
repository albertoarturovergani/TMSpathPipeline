"""Resolve one TEP recording and its output settings before creating any files."""
from pathlib import Path
import re


_SEEDS = {"SX": ("AF3", "F3", "Fz", "FC1"), "DX": ("Fz", "AF4", "F4", "FC2")}
_ALIASES = {"SX": "SX", "LEFT": "SX", "L": "SX", "SINISTRA": "SX",
            "DX": "DX", "RIGHT": "DX", "R": "DX", "DESTRA": "DX"}
_SIDE_KEYS = ("hemispheric_stimulation", "emispheric_stimulation", "hemisphere", "stimulation_side")


class SessionCancelled(RuntimeError):
    """The reviewer cancelled setup before an output directory was created."""


def normalize_tep_side(params):
    """Read both spellings and historical aliases without silently taking precedence."""
    sides = {}
    for key in _SIDE_KEYS:
        value = params.get(key)
        if value is None or not str(value).strip():
            continue
        token = str(value).strip().upper().replace(" ", "").replace("_", "")
        if token not in _ALIASES:
            raise ValueError(f"{key} must be SX or DX")
        sides[key] = _ALIASES[token]
    if not sides:
        raise ValueError("Set hemispheric_stimulation to SX or DX")
    if len(set(sides.values())) != 1:
        raise ValueError(f"Conflicting stimulation sides {sides}")
    return next(iter(sides.values()))


class _QtDialogs:
    def __init__(self):
        # Keep unattended analysis independent of Qt and reuse a running notebook app.
        from PyQt5 import QtWidgets
        self.qt = QtWidgets
        self.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def directory(self, title, start):
        return self.qt.QFileDialog.getExistingDirectory(None, title, str(start))

    def choice(self, title, items, default=0):
        value, ok = self.qt.QInputDialog.getItem(None, "TEP", title, items, default, False)
        return value if ok else None


def _selected(value):
    if not value:
        raise SessionCancelled("Selection cancelled. No output was created.")
    return value


def _folder(path):
    path = Path(path).expanduser().resolve()
    if not path.is_dir():
        raise NotADirectoryError(path)
    return path


def _subject(name):
    value = str(name or "").strip().upper()
    if value in ("", ".", "..") or re.search(r'[/\\:*?"<>|\x00-\x1f]', value):
        raise ValueError("Provide the participant ID without a path.")
    return value


def _compatible(stem, subject, side):
    # Both historical folder conventions can contain an explicit subject and side.
    label = stem.upper()
    # Catch a known participant code even in a site-specific filename such as
    # SUB002_run-1.vhdr. Other sites may use unrelated acquisition identifiers.
    participant = re.fullmatch(r"([A-Z]+)\d+", subject)
    file_id = re.match(r"([A-Z]+)(\d+)(?=$|[ _.-]|SX|DX|REST|POST|SHAM)", label)
    if participant and file_id:
        prefixes = {participant[1], file_id[1]}
        if (len(prefixes) == 1 or prefixes <= {"CP", "PP", "SUB"}) and file_id[0] != subject:
            return False
    match = re.match(r"(.+?)[ _-]*EMISFERO[ _-]*(SX|DX)", label)
    if match:
        if match.groups() != (subject, side):
            return False
        label = label[match.end():]
    else:
        label = label.removeprefix(subject)
    if re.search(r"(?:^|[ _.-])(REST|POST|SHAM)(?:$|[ _.-])", label):
        return False
    tokens = re.findall(r"(?:^|[ _.-])(SX|DX|LEFT|RIGHT)(?=$|[ _.-])", label)
    return all(_ALIASES[token] == side for token in tokens)


def _recording(folder, kind, subject, side, requested, dialogs):
    """Return actual paths, retaining suffix case and dots in recording stems."""
    extensions = {"ASCII": ".edf", "VHDR": ".vhdr", "FIF": ".fif"}
    suffix = extensions[kind]
    files = [p for p in folder.iterdir() if p.is_file()]
    candidates = sorted((p for p in files if p.suffix.lower() == suffix and
                         _compatible(p.stem, subject, side)), key=lambda p: p.name.casefold())
    if requested:
        selected = (folder / requested).resolve()
        if selected.parent != folder or not selected.is_file():
            raise FileNotFoundError(f"input_file was not found in inputDir ({selected})")
        if kind == "ASCII" and selected.suffix.lower() == ".asc":
            candidates = [p for p in candidates if p.stem.casefold() == selected.stem.casefold()]
        else:
            candidates = [p for p in candidates if p == selected]
        if not candidates:
            raise ValueError(f"input_file is incompatible with {subject}, {side}, {kind} ({selected})")
    if not candidates:
        raise FileNotFoundError(f"No {suffix} file for {subject} {side} in {folder}")
    if len(candidates) > 1:
        names = [p.name for p in candidates]
        if dialogs is None:
            raise ValueError(f"Multiple recordings match. Choose input_file from {names}")
        name = _selected(dialogs.choice("Select a recording", names))
        primary = candidates[names.index(name)]
    else:
        primary = candidates[0]
    ascii_path = None
    if kind == "ASCII":
        matches = [p for p in files if p.suffix.lower() == ".asc"
                   and p.stem.casefold() == primary.stem.casefold()]
        if not matches:
            raise FileNotFoundError(f"Missing ASCII file for {primary}")
        if len(matches) != 1:
            raise ValueError(f"Multiple ASCII files match {primary}")
        ascii_path = matches[0]
    return primary, ascii_path


def resolve_tep_session(params, *, dialogs=None):
    """Return a fresh setup dictionary. No data are loaded or written here.

    Set use_session_dialogs=True for interactive setup. Otherwise inputDir is
    the session folder (legacy default mainDir/subject, or mainDir for SIMS).
    Set input_file to the filename or absolute path for ambiguous recordings.
    mainDir is the output parent. experiment_dir can override the exact output.
    """
    cfg = dict(params)
    site = str(cfg.get("sourceData", "MAYER")).strip()
    kind = str(cfg.get("dataType", "ASCII")).upper()
    if site == "SIMS":
        kind = "FIF"
    elif not ((site == "MAYER" and kind == "ASCII") or
              ("UNIMI" in site and kind in ("ASCII", "VHDR")) or
              ("Chalfont" in site and kind == "VHDR")):
        raise ValueError(f"Unsupported sourceData/dataType combination ({site}/{kind})")

    interactive = cfg.get("use_session_dialogs", False)
    if type(interactive) is not bool:
        raise ValueError("use_session_dialogs must be True or False")
    main_dir = Path(cfg.get("mainDir") or ".").expanduser().resolve()
    if interactive:
        ui = dialogs if dialogs is not None else _QtDialogs()
        initial = main_dir if main_dir.is_dir() else Path.home()
        participant = _folder(_selected(ui.directory("Select the participant folder", initial)))
        subject = _subject(participant.name)
        folder = _folder(_selected(ui.directory("Select the recording folder", participant)))
        main_dir = _folder(_selected(ui.directory("Select the output folder", participant.parent)))
        prior = normalize_tep_side(cfg) if any(cfg.get(k) for k in _SIDE_KEYS) else "SX"
        choice = _selected(ui.choice("Stimulation side", list(_SEEDS), int(prior == "DX")))
        side = normalize_tep_side({"hemispheric_stimulation": choice})
        # A previous session's file and output must not override fresh selections.
        cfg.pop("experiment_dir", None)
        requested = None
    else:
        ui = None
        side = normalize_tep_side(cfg)
        subject = _subject(cfg.get("subject"))
        if not cfg.get("mainDir"):
            raise ValueError("Set mainDir to the output parent folder.")
        if main_dir.exists() and not main_dir.is_dir():
            raise NotADirectoryError(main_dir)
        requested = Path(cfg["input_file"]).expanduser() if cfg.get("input_file") else None
        default = main_dir / str(cfg["subject"]).strip()
        if site == "SIMS":
            default = main_dir
            # Legacy SIMS shares one folder among participants. Never infer
            # a different participant just because theirs is the only FIF.
            if not requested and not cfg.get("inputDir"):
                requested = Path(subject + ".fif")
        elif not default.is_dir():
            default = main_dir / subject
        if requested and requested.is_absolute():
            default = requested.parent
        folder = _folder(cfg.get("inputDir") or default)
        if (cfg.get("experiment_dir") and cfg.get("output_directory") and
                Path(cfg["experiment_dir"]).resolve() == Path(cfg["output_directory"]).resolve()):
            cfg.pop("experiment_dir")

    primary, ascii_path = _recording(folder, kind, subject, side, requested, ui)
    for k in ("seedChans_bad", "seedChans_missing", "channels_interpolated_after_ica",
              "output_directory", "analysis_id", "ascii_file"):
        cfg.pop(k, None)
    for key in _SIDE_KEYS:
        if key in cfg:
            cfg[key] = side
    cfg.update(subject=subject, subject_id=subject, sourceData=site, dataType=kind,
               hemispheric_stimulation=side, emispheric_stimulation=side,
               seedChans=list(_SEEDS[side]), seedChans_requested=list(_SEEDS[side]),
               inputDir=str(folder), mainDir=str(main_dir), input_file=str(primary),
               input_file_stem=str(primary.with_suffix("")))
    if ascii_path:
        cfg["ascii_file"] = str(ascii_path)
    return cfg
