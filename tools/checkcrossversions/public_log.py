"""Publishable *local* signal equality summary. No network or Git writes."""
from datetime import datetime
import math
from pathlib import Path
import re


SIDES = ("REST", "SX", "DX")
STAGES = ("raw", "clean", "ica", "final")
DIVIDER = "| --- | --- | --- | --- | --- | --- | --- | --- |"
TITLE = "# Signal hash comparison log"


def _short(digest, length=64):
    if not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{%d}" % length, digest):
        raise ValueError("Invalid source identifier")
    return f"`{digest[:8]}`"


def _cutoff(value):
    if value is None:
        return "off"
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("Invalid high-pass cutoff")
    return f"{value:g}"


def _filters(checks):
    pairs = [checks[side]["highpass"] for side in SIDES]
    if any(len(pair) != 2 for pair in pairs):
        raise ValueError("Expected paired filter settings")
    def describe(values):
        cutoffs = [_cutoff(v) for v in values]
        return cutoffs[0] if len(set(cutoffs)) == 1 else "/".join(cutoffs)
    before, after = (describe(values) for values in zip(*pairs))
    return before if before == after else f"{before} → {after}"


def comparison_row(report):
    """Allow only timestamps, code identifiers, fixed states and numeric settings."""
    when = datetime.fromisoformat(report["timestamp"])
    if when.tzinfo is None:
        raise ValueError("Timestamp must include a time zone")
    mode = {"head": "head", "working": "working", "staged": "staged"}[report["mode"]]
    reference = _short(report["commit"], 40) + " / " + _short(report["base"])
    source = _short(report["head"], 40) if mode == "head" else mode
    candidate = source + " / " + _short(report["candidate"])
    checks = report["checks"]
    counts = []
    total = 0
    for side in SIDES:
        signals = checks[side]["signals"]
        if set(signals) != set(STAGES):
            raise ValueError("Unexpected signal stages")
        matches = [signals[stage]["identical_array"] for stage in STAGES]
        if any(type(value) is not bool for value in matches):
            raise ValueError("Incomplete checksum comparison")
        total += sum(matches)
        label = f"{sum(matches)}/4"
        if not all(matches):
            failed = ", ".join(s for s, ok in zip(STAGES, matches) if not ok)
            label += f" (Δ {failed})"
        counts.append(label)
    result = "Match" if total == 12 else "Different"
    parts = [when.isoformat(sep=" "), reference, candidate, _filters(checks),
             *counts, f"**{total}/12 {result}**"]
    return "| " + " | ".join(parts) + " |"


def append_comparison(repo, report):
    """Append one completed pair. Never replace existing history or copy private text."""
    root = Path(repo).resolve(strict=True)
    path = root / "unitTest" / "README.md"
    if path.resolve(strict=True) != path:
        raise ValueError("Log path must point to a regular repository file")
    row = comparison_row(report)
    with path.open("a+", encoding="utf-8", newline="") as stream:
        stream.seek(0)
        history = stream.read()
        lines = history.splitlines()
        if not lines or lines[0] != TITLE or DIVIDER not in lines:
            raise ValueError("Unexpected signal log format")
        if row in lines:
            return False
        key = row.split(" | ", 1)[0] + " | "
        if any(line.startswith(key) for line in lines):
            raise ValueError("Different entry for this comparison time")
        stream.seek(0, 2)
        stream.write(("" if history.endswith("\n") else "\n") + row + "\n")
    return True
