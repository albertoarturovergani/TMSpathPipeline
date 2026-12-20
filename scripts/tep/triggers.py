"""Inspect recording annotations and TMS timing before any pipeline filtering."""
import csv
from pathlib import Path
import warnings

import mne
import numpy as np


def select_events(events, event_id, requested=None, default=None):
    """Select an annotation by exact label or numeric MNE code, never by order."""
    counts = {int(k): int(n) for k, n in zip(*np.unique(events[:, 2], return_counts=True))}
    labels = {str(label): int(code) for label, code in event_id.items()}
    print("TEP triggers     code     count    annotation")
    for label, code in sorted(labels.items(), key=lambda pair: pair[1]):
        print(f"             {code:>8}  {counts.get(code, 0):>8}    {label}")
    if not counts:
        raise ValueError("No events in the annotations. Check the recording files and TMS markers.")
    code = requested
    if code is None:
        code = default
        if code is None:
            tms = {c for name, c in labels.items() if name.strip().upper() in ('TEP', 'TMS')}
            if len(tms) == 1:
                code = tms.pop()
            elif len(counts) == 1:
                code = next(iter(counts))
            else:
                raise ValueError("Multiple event codes. Set tep_trigger_code to the numeric code "
                                 "or the TMS label in the table and reload the recording.")
    if isinstance(code, str):
        code = labels.get(code, code)
        if isinstance(code, str) and code.strip().isdecimal():
            code = int(code)
    if isinstance(code, bool) or not isinstance(code, (int, np.integer)) or code not in counts:
        raise ValueError(f"Trigger {code!r} is unavailable. Set tep_trigger_code "
                         f"using the event table {labels}.")
    selected = events[events[:, 2] == code].copy()
    if np.any(np.diff(selected[:, 0]) <= 0):
        raise ValueError("Duplicate or unordered TMS triggers. Check the annotations.")
    if len(selected) < 3:
        warnings.warn(f"Only {len(selected)} events selected. Check tep_trigger_code.")
    print(f"Selected TMS trigger {code} ({len(selected)} events)")
    return selected, dict(code=int(code), count=len(selected), event_id=labels,
                          counts={str(k): v for k, v in counts.items()})


def _check_alignment(raw, samples, folder, subject, code):
    """Describe the sharpest across-channel step near each marker, without realignment."""
    from matplotlib.figure import Figure
    rate = float(raw.info["sfreq"])
    picks = mne.pick_types(raw.info, eeg=True, exclude="bads")
    if len(picks) == 0:
        raise ValueError("No valid EEG channels for trigger inspection.")
    # Keep MNE samples absolute in the CSV, index the Raw instance relative to first_samp.
    width = max(1, round(0.010 * rate))
    times = np.arange(-width, width + 1) * (1000. / rate)
    indices, windows, rows = [], [], []
    for trial, sample in enumerate(samples):
        center = int(sample) - raw.first_samp
        row = [trial, int(sample), center / rate, None, None]
        if center >= width and center + width < raw.n_times:
            x = raw.get_data(picks=picks, start=center-width, stop=center+width+1) * 1e6
            if np.isfinite(x).all():
                step = np.median(np.abs(np.diff(x, axis=1)), axis=0)
                if step.max() > 0:
                    peak = int(np.argmax(step))
                    row[3:] = [float(times[peak+1]), float(step[peak])]
                    # Display only. Remove each channel's pre-pulse offset before pooling.
                    windows.append(x - np.median(x[:, :max(1, width//2)], axis=1, keepdims=True))
                    indices.append(trial)
        rows.append(row)
    folder.mkdir(parents=True, exist_ok=True)
    csv_path = folder / f"{subject}_trigger_check.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["event_index", "sample", "time_s", "max_step_latency_ms", "median_abs_step_uV"])
        writer.writerows(rows)
    delays = np.array([rows[i][3] for i in indices], dtype=float)
    out = dict(csv=csv_path.name, valid_windows=len(indices), window_ms=[float(times[0]), float(times[-1])],
               median_step_latency_ms=float(np.median(delays)) if delays.size else None)
    if len(indices) != len(samples):
        warnings.warn(f"Valid trigger windows {len(indices)}/{len(samples)}. "
                      "Check the recording edges, non-finite data and flat signals.")
    if not indices:
        return out
    # Plot actual signed, unfiltered traces for one channel and all valid trials.
    data = np.stack(windows)
    channel = int(np.argmax(np.median(np.ptp(data, axis=2), axis=0)))
    name = raw.ch_names[picks[channel]]
    lo, med, hi = np.percentile(data[:, channel, :], [25, 50, 75], axis=0)
    # A standalone figure is never registered with the notebook or Qt backend.
    fig = Figure(figsize=(10, 6), layout="constrained")
    axes = fig.subplots(2, 1)
    try:
        ax, scatter = axes
        ax.set_title(f"Unfiltered EEG at {name}  |  code {code}  |  {len(indices)}/{len(samples)} events",
                     loc="left")
        ax.fill_between(times, lo, hi, color="#a6cfe7", alpha=.55, label="Interquartile range")
        ax.plot(times, med, lw=2, color="#105d88", label="Median across trials")
        ax.axvline(0, color="#c3542d", ls="--", label="Selected trigger")
        ax.set(xlabel="Time from trigger (ms)", ylabel="EEG (µV, offset removed)")
        ax.legend(loc="best", fontsize=9)
        scatter.scatter(indices, delays, color="#105d88", s=14)
        scatter.axhline(0, color="#c3542d", ls="--")
        scatter.set(xlabel="Event index", ylabel="Latency (ms)", ylim=(times[0]-.5, times[-1]+.5))
        scatter.set_title("Largest median absolute EEG step across channels per trial", loc="left")
        path = csv_path.with_suffix(".png")
        fig.savefig(path, dpi=145)
        out.update(plot=path.name, plot_channel=name)
    finally:
        fig.clear()
    return out


def _ascii_marker_check(marker, samples, rate):
    """Compare binary MK pulse onsets in acquisition order, without changing TMS events."""
    levels, counts = np.unique(marker, return_counts=True)
    if levels.size != 2 or not np.isfinite(levels).all() or counts[0] == counts[1]:
        return {"status": "no_unambiguous_binary_marker"}
    level = levels[np.argmin(counts)]
    pulse = marker == level
    onsets = np.flatnonzero(pulse & ~np.r_[False, pulse[:-1]])
    result = dict(level=float(level), count=len(onsets))
    if len(onsets) != len(samples):
        warnings.warn(f"Different counts for MK markers ({len(onsets)}) and TMS triggers ({len(samples)}).")
        return dict(result, status="count_mismatch")
    delta = onsets - samples
    result.update(status="paired", median_offset_samples=float(np.median(delta)),
                  max_abs_offset_samples=int(np.max(np.abs(delta))),
                  max_abs_offset_ms=float(1000 * np.max(np.abs(delta)) / rate))
    print(f"Maximum offset between MK markers and TMS triggers {result['max_abs_offset_ms']:.3f} ms")
    return result


def inspect_triggers(raw, params, experiment_dir, subject, *, default=None, shift_samples=0, marker=None):
    """Return checked TMS events and store an audit for the continuous recording."""
    all_events, mapping = mne.events_from_annotations(raw, verbose=False)
    events, info = select_events(all_events, mapping, params.get("tep_trigger_code"), default)
    events[:, 0] += shift_samples
    if events[0, 0] < raw.first_samp or events[-1, 0] > raw.last_samp:
        raise ValueError("TMS trigger outside the recording after the timing adjustment.")
    info["shift_samples"] = int(shift_samples)
    info["alignment"] = _check_alignment(raw, events[:, 0], Path(experiment_dir) / "1.basic",
                                          subject, info["code"])
    if marker is not None:
        info["ascii_mk"] = _ascii_marker_check(marker, events[:, 0] - raw.first_samp, raw.info["sfreq"])
    params["tep_trigger_check"] = info
    if params.get("tep_show_trigger_browser", False):
        shown = all_events.copy()
        shown[shown[:, 2] == info["code"], 0] += shift_samples
        start = (events[0, 0] - raw.first_samp) / float(raw.info["sfreq"])
        raw.copy().plot(events=shown, event_id=mapping, start=max(0., start-1.),
                        duration=20., n_channels=min(20, len(raw.ch_names)), decim=1,
                        scalings="auto", event_color={info["code"]: "#c3542d", -1: "#708090"},
                        title=f"Unfiltered EEG | TMS code {info['code']} in orange", block=True)
    return events
