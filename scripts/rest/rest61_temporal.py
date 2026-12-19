"""Temporal and PCIst functions from the validated REST extraction of 14 December 2026."""

def _rest_fe_runs(mask):
    import numpy as np
    edges = np.diff(np.r_[False, np.asarray(mask, dtype=bool), False].astype(int))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def _rest_fe_bad_channels(raw, json_data):
    """Union of active bads and recorded channels actually excluded/interpolated."""
    bad = set(raw.info.get("bads", []))
    fields = ("bad_channels", "ICA_bad_channels_preserved",
              "ICA_bad_channels_excluded_from_fit", "REST_channels_interpolated",
              "channels_interpolated_after_ica", "REST_final_bad_channels")
    for key in fields:
        values = json_data.get(key) or []
        if not isinstance(values, (list, tuple, set)) or any(not isinstance(v, str) for v in values):
            raise TypeError("Historical bad-channel field must contain channel names: " + key)
        bad.update(values)
    return bad


def _rest_fe_good_raw(raw, json_data):
    """Copy EEG channels, excluding bad channels declared in either source."""
    import mne
    if not isinstance(raw, mne.io.BaseRaw):
        raise TypeError("postICA_rest must be an MNE Raw object.")
    picks = mne.pick_types(raw.info, eeg=True, exclude=[])
    result = raw.copy().pick(picks)
    bad = _rest_fe_bad_channels(raw, json_data)
    names = [name for name in result.ch_names if name not in bad]
    if not names:
        raise ValueError("No valid EEG channels remain for REST feature extraction.")
    return result.pick(names).load_data()


def _rest_fe_valid_mask(raw):
    """Keep finite unannotated samples and split at BAD/EDGE discontinuities."""
    import numpy as np
    data = raw.get_data(reject_by_annotation="NaN", verbose=False)
    valid = np.isfinite(data).all(axis=0)
    fs = float(raw.info["sfreq"])
    for annotation in raw.annotations:
        if str(annotation["description"]).upper().startswith(("BAD", "EDGE")):
            onset = float(annotation["onset"]) - raw.first_time
            start = int(round(onset * fs))
            stop = int(round((onset + float(annotation["duration"])) * fs))
            # A zero-duration annotation is a boundary, not a removable interval.
            valid[max(0, start - 1):min(len(valid), max(start + 2, stop))] = False
    return valid


def _rest_fe_json(value):
    import math
    import numpy as np
    from datetime import date, datetime
    from pathlib import Path
    if isinstance(value, dict):
        return {str(k): _rest_fe_json(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, np.ndarray)):
        return [_rest_fe_json(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return value


def _rest_fe_temporal_options(options):
    """Validate the deliberately small public option surface for temporal FE."""
    import math
    import numbers

    defaults = dict(lz_window_seconds=8.0, window_seconds=5.0, min_windows=10,
                    pcist_windows=100, pcist_replicates=100, pcist_seed=42, pcist_max_level=2)
    if options is None:
        options = {}
    if not isinstance(options, dict):
        raise ValueError("temporal options must be a dictionary")
    unknown = set(options) - set(defaults)
    if unknown:
        raise ValueError("Unknown temporal options: " + ", ".join(sorted(map(str, unknown))))
    result = dict(defaults, **options)
    for key, fs in (("lz_window_seconds", 128), ("window_seconds", 256)):
        value = result[key]
        if (isinstance(value, bool) or not isinstance(value, numbers.Real)
                or not math.isfinite(value) or value <= 0
                or value * fs < 16 or abs(value * fs - round(value * fs)) > 1e-8):
            raise ValueError(key + " must be positive, finite, and give >=16 whole samples")
        result[key] = float(value)
    for key in ("min_windows", "pcist_windows", "pcist_replicates", "pcist_seed", "pcist_max_level"):
        value = result[key]
        if isinstance(value, bool) or not isinstance(value, numbers.Integral):
            raise ValueError(key + " must be an integer")
        result[key] = int(value)
    if result["min_windows"] < 1 or result["pcist_windows"] < 1 or result["pcist_replicates"] < 1:
        raise ValueError("min_windows, pcist_windows and pcist_replicates must be >=1")
    if result["pcist_seed"] < 0 or not 0 <= result["pcist_max_level"] <= 8:
        raise ValueError("pcist_seed must be nonnegative and pcist_max_level must be in [0,8]")
    return result


def _rest_fe_temporal_resample_ratio(source_fs, target_fs):
    import math
    from fractions import Fraction

    if not math.isfinite(source_fs) or source_fs <= 0:
        raise ValueError("Invalid source sampling frequency")
    ratio = Fraction(target_fs / source_fs).limit_denominator(1000000)
    if abs(float(ratio) * source_fs - target_fs) > 1e-8:
        raise ValueError("Source sampling frequency cannot be resampled accurately")
    return ratio.numerator, ratio.denominator


def _rest_fe_temporal_window(z, selected):
    """Historical five within-window summaries; compute only requested ones."""
    import numpy as np

    names = {"hjorth": ("temporal|hjorth_mobility_per_s", "temporal|hjorth_complexity"),
             "permutation_entropy": ("temporal|permutation_entropy_m5_delay2",),
             "sample_entropy": ("temporal|sample_entropy_m2_r02",),
             "acf_decay": ("temporal|acf_decay_1e_s",)}
    out = {key: None for group in selected for key in names.get(group, ())}
    z = np.asarray(z, dtype=float)
    z = z - z.mean()
    sd = np.std(z)
    if not np.isfinite(sd) or sd < 1e-20:
        return out
    z = z / sd
    if "hjorth" in selected:
        d = np.diff(z) * 256.0
        dd = np.diff(d) * 256.0
        mobility = np.std(d)
        complexity = (np.std(dd) / np.std(d)) / mobility if mobility > 0 else np.nan
        out["temporal|hjorth_mobility_per_s"] = float(mobility)
        out["temporal|hjorth_complexity"] = float(complexity) if np.isfinite(complexity) else None
    if "permutation_entropy" in selected:
        from antropy import perm_entropy
        value = perm_entropy(z, order=5, delay=2, normalize=True)
        out["temporal|permutation_entropy_m5_delay2"] = float(value) if np.isfinite(value) else None
    if "sample_entropy" in selected:
        from antropy import sample_entropy
        value = sample_entropy(z, order=2, tolerance=.2, metric="chebyshev")
        out["temporal|sample_entropy_m2_r02"] = float(value) if np.isfinite(value) else None
    if "acf_decay" in selected:
        from scipy import signal
        ac = signal.fftconvolve(z, z[::-1], mode="full")[len(z)-1:len(z)+256]
        ac = ac / ac[0]
        crossing = np.flatnonzero(ac <= np.exp(-1))
        if len(crossing):
            j = int(crossing[0])
            value = (j-1 + (ac[j-1]-np.exp(-1)) / (ac[j-1]-ac[j])) / 256.0 if j else 0.0
            out["temporal|acf_decay_1e_s"] = float(value)
    return out


def _rest_fe_pcist_sample_windows(intervals, width, n=100, seed=42, max_level=2, *, sfreq=None):
    """Disjoint-first/dyadic, farthest-first sampling on the final Raw sample grid."""
    import math
    import numbers
    import numpy as np

    if isinstance(sfreq, bool) or not isinstance(sfreq, numbers.Real) or not math.isfinite(sfreq) or sfreq <= 0:
        raise ValueError("Sampler sfreq must be the positive finite final Raw sampling frequency")
    if width < 2 or n < 1 or max_level not in range(9):
        raise ValueError("Invalid PCIst sampler arguments")
    intervals = [(int(a), int(b)) for a, b in intervals]
    if any(a < 0 or b <= a for a, b in intervals):
        raise ValueError("Invalid clean intervals")
    if any(b > c for (_, b), (c, _) in zip(intervals, intervals[1:])):
        raise ValueError("Intervals overlap or are unordered")
    rng = np.random.default_rng(seed)
    anchors, capacity = [], 0
    for rid, (a, b) in enumerate(intervals):
        count = (b-a) // width
        if count:
            capacity += count
            phase = int(rng.integers(0, b-a-count*width+1))
            anchors.append((rid, a, b, a+phase))
    selected, seen = [], set()
    minimum = int(np.ceil(width / (2**max_level)))
    for level in range(max_level+1):
        candidates = []
        offsets = [0] if level == 0 else range(1, 2**level, 2)
        for rid, a, b, anchor in anchors:
            for offset in offsets:
                shift = int(round(width * offset / (2**level)))
                for j in range(-1, (b-a)//width+1):
                    start = anchor + j*width + shift
                    if a <= start and start+width <= b and start not in seen:
                        candidates.append((start, rid, level))
                        seen.add(start)
        if not candidates:
            continue
        candidates = np.array(candidates, dtype=np.int64)
        tie = rng.random(len(candidates))
        available = np.ones(len(candidates), dtype=bool)
        distances = (np.min(abs(candidates[:, 0, None] - np.array([s[0] for s in selected])), axis=1)
                     if selected else np.full(len(candidates), np.inf))
        while len(selected) < n:
            valid = available & (distances >= minimum)
            if not valid.any():
                break
            best_distance = np.max(distances[valid])
            best = np.flatnonzero(valid & (distances == best_distance))
            ix = best[np.argmax(tie[best])]
            row = tuple(int(v) for v in candidates[ix])
            selected.append(row)
            available[ix] = False
            distances = np.minimum(distances, abs(candidates[:, 0] - row[0]))
        if len(selected) >= n:
            break
    rows = [dict(start=s, stop=s+width, run_id=r, level=l, selection_order=i)
            for i, (s, r, l) in enumerate(selected)]
    starts = sorted(r["start"] for r in rows)
    unique, end = 0, -1
    for start in starts:
        unique += max(0, start+width-max(start, end))
        end = max(end, start+width)
    separation = int(min(np.diff(starts))) if len(starts) > 1 else None
    qc = dict(requested=n, selected=len(rows), shortfall=n-len(rows), disjoint_capacity=capacity,
              max_level_allowed=max_level, max_level_used=max((r["level"] for r in rows), default=None),
              minimum_start_separation_samples=separation,
              max_pairwise_overlap_fraction=max(0.0, 1-separation/width) if separation is not None else 0.0,
              sfreq=float(sfreq), unique_samples=unique, unique_seconds=unique/float(sfreq), total_window_samples=len(rows)*width,
              reused_sample_fraction=1-unique/(len(rows)*width) if rows else None)
    return rows, qc


def _rest_fe_pcist_transition_counts(distances, thresholds):
    """Exact threshold-tie semantics of the original PCIst implementation."""
    import numpy as np
    lo = np.sort(np.minimum(distances[:, :-1], distances[:, 1:]).ravel())
    hi = np.sort(np.maximum(distances[:, :-1], distances[:, 1:]).ravel())
    return np.searchsorted(lo, thresholds, side="right") - np.searchsorted(hi, thresholds, side="right")


def _rest_fe_pcist_prepare(raw, json_data):
    """Drop active/historical bads; retain the conditional remaining-channel reference."""
    import mne

    if not isinstance(raw, mne.io.BaseRaw):
        raise TypeError("REST-PCIst requires the final MNE Raw object")
    eeg_names = [raw.ch_names[i] for i in mne.pick_types(raw.info, eeg=True, exclude=[])]
    active = set(raw.info.get("bads", []))
    all_bad = _rest_fe_bad_channels(raw, json_data)
    excluded = [name for name in eeg_names if name in all_bad]
    active_bad = [name for name in eeg_names if name in active]
    prepared = _rest_fe_good_raw(raw, json_data)
    if len(prepared.ch_names) < 2:
        raise ValueError("REST-PCIst requires at least two retained EEG channels")
    if excluded:
        prepared.set_eeg_reference("average", projection=False, verbose=False)
    interpolated = set(json_data.get("REST_channels_interpolated") or []) | set(json_data.get("channels_interpolated_after_ica") or [])
    recorded_reference = json_data.get("REST_final_reference", json_data.get("reference_after_ica"))
    policy = dict(
        channels=list(prepared.ch_names), active_bad_channels_excluded=active_bad,
        excluded_bad_channels=excluded,
        historical_bad_channels_excluded=[name for name in excluded if name not in active],
        historical_bad_channels_retained=[],
        recorded_interpolated_channels_excluded=[name for name in excluded if name in interpolated],
        recorded_interpolated_channels_retained=[],
        channel_policy="Exclude active and recorded historical bad/interpolated EEG channels; no interpolation",
        reference=("Average of remaining EEG channels after bad-channel exclusion" if excluded else
                   "Final Raw reference preserved without additional rereferencing"),
        reference_reapplied=bool(excluded), input_reference_metadata=recorded_reference,
        input_custom_ref_applied=int(raw.info.get("custom_ref_applied", 0)),
        units="V (native MNE EEG values; no amplitude conversion)",
        input_passband_hz=[float(raw.info.get("highpass", 0.)), float(raw.info.get("lowpass", raw.info["sfreq"]/2.))],
        preprocessing="No filtering, interpolation or resampling added by REST-PCIst",
    )
    return prepared, policy


def _rest_fe_pcist_config(json_data, sfreq):
    """Resolve PCIst settings on the final Raw grid, with no analysis resampling."""
    import math
    import numbers
    import numpy as np
    from common.tmspath_pcist import pcist_baseline_windows

    if isinstance(sfreq, bool) or not isinstance(sfreq, numbers.Real) or not math.isfinite(sfreq) or sfreq <= 0:
        raise ValueError("PCIst sfreq must be the positive finite final Raw sampling frequency")
    sfreq = float(sfreq)

    def seconds(key, default):
        value = json_data.get(key, default)
        if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value):
            raise ValueError(key + " must be a finite time in seconds")
        return float(value)

    epoch_start = seconds("epochs_timewindow_min", -.4)
    epoch_end = seconds("epochs_timewindow_max", .4)
    correction_start = seconds("baseline_cor_tmin", -.15)
    correction_end = seconds("baseline_cor_tmax", 0.)
    if not epoch_start < 0 < epoch_end:
        raise ValueError("REST-PCIst epoch bounds must straddle the artificial zero")
    if not epoch_start <= correction_start < correction_end <= epoch_end:
        raise ValueError("REST-PCIst centering interval must be ordered and lie inside the epoch")
    start_sample, end_sample = round(epoch_start*sfreq), round(epoch_end*sfreq)
    times = np.arange(start_sample, end_sample+1, dtype=float)*1000/sfreq
    if len(times) < 2 or not np.any(times == 0):
        raise ValueError("Final sampling frequency cannot represent a PCIst epoch with an artificial zero")

    def scalar(key, default, minimum=None, maximum=None, integer=False):
        value = json_data.get(key, default)
        kind = numbers.Integral if integer else numbers.Real
        if (isinstance(value, bool) or not isinstance(value, kind) or not math.isfinite(value)
                or minimum is not None and value < minimum
                or maximum is not None and value > maximum):
            raise ValueError("Invalid " + key)
        return int(value) if integer else float(value)

    def flag(key, default):
        value = json_data.get(key, default)
        if not isinstance(value, bool):
            raise ValueError(key + " must be a boolean")
        return value

    def interval(key, default):
        value = json_data.get(key, default)
        if not isinstance(value, (tuple, list)) or len(value) != 2:
            raise ValueError(key + " must contain two times in milliseconds")
        if any(isinstance(v, bool) or not isinstance(v, numbers.Real) or not math.isfinite(v) for v in value):
            raise ValueError("Invalid " + key)
        lo, hi = map(float, value)
        if not times[0] <= lo < hi <= times[-1]:
            raise ValueError(key + " must lie inside the REST epoch (%g to %g ms)" % (times[0], times[-1]))
        if np.count_nonzero((times >= lo) & (times < hi)) < 4:
            raise ValueError(key + " contains fewer than four samples")
        return (lo, hi)

    params = dict(
        baseline_window=interval("pcist_baseline_window_ms", (-150., -10.)),
        response_window=interval("pcist_response_window_ms", (10., 300.)),
        min_snr=scalar("pcist_min_snr", 1.1, minimum=0),
        k=scalar("pcist_k", 1.2, minimum=1),
        max_var=scalar("pcist_max_var", 99., minimum=1e-12, maximum=100),
        n_steps=scalar("pcist_n_steps", 100, minimum=2, integer=True),
        embed=flag("pcist_embed", False), avgref=False,
        baseline_corr=flag("pcist_baseline_corr", False),
    )
    if params["baseline_window"][1] > 0 or params["response_window"][0] < 0:
        raise ValueError("REST-PCIst requires baseline before and response after the artificial zero")
    if params["embed"]:
        params["L"] = scalar("pcist_embedding_dimension", 3, minimum=2, integer=True)
        params["tau"] = scalar("pcist_embedding_delay_samples", 4, minimum=1, integer=True)
    sweep = dict(enabled=flag("pcist_baseline_sweep", True),
                 start_ms=scalar("pcist_baseline_sweep_start_ms", -300.),
                 end_ms=scalar("pcist_baseline_sweep_end_ms", -10., maximum=0),
                 step_ms=scalar("pcist_baseline_sweep_step_ms", 50., minimum=1e-12),
                 min_duration_ms=scalar("pcist_baseline_sweep_min_duration_ms", 50., minimum=1e-12))
    sweep["windows"] = pcist_baseline_windows(
        **{key: sweep[key] for key in ("start_ms", "end_ms", "step_ms", "min_duration_ms")},
        available_window_ms=(float(times[0]), float(times[-1])),
    ) if sweep["enabled"] else []
    for lo, hi in sweep["windows"]:
        if np.count_nonzero((times >= lo) & (times < hi)) < 4:
            raise ValueError("PCIst sweep baseline contains fewer than four samples")
    if params["embed"]:
        cut = (params["L"] - 1) * params["tau"]
        for lo, hi in [params["baseline_window"], *sweep["windows"]]:
            cropped_times = times[(times >= lo) & (times < params["response_window"][1])][cut:]
            baseline_count = np.count_nonzero((cropped_times >= lo) & (cropped_times < hi))
            response_count = np.count_nonzero(cropped_times >= params["response_window"][0])
            if min(baseline_count, response_count) < 4:
                raise ValueError("PCIst embedding leaves fewer than four baseline/response samples; "
                                 "reduce embedding dimension/delay or extend the baseline")
    correction_ms = [1000*correction_start, 1000*correction_end]
    correction_mask = (times >= correction_ms[0]) & (times <= correction_ms[1])
    if np.count_nonzero(correction_mask) < 2:
        raise ValueError("PCIst centering interval contains fewer than two samples")
    return dict(method_version="rest-pcist-3.3", parameters=params,
                sfreq=sfreq, times_ms=times.tolist(), window_samples=len(times),
                zero_index=-start_sample, requested_epoch_ms=[1000*epoch_start, 1000*epoch_end],
                actual_epoch_ms=[float(times[0]), float(times[-1])],
                correction_ms=correction_ms, correction_endpoint="inclusive, matching MNE baseline convention",
                correction_samples=int(np.count_nonzero(correction_mask)),
                baseline_sweep=sweep)


def _rest_fe_pcist_calculate(x, config=None):
    """One mean of artificial REST epochs: primary PCIst and baseline sweep.

Center once on the configured inclusive baseline, default [-150, 0] ms, as MNE does. This linear operation
equals averaging epochs centered on the same interval. Each baseline calls the
original library afresh, including its component/SNR selection. The sweep
median is separate. A mean that cancels to zero is a valid zero-complexity input.
    """
    import numpy as np
    from PCIst import pci_st

    if config is None:
        raise ValueError("PCIst requires configuration resolved with the final Raw sampling frequency")
    x = np.asarray(x, dtype=float)
    times = np.asarray(config["times_ms"], dtype=float)
    if x.ndim != 2 or x.shape[1] != len(times) or x.shape[0] < 2:
        raise ValueError("PCIst requires >=2 channels and %d samples on the final Raw grid" % len(times))
    if not np.isfinite(x).all():
        raise ValueError("Invalid PCIst mean: nonfinite input")
    lo, hi = config["correction_ms"]
    x = x - x[:, (times >= lo) & (times <= hi)].mean(axis=1, keepdims=True)
    params = dict(config["parameters"])

    def calculate(baseline_window):
        current = dict(params, baseline_window=tuple(baseline_window))
        # Do not crop to the primary baseline: longer sweep intervals need the full pre.
        # Match the authors' SNR rules: +inf passes, NaN is not selected.
        with np.errstate(divide="ignore", invalid="ignore"):
            result = pci_st.calc_PCIst(x, times, full_return=True, **current)
            n_before_snr = min(len(result["eigenvalues"]),
                               int(pci_st.calc_maxdim(result["eigenvalues"], params["max_var"])))
        value = float(result["PCI"])
        if not np.isfinite(value):
            raise ValueError("Nonfinite PCIst result")
        return dict(value=value, n_dims=int(result["n_dims"]),
                    dnst=[float(v) for v in result["dNST"]],
                    n_before_snr=n_before_snr)

    primary = calculate(params["baseline_window"])
    primary["mean_flat_after_centering"] = bool(not np.any(np.ptp(x, axis=1) > 0))
    sweep_config = config["baseline_sweep"]
    rows = []
    for baseline_window in sweep_config["windows"]:
        row = dict(baseline_window_ms=list(baseline_window))
        try:
            row.update(calculate(baseline_window), status="ok")
        except Exception as error:
            row.update(value=None, n_dims=None, status="error", error=type(error).__name__ + ": " + str(error))
        rows.append(row)
    values = np.asarray([r["value"] for r in rows if r["status"] == "ok"], dtype=float)
    n_error = len(rows) - len(values)
    primary["baseline_sweep"] = dict(
        enabled=sweep_config["enabled"],
        status=("disabled" if not sweep_config["enabled"] else
                "ok" if not n_error else "partial" if len(values) else "failed"),
        windows=rows, n_valid=len(values), n_error=n_error,
        median=float(np.median(values)) if len(values) else None,
        iqr=float(np.subtract(*np.percentile(values, [75, 25]))) if len(values) else None,
        mean=float(np.mean(values)) if len(values) else None,
        std=float(np.std(values, ddof=1)) if len(values) > 1 else (0. if len(values) else None),
    )
    return primary


def _rest_fe_temporal(raw, json_data, selected, options=None, *, on_mean=None):
    """Extract selected temporal families without I/O or changing inputs.

    Returned metrics use the historical flattened keys and None for unavailable
    values. Dependencies are imported only for requested calculations. No model,
    reference population, clinical label, or cached result is consulted.
    """
    import numpy as np

    groups = {"lz": ("lz|mean",),
              "hjorth": ("temporal|hjorth_mobility_per_s", "temporal|hjorth_complexity"),
              "permutation_entropy": ("temporal|permutation_entropy_m5_delay2",),
              "sample_entropy": ("temporal|sample_entropy_m2_r02",),
              "acf_decay": ("temporal|acf_decay_1e_s",),
              "rms_variability": ("temporal|rms_robust_variability",),
              "rest_pcist": ("rest_pcist|mean", "rest_pcist|std")}
    if isinstance(selected, str):
        raise ValueError("selected must be a sequence of temporal selectors")
    try:
        requested = list(selected)
        if not all(isinstance(group, str) for group in requested):
            raise ValueError("Temporal selectors must be strings")
        invalid = set(requested)-set(groups)
    except (TypeError, ValueError):
        raise ValueError("Invalid temporal selectors") from None
    if invalid:
        raise ValueError("Unknown temporal selectors: " + ", ".join(sorted(invalid)))
    requested = list(dict.fromkeys(requested))
    opts = _rest_fe_temporal_options(options)
    metrics = {key: None for group in requested for key in groups[group]}
    diagnostics = dict(status="ok", selected=requested, options=opts, errors={}, warnings=[], groups={})
    if not requested:
        return metrics, diagnostics

    def fail(group, error):
        diagnostics["errors"][group] = type(error).__name__ + ": " + str(error)
        diagnostics["groups"][group] = dict(status="failed", reason=diagnostics["errors"][group])

    if "lz" in requested:
        try:
            from antropy import lziv_complexity
            good = _rest_fe_good_raw(raw, json_data).load_data()
            good.resample(128, n_jobs=1, verbose=False)
            valid = _rest_fe_valid_mask(good)
            data = good.get_data()
            width = round(opts["lz_window_seconds"]*128)
            starts = [s for a, b in _rest_fe_runs(valid) for s in range(a, b-width+1, width)]
            values = [lziv_complexity(v > np.median(v), normalize=True)
                      for s in starts for v in data[:, s:s+width]]
            if values:
                value = float(np.mean(values))
                metrics["lz|mean"] = value if np.isfinite(value) else None
            diagnostics["groups"]["lz"] = dict(
                status="ok" if metrics["lz|mean"] is not None else "unavailable",
                n_windows=len(starts), sfreq=128, window_seconds=opts["lz_window_seconds"],
                overlap=0, channels=list(good.ch_names),
                channel_policy="Exclude bad EEG channels; retain their saved reference",
                binarization="Strictly greater than each window's median", normalized=True,
                aggregation="Mean across windows and good channels",
                resampling="MNE Raw.resample, historical 128-Hz procedure",
                reason="" if values else "No complete valid LZ window")
        except Exception as error:
            fail("lz", error)

    six = [g for g in requested if g not in ("lz", "rest_pcist")]
    if six:
        active = list(six)
        for group in ("permutation_entropy", "sample_entropy"):
            if group in active:
                try:
                    __import__("antropy")
                except ImportError as error:
                    fail(group, error)
                    active.remove(group)
        if active:
            try:
                from scipy import signal
                prepared = _rest_fe_good_raw(raw, json_data)
                drop = [c for c in ("TP9", "TP10", "A1", "A2") if c in prepared.ch_names]
                if drop:
                    prepared.drop_channels(drop)
                bad = sorted(_rest_fe_bad_channels(raw, json_data) & set(raw.ch_names))
                if len(prepared.ch_names) < 2:
                    raise ValueError("Temporal features require at least two retained non-mastoid EEG channels")
                prepared.set_eeg_reference("average", projection=False, verbose=False)
                valid = _rest_fe_valid_mask(prepared)
                source_fs = float(prepared.info["sfreq"])
                up, down = _rest_fe_temporal_resample_ratio(source_fs, 256)
                data = prepared.get_data()
                width = round(opts["window_seconds"]*256)
                windows = []
                for a, b in _rest_fe_runs(valid):
                    if b-a < source_fs:
                        continue
                    z = signal.resample_poly(data[:, a:b], up, down, axis=-1, padtype="line").astype(np.float32)
                    windows.extend(z[:, s:s+width] for s in range(0, z.shape[1]-width+1, width))
                common = dict(n_windows=len(windows), usable_window_seconds=len(windows)*opts["window_seconds"],
                              sfreq=256, window_seconds=opts["window_seconds"], overlap=0,
                              minimum_windows=opts["min_windows"], channels=list(prepared.ch_names),
                              interpolated_channels=[], excluded_bad_channels=bad, excluded_mastoids=drop,
                              reference="Average of retained EEG channels after bad-channel exclusion; no interpolation",
                              aggregation="Median across windows per channel, then median across channels",
                              standardization="Within-window mean removal and population SD normalization; RMS uses original amplitude",
                              input_passband_hz=[float(raw.info.get("highpass", 0)), float(raw.info.get("lowpass", source_fs/2))])
                if len(windows) < opts["min_windows"]:
                    for group in active:
                        diagnostics["groups"][group] = dict(common, status="unavailable", reason="Too few complete valid temporal windows")
                else:
                    windowed = np.stack(windows, axis=1)
                    within = [g for g in active if g != "rms_variability"]
                    records = [[_rest_fe_temporal_window(z, within) for z in ch] for ch in windowed] if within else None
                    for group in within:
                        fractions = {}
                        for key in groups[group]:
                            values = np.array([[r[key] if r[key] is not None else np.nan for r in ch] for ch in records])
                            fractions[key] = float(np.isfinite(values).mean())
                            per_channel = [float(np.median(v[np.isfinite(v)])) for v in values if np.isfinite(v).any()]
                            if per_channel:
                                metrics[key] = float(np.median(per_channel))
                        complete = all(metrics[k] is not None for k in groups[group])
                        diagnostics["groups"][group] = dict(common, status="ok" if complete else "unavailable",
                                                              valid_fraction=fractions)
                        if any(v <= .95 for v in fractions.values()):
                            diagnostics["warnings"].append(group + ": <=95% of channel-window values are finite")
                    if "rms_variability" in active:
                        rms = np.sqrt(np.mean((windowed-windowed.mean(2, keepdims=True))**2, axis=2))
                        med = np.median(rms, axis=1)
                        with np.errstate(divide="ignore", invalid="ignore"):
                            variability = (np.quantile(rms, .75, axis=1)-np.quantile(rms, .25, axis=1))/1.3489795003921634/med
                        if np.isfinite(variability).all():
                            metrics["temporal|rms_robust_variability"] = float(np.median(variability))
                        diagnostics["groups"]["rms_variability"] = dict(common,
                            status="ok" if metrics["temporal|rms_robust_variability"] is not None else "unavailable",
                            definition="Median across channels of IQR(window RMS)/(1.3489795003921634*median(window RMS))",
                            valid_channel_fraction=float(np.isfinite(variability).mean()))
                    if "permutation_entropy" in active:
                        diagnostics["groups"]["permutation_entropy"]["parameters"] = dict(order=5, delay_samples=2, normalize=True)
                    if "sample_entropy" in active:
                        diagnostics["groups"]["sample_entropy"]["parameters"] = dict(order=2, tolerance=.2, metric="chebyshev", units="nats")
                    if "acf_decay" in active:
                        diagnostics["groups"]["acf_decay"]["definition"] = "Biased normalized ACF, first 1/e crossing, linearly interpolated within 1 s; no crossing remains missing"
            except Exception as error:
                for group in active:
                    for key in groups[group]:
                        metrics[key] = None
                    fail(group, error)

    if "rest_pcist" in requested:
        warning = "REST-PCIst on repeated averages of spontaneous epochs is exploratory, without a TMS perturbation; replicas reuse one recording and are not independent observations."
        diagnostics["warnings"].append(warning)
        try:
            from PCIst import pci_st  # Import only when this selector is requested.
            prepared, preparation = _rest_fe_pcist_prepare(raw, json_data)
            source_fs = float(prepared.info["sfreq"])
            pcist_config = _rest_fe_pcist_config(json_data, sfreq=source_fs)
            data, valid = prepared.get_data(), _rest_fe_valid_mask(prepared)
            width = pcist_config["window_samples"]
            zero_index = pcist_config["zero_index"]
            guard = int(np.ceil(.25*source_fs))
            intervals = [(int(a+guard), int(b-guard)) for a, b in _rest_fe_runs(valid)
                         if b-a >= width+2*guard]
            n_trials = opts["pcist_windows"]
            n_replicates = opts["pcist_replicates"]
            seed_sequences = np.random.SeedSequence(opts["pcist_seed"]).spawn(n_replicates)
            records, trial_sets, all_used_windows = [], [], []
            for replica_index, seed_sequence in enumerate(seed_sequences):
                replica_seed = int(seed_sequence.generate_state(1)[0])
                row = dict(replica_id=replica_index+1, seed=replica_seed,
                           spawn_key=list(seed_sequence.spawn_key),
                           n_trials_requested=n_trials, n_trials_selected=0, n_trials_used=0,
                           status="unavailable", value=None, n_dims=None,
                           sampling={}, windows=[], baseline_sweep=None)
                try:
                    windows, qc = _rest_fe_pcist_sample_windows(
                        intervals, width, n=n_trials, seed=replica_seed,
                        max_level=opts["pcist_max_level"], sfreq=source_fs)
                    row.update(n_trials_selected=len(windows), sampling=qc,
                               windows=[dict(window,
                                   source_start_seconds=window["start"]/source_fs,
                                   source_stop_seconds=window["stop"]/source_fs,
                                   artificial_zero_seconds=(window["start"]+zero_index)/source_fs)
                                   for window in windows])
                    if len(windows) != n_trials:
                        row["reason"] = "Exactly %d valid epochs are required for an average; sampler found %d" % (n_trials, len(windows))
                        records.append(row)
                        continue
                    starts = [int(window["start"]) for window in windows]
                    if len(set(starts)) != n_trials:
                        raise ValueError("An averaged replica cannot contain the same epoch more than once")
                    # No epochs x channels x samples stack: one accumulator per replica.
                    average = np.zeros((data.shape[0], width), dtype=np.float64)
                    flat_trials = 0
                    for window in windows:
                        epoch = data[:, window["start"]:window["stop"]]
                        if epoch.shape != average.shape or not np.isfinite(epoch).all():
                            raise ValueError("Sampler returned an incomplete or nonfinite epoch")
                        average += epoch
                        flat_trials += int(not np.any(np.ptp(epoch, axis=1) > 0))
                    average /= n_trials
                    row.update(n_trials_used=n_trials, n_flat_trials=flat_trials)
                    trial_sets.append(tuple(sorted(starts)))
                    all_used_windows.extend((window["start"], window["stop"]) for window in windows)
                    row.update(_rest_fe_pcist_calculate(average, pcist_config), status="ok")
                    if on_mean is not None:
                        on_mean(average, pcist_config, row, preparation)
                except Exception as error:
                    row.update(status="error", value=None, error=type(error).__name__+": "+str(error))
                records.append(row)
            successes = [r for r in records if r["status"] == "ok"]
            values = np.asarray([r["value"] for r in successes], dtype=float)
            errors = sum(r["status"] == "error" for r in records)
            unavailable = sum(r["status"] == "unavailable" for r in records)
            if len(values):
                metrics["rest_pcist|mean"] = float(np.mean(values))
            if len(values) >= 2:
                metrics["rest_pcist|std"] = float(np.std(values, ddof=1))
            sweeps = [r["baseline_sweep"] for r in successes]
            sweep_medians = np.asarray([s["median"] for s in sweeps if s["median"] is not None], dtype=float)
            sweep_errors = sum(s["n_error"] for s in sweeps)
            sweep_enabled = pcist_config["baseline_sweep"]["enabled"]
            complete_sweeps = sum(s["status"] == "ok" for s in sweeps)
            sweep_status = ("disabled" if not sweep_enabled else
                            "ok" if complete_sweeps == n_replicates and len(sweep_medians) >= 2 else
                            "partial" if len(sweep_medians) else "unavailable")
            sweep_summary = dict(
                status=sweep_status, parameters=pcist_config["baseline_sweep"],
                aggregation="arithmetic mean and sample standard deviation (ddof=1) across valid replicas of each averaged replica's median over valid baseline-sweep PCIst values",
                mean=float(np.mean(sweep_medians)) if len(sweep_medians) else None,
                std=float(np.std(sweep_medians, ddof=1)) if len(sweep_medians) >= 2 else None,
                std_ddof=1,
                n_valid_replicates=len(sweep_medians), n_complete_replicates=complete_sweeps,
                n_failed_baselines=sweep_errors,
                n_expected_baselines_per_replica=len(pcist_config["baseline_sweep"]["windows"]),
            )
            if sweep_enabled and len(sweep_medians) < 2:
                sweep_summary["reason"] = (
                    "Sample standard deviation (ddof=1) requires at least two valid replicas; one sweep median is available"
                    if len(sweep_medians) else
                    "No valid replica sweep medians; arithmetic mean and sample standard deviation are unavailable")
            distinct_sets = len(set(trial_sets))
            repeated_sets = len(trial_sets)-distinct_sets
            union_samples, union_end = 0, -1
            for start, stop in sorted(all_used_windows):
                union_samples += max(0, stop-max(start, union_end))
                union_end = max(union_end, stop)
            total_samples = len(all_used_windows)*width
            sampling_summary = dict(
                algorithm="Independent child seeds; disjoint-first/dyadic candidates, farthest-first selection within each replica",
                seed_derivation="numpy.random.SeedSequence(base_seed).spawn(B), one uint32 state per child",
                max_level=opts["pcist_max_level"], n_eligible_segments=len(intervals),
                eligible_intervals_samples=[list(interval) for interval in intervals],
                n_distinct_trial_sets=distinct_sets, n_repeated_trial_sets=repeated_sets,
                n_distinct_epoch_starts=len({start for start, stop in all_used_windows}),
                n_total_epoch_instances=len(all_used_windows),
                unique_source_samples=union_samples, unique_source_seconds=union_samples/source_fs,
                reused_sample_fraction=1-union_samples/total_samples if total_samples else None,
                reuse_between_replicates="Allowed, including repeated complete sets; not independent biological observations",
            )
            state = ("ok" if len(values) == n_replicates and len(values) >= 2 and not sweep_errors else
                     "partial" if len(values) else "unavailable")
            diagnostics["groups"]["rest_pcist"] = dict(
                preparation, status=state, experimental_warning=warning,
                method_version=pcist_config["method_version"],
                analysis_unit="Arithmetic mean of exactly N complete REST epochs per replica",
                sfreq=source_fs, input_sfreq=float(raw.info["sfreq"]), resampled=False,
                window_samples=width, zero_index=zero_index,
                requested_epoch_ms=pcist_config["requested_epoch_ms"], actual_epoch_ms=pcist_config["actual_epoch_ms"],
                guard_seconds=.25, guard_samples=guard, raw_first_time_seconds=float(prepared.first_time),
                seed=opts["pcist_seed"], n_trials_per_average=n_trials,
                n_replicates_requested=n_replicates, n_valid_replicates=len(values),
                n_error_replicates=errors, n_unavailable_replicates=unavailable,
                n_valid=len(values), n_error=errors,
                parameters=dict(tmin_ms=pcist_config["requested_epoch_ms"][0],
                    tmax_ms=pcist_config["requested_epoch_ms"][1],
                    baseline_ms=list(pcist_config["parameters"]["baseline_window"]),
                    response_ms=list(pcist_config["parameters"]["response_window"]),
                    correction_ms=pcist_config["correction_ms"],
                    correction_endpoint=pcist_config["correction_endpoint"],
                    correction_samples=pcist_config["correction_samples"],
                    **pcist_config["parameters"]),
                centering="After averaging, subtract each channel mean on inclusive [%g, %g] ms, equivalent to averaging identically centered epochs" % tuple(pcist_config["correction_ms"]),
                primary_aggregation="Arithmetic mean and sample standard deviation (ddof=1) across valid replicas of PCIst calculated on each N-epoch mean, with the configured fixed baseline",
                std_ddof=1,
                baseline_sweep=sweep_summary, sampling=sampling_summary, replicates=records,
                n_distinct_trial_sets=distinct_sets, n_repeated_trial_sets=repeated_sets,
                zero_fraction=float(np.mean(values == 0)) if len(values) else None,
                no_components_fraction=float(np.mean([r["n_dims"] == 0 for r in successes])) if successes else None,
                flat_mean_fraction=float(np.mean([r.get("mean_flat_after_centering", False) for r in successes])) if successes else None,
            )
            if len(values) < 2:
                diagnostics["groups"]["rest_pcist"]["reason"] = (
                    "Sample standard deviation (ddof=1) requires at least two valid replicas; the arithmetic mean of the one valid replica remains available"
                    if len(values) else
                    "No valid averaged PCIst replicas; arithmetic mean and sample standard deviation are unavailable")
                diagnostics["warnings"].append("REST-PCIst: " + diagnostics["groups"]["rest_pcist"]["reason"])
            if errors:
                diagnostics["errors"]["rest_pcist"] = str(errors) + " averaged PCIst replicas failed; see replica diagnostics"
            if sweep_errors:
                diagnostics["errors"]["rest_pcist_baseline_sweep"] = str(sweep_errors) + " baseline calculations failed; see replica diagnostics"
            if unavailable:
                diagnostics["warnings"].append("REST-PCIst: %d replicas unavailable because they did not contain exactly %d epochs; no partial average was computed" % (unavailable, n_trials))
            if repeated_sets:
                diagnostics["warnings"].append("REST-PCIst: %d repeated complete trial sets across %d sampled replicas; retained without conditioning the sampling distribution" % (repeated_sets, len(trial_sets)))
            if preparation["excluded_bad_channels"]:
                diagnostics["warnings"].append("REST-PCIst: active/historical bad channels excluded and the remaining EEG channels rereferenced to their average")
        except Exception as error:
            fail("rest_pcist", error)
    count = sum(value is not None for value in metrics.values())
    if diagnostics["errors"] or count != len(metrics) or any(v.get("status") == "partial" for v in diagnostics["groups"].values()):
        diagnostics["status"] = "partial" if count else "failed"
    diagnostics["n_available"] = count
    diagnostics["n_requested"] = len(metrics)
    return metrics, diagnostics
