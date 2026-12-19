"""QC checks and PCIst exports from the selected REST publisher."""
from __future__ import annotations
from typing import Any,Mapping
import io,csv,json,math,numbers,statistics

def _json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def _csv_text(fields: list[str], rows: list[dict]) -> str:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: json.dumps(value, ensure_ascii=False, allow_nan=False)
                         if isinstance(value, (dict, list, tuple)) else value
                         for key, value in row.items()})
    return buffer.getvalue()


def _nonempty_reason(value: Any) -> bool:
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, Mapping):
        return any(_nonempty_reason(v) for v in value.values())
    if isinstance(value, (tuple, list)):
        return any(_nonempty_reason(v) for v in value)
    return False


def _missing_reason(result: Mapping, metric: str) -> Any:
    family = ("connectivity" if metric.startswith(("conn|", "mne_directed|")) else
              "temporal" if metric.startswith(("rest_pcist|", "temporal|", "lz|")) else "spectral")
    diag = result.get("diagnostics", {}).get(family, {})
    direct = diag.get("missing_reasons", {}).get(metric)
    if _nonempty_reason(direct):
        return direct
    if family == "temporal":
        if metric.startswith("rest_pcist|"):
            group = "rest_pcist"
        elif metric.startswith("lz|"):
            group = "lz"
        else:
            tail = metric.split("|", 1)[-1]
            group = next((name for name in ("hjorth", "permutation_entropy", "sample_entropy",
                                           "acf_decay", "rms_variability") if tail.startswith(name)), None)
            if tail.startswith("rms_"):
                group = "rms_variability"
        entry = diag.get("groups", {}).get(group, {})
        for value in (entry.get("missing_reasons"), entry.get("reason"),
                      diag.get("errors", {}).get(group)):
            if _nonempty_reason(value):
                return value
    for value in (diag.get("reason"), diag.get("errors")):
        if _nonempty_reason(value):
            return value
    return None


def validate_result(result: Mapping, *, expected_feature_count: int = 61,
                    expected_metric_keys=None, expected_pcist_replicates: int = 100,
                    expected_pcist_trials: int = 100) -> dict:
    """Check schema and missing-value explanations; never require all finite fits."""
    if not isinstance(result, Mapping) or not isinstance(result.get("metrics"), Mapping):
        raise ValueError("A selected REST result with a metrics dictionary is required")
    if isinstance(expected_feature_count, bool) or not isinstance(expected_feature_count, int) or expected_feature_count < 1:
        raise ValueError("expected_feature_count must be a positive integer")
    if result.get("analysis_type") != "REST_selected_physiological_features":
        raise ValueError("Only the selected REST result schema can be published")
    if not str(result.get("method_version", "")).startswith("rest-selected-"):
        raise ValueError("Selected REST method_version is missing")
    if result.get("status") not in ("completed", "partial", "failed"):
        raise ValueError("A completed, partial or failed extraction result is required")
    metrics = result["metrics"]
    if len(metrics) != expected_feature_count or result.get("n_features") != len(metrics):
        raise ValueError(f"Expected {expected_feature_count} metric keys, got {len(metrics)}")
    if expected_metric_keys is not None and set(metrics) != set(expected_metric_keys):
        raise ValueError("Metric keys differ from the requested canonical panel")
    if {"rest_pcist|median", "rest_pcist|iqr"} & set(metrics):
        raise ValueError("Obsolete REST-PCIst primary median/IQR keys are not publishable")
    missing, available = {}, 0
    for key, value in metrics.items():
        if not isinstance(key, str) or not key:
            raise ValueError("Metric keys must be nonempty strings")
        if value is None:
            reason = _missing_reason(result, key)
            if reason is None:
                raise ValueError(f"Missing metric has no diagnostic reason: {key}")
            missing[key] = reason
        elif isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value):
            raise ValueError(f"Metric must be finite numeric or None with a reason: {key}")
        else:
            available += 1
    if result.get("n_available") != available:
        raise ValueError("n_available does not match the actual metric values")
    if set(result.get("missing_features", [])) != set(missing):
        raise ValueError("missing_features does not match the actual missing metric keys")
    # The runner refuses incomplete replica batches. Recheck that publication
    # cannot accidentally promote a checkpoint containing only a subset.
    if "rest_pcist|mean" in metrics:
        pcist = result.get("diagnostics", {}).get("temporal", {}).get("groups", {}).get("rest_pcist", {})
        expected = pcist.get("n_replicates_requested")
        if not isinstance(expected_pcist_replicates, int) or isinstance(expected_pcist_replicates, bool) or expected_pcist_replicates < 2:
            raise ValueError("expected_pcist_replicates must be an integer >=2")
        if not isinstance(expected_pcist_trials, int) or isinstance(expected_pcist_trials, bool) or expected_pcist_trials < 1:
            raise ValueError("expected_pcist_trials must be a positive integer")
        temporal_options = result.get("configuration", {}).get("options", {}).get("temporal", {})
        if temporal_options.get("pcist_replicates", 100) != expected_pcist_replicates or temporal_options.get("pcist_windows", 100) != expected_pcist_trials:
            raise ValueError("Requested PCIst options do not match the publication requirements")
        if expected != expected_pcist_replicates or pcist.get("n_valid_replicates") != expected:
            raise ValueError("REST-PCIst replicas are incomplete; publication is refused")
        records = pcist.get("replicates", [])
        n_trials = pcist.get("n_trials_per_average")
        if len(records) != expected or n_trials != expected_pcist_trials:
            raise ValueError("REST-PCIst replica/trial metadata are inconsistent")
        for row in records:
            if row.get("status") != "ok" or any(row.get(key) != n_trials for key in
                    ("n_trials_requested", "n_trials_selected", "n_trials_used")):
                raise ValueError("A REST-PCIst mean lacks all requested valid trials")
            if len(row.get("windows", [])) != n_trials:
                raise ValueError("REST-PCIst trial-window provenance is incomplete")
            if isinstance(row.get("value"), bool) or not isinstance(row.get("value"), numbers.Real) or not math.isfinite(row["value"]):
                raise ValueError("REST-PCIst replica value is not finite")
        values = [float(row["value"]) for row in records]
        for key, expected_value in (("rest_pcist|mean", statistics.mean(values)),
                                    ("rest_pcist|std", statistics.stdev(values))):
            if metrics.get(key) is None or not math.isclose(metrics[key], expected_value, rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError(f"REST-PCIst aggregate differs from its replicas: {key}")
        if pcist.get("std_ddof") != 1:
            raise ValueError("REST-PCIst standard deviation must declare ddof=1")
        sweep = pcist.get("baseline_sweep", {})
        if sweep.get("parameters", {}).get("enabled") and sweep.get("n_complete_replicates") != expected:
            raise ValueError("REST-PCIst baseline sweeps are incomplete; publication is refused")
        if sweep.get("parameters", {}).get("enabled"):
            n_baselines = sweep.get("n_expected_baselines_per_replica")
            if not isinstance(n_baselines, int) or n_baselines < 1:
                raise ValueError("Expected PCIst baseline-window count is missing")
            for row in records:
                detail = row.get("baseline_sweep") or {}
                windows = detail.get("windows", [])
                if detail.get("status") != "ok" or detail.get("n_error") != 0 or detail.get("n_valid") != n_baselines or len(windows) != n_baselines:
                    raise ValueError("Per-replica PCIst baseline-sweep provenance is incomplete")
                if any(window.get("status") != "ok" or isinstance(window.get("value"), bool) or
                       not isinstance(window.get("value"), numbers.Real) or not math.isfinite(window["value"]) for window in windows):
                    raise ValueError("PCIst sweep contains a failed or nonfinite baseline result")
    _json_text(result)  # Reject non-JSON data and NaN/Inf anywhere in diagnostics.
    return {"n_features": len(metrics), "n_available": available,
            "n_missing": len(missing), "missing_reasons": missing}


def _pcist_tables(group: Mapping) -> tuple[list[dict], list[dict], list[dict]]:
    replicas, sweeps, trials = [], [], []
    for row in group.get("replicates", []):
        sweep = row.get("baseline_sweep") or {}
        record = {key: row.get(key) for key in (
            "replica_id", "seed", "n_trials_requested", "n_trials_selected", "n_trials_used",
            "status", "value", "n_dims", "n_before_snr", "dnst", "mean_flat_after_centering", "error", "reason")}
        record.update({"baseline_sweep_" + key: sweep.get(key)
                       for key in ("status", "median", "mean", "std", "iqr", "n_valid", "n_error")})
        replicas.append(record)
        for index, window in enumerate(sweep.get("windows", []), 1):
            bounds = window.get("baseline_window_ms") or [None, None]
            sweeps.append(dict(replica_id=row.get("replica_id"), baseline_index=index,
                baseline_start_ms=bounds[0], baseline_end_ms=bounds[1],
                **{key: window.get(key) for key in ("value", "n_dims", "n_before_snr", "dnst", "status", "error")}))
        for index, window in enumerate(row.get("windows", []), 1):
            trials.append(dict(window, replica_id=row.get("replica_id"), trial_index=index, replica_seed=row.get("seed")))
    return replicas, sweeps, trials
