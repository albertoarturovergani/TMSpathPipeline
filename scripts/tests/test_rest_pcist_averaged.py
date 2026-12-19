"""Synthetic checks for PCIst of repeated REST pseudotrial averages.

No patient recordings, GUI imports or batch EEG runs. Cheap nonlinear spies test
the 100-trial / 100-replicate contract; small real PCIst calls test native time
grids against the author's library. REST_FEATURE_MODULE can select a staged file.
"""

import ast
from contextlib import redirect_stdout
import copy
import io
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import mne
import numpy as np


MODULE = Path(os.environ.get(
    "REST_FEATURE_MODULE", str(Path(__file__).resolve().parents[1] / "rest" / "tmspath_utils_rest.py")))
sys.path.insert(0, str(MODULE.parents[1]))


def load_api():
    tree = ast.parse(MODULE.read_text(encoding="utf-8-sig"), str(MODULE))
    body = [node for node in tree.body if isinstance(node, ast.FunctionDef)
            and node.name.startswith(("_rest_fe_", "_extract_selected_"))]
    ns = {"__name__": "rest_pcist_averaged_tests", "__file__": str(MODULE)}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(MODULE), "exec"), ns)
    return ns


def recording(seconds=12., fs=512., first_samp=0):
    data = np.random.default_rng(907).normal(0, 1e-6, (4, round(seconds*fs)))
    # A final average reference, with a different scale on each channel.
    data *= np.array([1., 1.5, 2., 2.5])[:, None]
    data -= data.mean(axis=0, keepdims=True)
    return mne.io.RawArray(data, mne.create_info(["F3", "F4", "C3", "C4"], fs, "eeg"),
                           first_samp=first_samp, verbose=False)


def fake_result(value, config):
    enabled = config["baseline_sweep"]["enabled"]
    windows = [dict(baseline_window_ms=list(limits), value=float(value)+i,
                    n_dims=1, n_before_snr=1, status="ok")
               for i, limits in enumerate(config["baseline_sweep"]["windows"])] if enabled else []
    values = [row["value"] for row in windows]
    return dict(value=float(value), n_dims=1, dnst=[float(value)], n_before_snr=1,
                baseline_sweep=dict(enabled=enabled, status="ok" if enabled else "disabled",
                                    windows=windows, n_valid=len(windows), n_error=0,
                                    median=float(np.median(values)) if values else None,
                                    iqr=float(np.subtract(*np.percentile(values, [75, 25]))) if values else None))


class AveragedRestPcistTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.api = load_api()

    def call(self, raw, parameters=None, options=None):
        with redirect_stdout(io.StringIO()):
            return self.api["_rest_fe_temporal"](
                raw, {"pcist_baseline_sweep": False} if parameters is None else parameters,
                ["rest_pcist"], options)

    def run_spy(self, raw, parameters=None, options=None):
        received = []
        def nonlinear(x, config=None):
            received.append(x.copy())
            # Scale only this diagnostic spy, not the data passed by the kernel.
            return fake_result(np.mean((x*1e6)**2), config)
        with patch.dict(self.api, {"_rest_fe_pcist_calculate": nonlinear}):
            result = self.call(raw, parameters, options)
        return result, received

    def test_defaults_are_100_complete_averages_of_100_trials(self):
        raw = recording(seconds=90., fs=128.)
        (metrics, diagnostics), received = self.run_spy(raw)
        group = diagnostics["groups"]["rest_pcist"]
        self.assertEqual(diagnostics["status"], "ok", diagnostics)
        self.assertEqual((group["n_trials_per_average"], group["n_replicates_requested"]), (100, 100))
        self.assertEqual((group["n_valid_replicates"], group["n_error_replicates"],
                          group["n_unavailable_replicates"]), (100, 0, 0))
        self.assertEqual(len(received), 100)
        self.assertEqual(group["seed"], 42)
        for replicate, average in zip(group["replicates"], received):
            self.assertEqual(replicate["n_trials_requested"], 100)
            self.assertEqual(replicate["n_trials_selected"], 100)
            self.assertEqual(replicate["n_trials_used"], 100)
            self.assertEqual(len({w["start"] for w in replicate["windows"]}), 100)
            self.assertEqual(average.shape, (4, group["window_samples"]))
        self.assertEqual(set(metrics), {"rest_pcist|mean", "rest_pcist|std"})
        self.assertEqual(group["method_version"], "rest-pcist-3.2")
        self.assertEqual(group["std_ddof"], 1)
        self.assertEqual(group["baseline_sweep"]["std_ddof"], 1)
        self.assertNotIn("median", group["baseline_sweep"])
        self.assertNotIn("iqr", group["baseline_sweep"])
        self.assertTrue(any("explor" in w.lower() for w in diagnostics["warnings"]))
        json.dumps(diagnostics, allow_nan=False)

    def test_core_receives_arithmetic_mean_before_nonlinear_calculation(self):
        raw = recording(first_samp=207)
        (metrics, diagnostics), received = self.run_spy(
            raw, options={"pcist_windows": 4, "pcist_replicates": 3})
        group = diagnostics["groups"]["rest_pcist"]
        self.assertEqual(len(received), 3)
        nonlinear_means = []
        data = raw.get_data()
        for replicate, average in zip(group["replicates"], received):
            trials = np.stack([data[:, w["start"]:w["stop"]] for w in replicate["windows"]])
            expected = trials.mean(axis=0)
            np.testing.assert_allclose(average, expected, rtol=2e-15, atol=1e-21)
            value = float(np.mean((expected*1e6)**2))
            nonlinear_means.append(value)
            self.assertAlmostEqual(replicate["value"], value, places=13)
            # Mean(square(trial)) is not square(mean(trials)).
            self.assertGreater(float(np.mean((trials*1e6)**2)), 2*value)
            for window in replicate["windows"]:
                self.assertAlmostEqual(window["artificial_zero_seconds"],
                                       (window["start"]+group["zero_index"])/raw.info["sfreq"])
        self.assertAlmostEqual(metrics["rest_pcist|mean"], np.mean(nonlinear_means), places=13)
        self.assertAlmostEqual(metrics["rest_pcist|std"], np.std(nonlinear_means, ddof=1), places=13)

    def test_seed_reproducibility_and_distinct_trial_sets_across_replicates(self):
        raw = recording()
        opts = {"pcist_windows": 4, "pcist_replicates": 4, "pcist_seed": 2026}
        first, _ = self.run_spy(raw, options=opts)
        second, _ = self.run_spy(raw, options=opts)
        other, _ = self.run_spy(raw, options=dict(opts, pcist_seed=2027))
        def sets(result):
            return [tuple(sorted(w["start"] for w in r["windows"]))
                    for r in result[1]["groups"]["rest_pcist"]["replicates"]]
        self.assertEqual(first, second)
        self.assertEqual(len(set(sets(first))), 4)
        self.assertNotEqual(sets(first), sets(other))
        seeds = [r["seed"] for r in first[1]["groups"]["rest_pcist"]["replicates"]]
        self.assertEqual(len(set(seeds)), 4)

    def test_identical_trial_sets_are_retained_and_reported_without_rejection(self):
        raw = recording()
        def identical_set(intervals, width, n=100, seed=42, max_level=2, sfreq=None):
            starts = [intervals[0][0]+i*width for i in range(n)]
            if seed % 2:
                starts.reverse()
            rows = [dict(start=s, stop=s+width, run_id=0, level=0, selection_order=i)
                    for i, s in enumerate(starts)]
            qc = dict(requested=n, selected=n, shortfall=0, disjoint_capacity=n,
                      max_level_allowed=max_level, max_level_used=0,
                      minimum_start_separation_samples=width, max_pairwise_overlap_fraction=0.,
                      unique_samples=n*width, unique_seconds=n*width/sfreq,
                      total_window_samples=n*width, reused_sample_fraction=0.)
            return rows, qc
        with patch.dict(self.api, {"_rest_fe_pcist_sample_windows": identical_set}):
            (metrics, diagnostics), received = self.run_spy(
                raw, options={"pcist_windows": 3, "pcist_replicates": 2})
        group = diagnostics["groups"]["rest_pcist"]
        self.assertEqual(len(received), 2)
        self.assertEqual((group["n_valid_replicates"], group["n_unavailable_replicates"]), (2, 0))
        self.assertEqual(group["n_distinct_trial_sets"], 1)
        self.assertEqual(group["status"], "ok")
        self.assertIsNotNone(metrics["rest_pcist|mean"])
        self.assertAlmostEqual(metrics["rest_pcist|std"], 0., places=13)

    def test_opposite_nonzero_trials_have_valid_zero_pcist_after_averaging(self):
        fs = 512.
        config = self.api["_rest_fe_pcist_config"]({}, sfreq=fs)
        width = config["window_samples"]
        trial = np.random.default_rng(715).normal(0, 1e-6, (4, width))
        trial -= trial.mean(axis=0, keepdims=True)
        guard = round(.25*fs)
        padding = np.zeros((4, guard))
        data = np.concatenate((padding, trial, -trial, padding), axis=1)
        raw = mne.io.RawArray(data, mne.create_info(["F3", "F4", "C3", "C4"], fs, "eeg"), verbose=False)
        self.assertGreater(np.linalg.norm(trial), 0.)
        def exact_opposites(intervals, window_width, n=100, seed=42, max_level=2, sfreq=None):
            self.assertEqual((window_width, n), (width, 2))
            rows = [dict(start=guard+i*width, stop=guard+(i+1)*width, run_id=0, level=0, selection_order=i)
                    for i in range(2)]
            qc = dict(requested=2, selected=2, shortfall=0, disjoint_capacity=2,
                      max_level_allowed=max_level, max_level_used=0,
                      minimum_start_separation_samples=width, max_pairwise_overlap_fraction=0.,
                      unique_samples=2*width, unique_seconds=2*width/sfreq,
                      total_window_samples=2*width, reused_sample_fraction=0.)
            return rows, qc
        with patch.dict(self.api, {"_rest_fe_pcist_sample_windows": exact_opposites}):
            metrics, diagnostics = self.call(raw, {"pcist_baseline_sweep": True},
                                             {"pcist_windows": 2, "pcist_replicates": 1})
        group = diagnostics["groups"]["rest_pcist"]
        self.assertEqual((diagnostics["status"], group["status"]), ("partial", "partial"), diagnostics)
        self.assertEqual(metrics, {"rest_pcist|mean": 0., "rest_pcist|std": None})
        self.assertIn("two", group["reason"])
        self.assertEqual(group["n_valid_replicates"], 1)
        self.assertEqual(group["replicates"][0]["n_trials_used"], 2)
        self.assertEqual(group["replicates"][0]["n_dims"], 0)
        self.assertEqual(group["replicates"][0]["baseline_sweep"]["median"], 0.)

    def test_shortfall_never_computes_a_partial_average(self):
        raw = recording(seconds=1.5)
        (metrics, diagnostics), received = self.run_spy(
            raw, options={"pcist_windows": 100, "pcist_replicates": 2})
        group = diagnostics["groups"]["rest_pcist"]
        self.assertEqual(received, [])
        self.assertTrue(all(value is None for value in metrics.values()))
        self.assertEqual((group["n_valid_replicates"], group["n_unavailable_replicates"]), (0, 2))
        self.assertTrue(all(r["n_trials_used"] == 0 and r["value"] is None for r in group["replicates"]))
        self.assertEqual(group["n_error_replicates"], 0)

    def test_failed_replica_is_excluded_but_valid_zero_is_retained(self):
        responses = iter((0., ValueError("synthetic failure"), 8.))
        def calculate(x, config=None):
            value = next(responses)
            if isinstance(value, Exception):
                raise value
            result = fake_result(value, config)
            if value == 0:
                result.update(n_dims=0, dnst=[])
            return result
        with patch.dict(self.api, {"_rest_fe_pcist_calculate": calculate}):
            metrics, diagnostics = self.call(recording(), options={"pcist_windows": 3, "pcist_replicates": 3})
        group = diagnostics["groups"]["rest_pcist"]
        self.assertEqual(metrics, {"rest_pcist|mean": 4., "rest_pcist|std": np.sqrt(32.)})
        self.assertEqual((group["n_valid_replicates"], group["n_error_replicates"]), (2, 1))
        self.assertEqual((group["status"], diagnostics["status"]), ("partial", "partial"))
        self.assertEqual(group["zero_fraction"], .5)
        self.assertEqual(group["no_components_fraction"], .5)
        self.assertIsNone(group["replicates"][1]["value"])
        self.assertIn("synthetic failure", str(diagnostics))

    def test_mean_denominator_excludes_error_and_missing_replicas_but_keeps_zero(self):
        responses = iter((0., ValueError("synthetic failure"), 2., 10.))
        sampler = self.api["_rest_fe_pcist_sample_windows"]
        sample_calls = []
        def selective_shortfall(*args, **kwargs):
            windows, qc = sampler(*args, **kwargs)
            sample_calls.append(kwargs["seed"])
            if len(sample_calls) == 3:
                windows = windows[:-1]
                qc.update(selected=len(windows), shortfall=1)
            return windows, qc
        def calculate(x, config=None):
            value = next(responses)
            if isinstance(value, Exception):
                raise value
            result = fake_result(value, config)
            if value == 0:
                result.update(n_dims=0, dnst=[])
            return result
        replacements = {"_rest_fe_pcist_sample_windows": selective_shortfall,
                        "_rest_fe_pcist_calculate": calculate}
        with patch.dict(self.api, replacements):
            metrics, diagnostics = self.call(recording(), {"pcist_baseline_sweep": True},
                                              {"pcist_windows": 3, "pcist_replicates": 5})
        group = diagnostics["groups"]["rest_pcist"]
        self.assertEqual(metrics, {"rest_pcist|mean": 4., "rest_pcist|std": np.sqrt(28.)})
        self.assertEqual((group["n_valid_replicates"], group["n_error_replicates"],
                          group["n_unavailable_replicates"]), (3, 1, 1))
        self.assertEqual((group["status"], diagnostics["status"]), ("partial", "partial"))
        self.assertEqual(group["zero_fraction"], 1/3)
        self.assertEqual(group["no_components_fraction"], 1/3)
        self.assertEqual([r["value"] for r in group["replicates"]], [0., None, None, 2., 10.])
        self.assertEqual(group["replicates"][2]["n_trials_used"], 0)
        outer = group["baseline_sweep"]
        self.assertEqual((outer["mean"], outer["std"]), (6.5, np.sqrt(28.)))
        self.assertEqual((group["std_ddof"], outer["std_ddof"]), (1, 1))
        self.assertNotIn("median", outer)
        self.assertNotIn("iqr", outer)
        self.assertEqual(outer["n_valid_replicates"], 3)
        inner = [r["baseline_sweep"] for r in group["replicates"] if r["status"] == "ok"]
        self.assertEqual([s["median"] for s in inner], [2.5, 4.5, 12.5])
        self.assertEqual(outer["mean"], np.mean([s["median"] for s in inner]))

    def test_sample_standard_deviation_with_zero_one_or_two_valid_replicas(self):
        for n_valid in (0, 1, 2):
            with self.subTest(n_valid=n_valid):
                outcomes = iter([1., 9.][:n_valid]+[ValueError("synthetic unavailable calculation") for _ in range(2-n_valid)])
                def calculate(x, config=None):
                    value = next(outcomes)
                    if isinstance(value, Exception):
                        raise value
                    return fake_result(value, config)
                with patch.dict(self.api, {"_rest_fe_pcist_calculate": calculate}):
                    metrics, diagnostics = self.call(recording(), {"pcist_baseline_sweep": True},
                                                     {"pcist_windows": 3, "pcist_replicates": 2})
                group = diagnostics["groups"]["rest_pcist"]
                outer = group["baseline_sweep"]
                self.assertEqual(group["n_valid_replicates"], n_valid)
                self.assertEqual((group["std_ddof"], outer["std_ddof"]), (1, 1))
                self.assertNotIn("rest_pcist|iqr", metrics)
                self.assertNotIn("iqr", outer)
                if n_valid == 0:
                    self.assertEqual(metrics, {"rest_pcist|mean": None, "rest_pcist|std": None})
                    self.assertEqual((outer["mean"], outer["std"]), (None, None))
                    self.assertEqual((group["status"], outer["status"]), ("unavailable", "unavailable"))
                elif n_valid == 1:
                    self.assertEqual(metrics, {"rest_pcist|mean": 1., "rest_pcist|std": None})
                    self.assertEqual((outer["mean"], outer["std"]), (3.5, None))
                    self.assertEqual((group["status"], outer["status"]), ("partial", "partial"))
                    self.assertIn("two", group["reason"])
                    self.assertIn("two", outer["reason"])
                else:
                    self.assertEqual(metrics, {"rest_pcist|mean": 5., "rest_pcist|std": np.sqrt(32.)})
                    self.assertEqual((outer["mean"], outer["std"]), (7.5, np.sqrt(32.)))
                    self.assertEqual((group["status"], outer["status"]), ("ok", "ok"))
                json.dumps(diagnostics, allow_nan=False)

    def test_outer_std_needs_two_valid_sweep_medians_even_with_two_primary_values(self):
        values = iter((1., 9.))
        def calculate(x, config=None):
            value = next(values)
            result = fake_result(value, config)
            if value == 9.:
                sweep = result["baseline_sweep"]
                for row in sweep["windows"]:
                    row.update(value=None, n_dims=None, status="error", error="synthetic baseline failure")
                sweep.update(status="failed", n_valid=0, n_error=6, median=None, iqr=None)
            return result
        with patch.dict(self.api, {"_rest_fe_pcist_calculate": calculate}):
            metrics, diagnostics = self.call(recording(), {"pcist_baseline_sweep": True},
                                              {"pcist_windows": 3, "pcist_replicates": 2})
        group = diagnostics["groups"]["rest_pcist"]
        outer = group["baseline_sweep"]
        self.assertEqual(metrics, {"rest_pcist|mean": 5., "rest_pcist|std": np.sqrt(32.)})
        self.assertEqual((outer["mean"], outer["std"]), (3.5, None))
        self.assertEqual((outer["n_valid_replicates"], outer["status"]), (1, "partial"))
        self.assertIn("two", outer["reason"])
        self.assertEqual(group["replicates"][0]["baseline_sweep"]["iqr"], 2.5)

    def test_already_interpolated_channels_and_saved_reference_are_preserved(self):
        raw = recording()
        # A nonzero common offset makes an unwanted new reference detectable.
        raw._data += 3e-6
        params = {"pcist_baseline_sweep": False, "bad_channels": ["F3"],
                  "ICA_bad_channels_preserved": ["C3"]}
        before, old_params = raw.get_data().copy(), copy.deepcopy(params)
        with patch.object(mne.io.BaseRaw, "resample", side_effect=AssertionError("unexpected resampling")):
            (_, diagnostics), received = self.run_spy(raw, params, {"pcist_windows": 3, "pcist_replicates": 1})
        group = diagnostics["groups"]["rest_pcist"]
        self.assertEqual(group["channels"], raw.ch_names)
        expected = np.mean([before[:, w["start"]:w["stop"]]
                            for w in group["replicates"][0]["windows"]], axis=0)
        np.testing.assert_allclose(received[0], expected, rtol=2e-15, atol=1e-21)
        np.testing.assert_array_equal(raw.get_data(), before)
        self.assertEqual(params, old_params)
        self.assertEqual(raw.info["bads"], [])

    def test_current_bad_channels_are_excluded_and_remaining_channels_rereferenced(self):
        raw = recording()
        raw.info["bads"] = ["F3"]
        before = raw.get_data().copy()
        (_, diagnostics), received = self.run_spy(raw, options={"pcist_windows": 3, "pcist_replicates": 1})
        group = diagnostics["groups"]["rest_pcist"]
        self.assertEqual(group["channels"], ["F4", "C3", "C4"])
        expected_data = before[1:]-before[1:].mean(axis=0, keepdims=True)
        expected = np.mean([expected_data[:, w["start"]:w["stop"]]
                            for w in group["replicates"][0]["windows"]], axis=0)
        np.testing.assert_allclose(received[0], expected, rtol=2e-15, atol=1e-21)
        self.assertEqual(raw.info["bads"], ["F3"])
        np.testing.assert_array_equal(raw.get_data(), before)

    def test_artifacts_nonfinite_samples_and_edge_boundaries_are_not_averaged(self):
        raw = recording(seconds=16., first_samp=303)
        raw.set_annotations(mne.Annotations([2., 7.], [1., 0.], ["BAD_motion", "EDGE_boundary"]))
        raw._data[0, round(11.*raw.info["sfreq"])] = np.nan
        valid = self.api["_rest_fe_valid_mask"](raw)
        (_, diagnostics), received = self.run_spy(raw, options={"pcist_windows": 8, "pcist_replicates": 2})
        group = diagnostics["groups"]["rest_pcist"]
        self.assertEqual(len(received), 2)
        for replicate in group["replicates"]:
            for window in replicate["windows"]:
                self.assertTrue(valid[window["start"]:window["stop"]].all())
                self.assertEqual(window["stop"]-window["start"], group["window_samples"])
        self.assertTrue(all(np.isfinite(x).all() for x in received))

    def test_native_sampling_grid_and_sampling_durations(self):
        for fs in (512., 1024., 512.5):
            with self.subTest(sfreq=fs):
                config = self.api["_rest_fe_pcist_config"]({}, sfreq=fs)
                times = np.asarray(config["times_ms"])
                self.assertEqual(config["sfreq"], fs)
                self.assertEqual(len(times), config["window_samples"])
                self.assertEqual(times[config["zero_index"]], 0.)
                np.testing.assert_allclose(np.diff(times), 1000/fs, rtol=0, atol=1e-12)
                self.assertLessEqual(abs(times[0]+400.), 500/fs+1e-12)
                self.assertLessEqual(abs(times[-1]-400.), 500/fs+1e-12)
                (_, diagnostics), received = self.run_spy(
                    recording(fs=fs), options={"pcist_windows": 3, "pcist_replicates": 1})
                group = diagnostics["groups"]["rest_pcist"]
                self.assertEqual(group["sfreq"], fs)
                self.assertEqual(received[0].shape[1], len(times))
                sampling = group["replicates"][0]["sampling"]
                self.assertAlmostEqual(sampling["unique_seconds"], sampling["unique_samples"]/fs)

    def test_invalid_frequencies_and_replication_options_raise(self):
        for fs in (0., -1., np.nan, np.inf, True, "512"):
            with self.subTest(sfreq=fs), self.assertRaises((ValueError, TypeError)):
                self.api["_rest_fe_pcist_config"]({}, sfreq=fs)
        for options in ({"pcist_replicates": 0}, {"pcist_replicates": 1.5},
                        {"pcist_replicates": True}, {"pcist_windows": 0},
                        {"pcist_windows": True}, {"pcist_seed": -1}):
            with self.subTest(options=options), self.assertRaises((ValueError, TypeError)):
                self.api["_rest_fe_temporal_options"](options)

    def test_shared_epoch_and_correction_settings_define_native_grid_and_metadata(self):
        params = dict(epochs_timewindow_min=-.45, epochs_timewindow_max=.35,
                      baseline_cor_tmin=-.2, baseline_cor_tmax=-.02,
                      pcist_baseline_sweep=False)
        fs = 512.
        config = self.api["_rest_fe_pcist_config"](params, sfreq=fs)
        times = np.arange(round(-.45*fs), round(.35*fs)+1)*1000/fs
        np.testing.assert_array_equal(config["times_ms"], times)
        self.assertEqual(config["requested_epoch_ms"], [-450., 350.])
        self.assertEqual(config["correction_ms"], [-200., -20.])
        self.assertEqual(config["correction_samples"], np.count_nonzero((times >= -200.) & (times <= -20.)))
        (_, diagnostics), received = self.run_spy(recording(fs=fs), params,
                                                  {"pcist_windows": 3, "pcist_replicates": 1})
        group = diagnostics["groups"]["rest_pcist"]
        self.assertEqual(received[0].shape[1], len(times))
        self.assertEqual(group["requested_epoch_ms"], [-450., 350.])
        self.assertEqual(group["parameters"]["correction_ms"], [-200., -20.])
        self.assertEqual((group["parameters"]["tmin_ms"], group["parameters"]["tmax_ms"]), (-450., 350.))

    def test_centering_the_average_matches_mne_baseline_then_epoch_average(self):
        from PCIst import pci_st
        for fs, settings in (
            (512., {}),
            (1024., dict(epochs_timewindow_min=-.45, epochs_timewindow_max=.35,
                         baseline_cor_tmin=-.2, baseline_cor_tmax=-.02)),
        ):
            with self.subTest(sfreq=fs, settings=settings):
                params = dict(settings, pcist_baseline_sweep=False, pcist_n_steps=11,
                              pcist_min_snr=.1)
                config = self.api["_rest_fe_pcist_config"](params, sfreq=fs)
                times = np.asarray(config["times_ms"])
                trials = np.random.default_rng(202).normal(0, 1e-6, (3, 4, len(times)))
                trials[:, :, config["zero_index"]] += 10e-6
                baseline = tuple(value/1000 for value in config["correction_ms"])
                epochs = mne.EpochsArray(trials, mne.create_info(["F3", "F4", "C3", "C4"], fs, "eeg"),
                                         tmin=times[0]/1000, baseline=baseline, verbose=False)
                expected_average = epochs.average().get_data()
                original = pci_st.calc_PCIst
                with patch.object(pci_st, "calc_PCIst", wraps=original) as spy, redirect_stdout(io.StringIO()):
                    result = self.api["_rest_fe_pcist_calculate"](trials.mean(axis=0), config=config)
                self.assertEqual(spy.call_count, 1)
                np.testing.assert_allclose(spy.call_args.args[0], expected_average, rtol=2e-14, atol=1e-21)
                with redirect_stdout(io.StringIO()), np.errstate(divide="ignore", invalid="ignore"):
                    reference = original(expected_average, times, full_return=True, **config["parameters"])
                self.assertAlmostEqual(result["value"], float(reference["PCI"]), places=11)
                self.assertEqual(result["n_dims"], int(reference["n_dims"]))

    def test_invalid_shared_epoch_and_correction_parameters_are_rejected(self):
        invalid = [
            {"epochs_timewindow_min": float("nan")},
            {"epochs_timewindow_max": float("inf")},
            {"epochs_timewindow_min": 0.},
            {"epochs_timewindow_max": -.4},
            {"epochs_timewindow_min": -.1},  # The primary baseline would not fit.
            {"epochs_timewindow_max": .25},  # The primary response would not fit.
            {"baseline_cor_tmin": -.5},
            {"baseline_cor_tmin": .1, "baseline_cor_tmax": 0.},
            {"baseline_cor_tmax": float("nan")},
            {"baseline_cor_tmin": True},
        ]
        for params in invalid:
            with self.subTest(parameters=params), self.assertRaises((ValueError, TypeError)):
                self.api["_rest_fe_pcist_config"](params, sfreq=512.)

    def test_real_native_core_and_sweep_match_author_on_the_averaged_signal(self):
        from PCIst import pci_st
        parameters = {"pcist_baseline_sweep": True, "pcist_n_steps": 11, "pcist_min_snr": .1}
        for fs in (512., 1024.):
            with self.subTest(sfreq=fs):
                raw = recording(seconds=6., fs=fs)
                metrics, diagnostics = self.call(raw, parameters, {"pcist_windows": 3, "pcist_replicates": 1})
                group = diagnostics["groups"]["rest_pcist"]
                self.assertEqual(group["status"], "partial", diagnostics)
                self.assertIn("two", group["reason"])
                row = group["replicates"][0]
                config = self.api["_rest_fe_pcist_config"](parameters, sfreq=fs)
                times = np.asarray(config["times_ms"])
                data = raw.get_data()
                average = np.mean([data[:, w["start"]:w["stop"]] for w in row["windows"]], axis=0)
                prepared = average-average[:, (times >= -150.) & (times <= 0.)].mean(axis=1, keepdims=True)
                for actual in [dict(row, baseline_window_ms=config["parameters"]["baseline_window"])] + row["baseline_sweep"]["windows"]:
                    kwargs = dict(config["parameters"], baseline_window=tuple(actual["baseline_window_ms"]))
                    with redirect_stdout(io.StringIO()), np.errstate(divide="ignore", invalid="ignore"):
                        expected = pci_st.calc_PCIst(prepared, times, full_return=True, **kwargs)
                    self.assertAlmostEqual(actual["value"], float(expected["PCI"]), places=11)
                    self.assertEqual(actual["n_dims"], int(expected["n_dims"]))
                self.assertEqual(metrics["rest_pcist|mean"], row["value"])
                self.assertIsNone(metrics["rest_pcist|std"])
                self.assertIsNone(group["baseline_sweep"]["std"])
                self.assertNotIn("median", group["baseline_sweep"])
                self.assertNotIn("iqr", group["baseline_sweep"])
                self.assertIn("median", row["baseline_sweep"])
                # The internal sweep already exported mean/std as additional
                # diagnostics. Preserve them; the outer mean uses its median.
                self.assertEqual(group["baseline_sweep"]["mean"], row["baseline_sweep"]["median"])
                self.assertAlmostEqual(row["baseline_sweep"]["mean"],
                                       np.mean([w["value"] for w in row["baseline_sweep"]["windows"]]), places=12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
