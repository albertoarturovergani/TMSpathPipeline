"""Synthetic REST PCIst sweep checks against the original PCIst library.

No patient EEG and no GUI imports. Run in the project's scientific Python
environment; REST_FEATURE_MODULE may select another staged REST module.
"""

import ast
from contextlib import redirect_stdout
import copy
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np


MODULE = Path(os.environ.get(
    "REST_FEATURE_MODULE",
    str(Path(__file__).resolve().parents[1] / "rest" / "tmspath_utils_rest.py"),
))
sys.path.insert(0, str(MODULE.parents[1]))
from common.tmspath_pcist import pcist_baseline_windows


def load_api():
    """Compile actual REST functions without the legacy GUI module imports."""
    tree = ast.parse(MODULE.read_text(encoding="utf-8-sig"), str(MODULE))
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef)
            and n.name.startswith(("_rest_fe_", "_extract_selected_"))]
    namespace = {"__name__": "rest_pcist_sweep_tests", "__file__": str(MODULE)}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(MODULE), "exec"), namespace)
    return namespace


def grid(**updates):
    options = dict(start_ms=-300., end_ms=-10., step_ms=50., min_duration_ms=50.)
    options.update(updates)
    return pcist_baseline_windows(**options)


class BaselineGridTests(unittest.TestCase):
    def test_default_grid_includes_exact_earliest_without_overshoot(self):
        self.assertEqual(grid(), [(x, -10.) for x in (-60., -110., -160., -210., -260., -300.)])

    def test_aligned_endpoint_is_not_duplicated(self):
        self.assertEqual(grid(start_ms=-310.), [(x, -10.) for x in (-60., -110., -160., -210., -260., -310.)])

    def test_step_larger_than_interval_still_includes_both_endpoints(self):
        self.assertEqual(grid(step_ms=500.), [(-60., -10.), (-300., -10.)])
        self.assertEqual(grid(start_ms=-60.), [(-60., -10.)])

    def test_fractional_grid_preserves_bounds_and_minimum_duration(self):
        values = grid(start_ms=-1.05, end_ms=-.05, step_ms=.3, min_duration_ms=.2)
        np.testing.assert_allclose([v[0] for v in values], [-.25, -.55, -.85, -1.05], atol=1e-14)
        self.assertEqual(values[-1][0], -1.05)
        self.assertTrue(all(-1.05 <= a < b == -.05 and b-a >= .2-1e-14 for a, b in values))

    def test_available_data_clips_both_bounds(self):
        self.assertEqual(grid(available_window_ms=(-200., -20.)),
                         [(-70., -20.), (-120., -20.), (-170., -20.), (-200., -20.)])
        self.assertEqual(grid(available_window_ms=(-400., 400.)), grid())

    def test_invalid_finite_numbers_steps_and_durations_raise(self):
        invalid = [
            {"start_ms": float("nan")}, {"end_ms": float("inf")},
            {"step_ms": float("nan")}, {"min_duration_ms": float("inf")},
            {"step_ms": 0}, {"step_ms": -1}, {"min_duration_ms": 0},
            {"min_duration_ms": -1}, {"start_ms": -10}, {"start_ms": 0},
            {"start_ms": True}, {"step_ms": True}, {"start_ms": "-300"},
            {"min_duration_ms": 400}, {"available_window_ms": (-30., -10.)},
            {"available_window_ms": (-10., -300.)},
            {"available_window_ms": (float("nan"), 300.)},
        ]
        for update in invalid:
            with self.subTest(update=update), self.assertRaises(ValueError):
                grid(**update)


class RestPcistSweepTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.api = load_api()
        from PCIst import pci_st
        cls.pci_st = pci_st
        cls.times = np.arange(-102, 103)*1000/256

    def signal(self, seed=2026, response_gain=2.):
        x = np.random.default_rng(seed).normal(size=(4, 205))
        x[:, self.times >= 0] *= response_gain
        return x

    def calculate(self, x, **parameters):
        config = self.api["_rest_fe_pcist_config"](parameters, sfreq=256)
        with redirect_stdout(io.StringIO()):
            return self.api["_rest_fe_pcist_calculate"](x, config=config)

    def original(self, x, baseline=(-150., -10.), response=(10., 300.), **updates):
        params = dict(baseline_window=baseline, response_window=response,
                      min_snr=1.1, k=1.2, max_var=99., n_steps=100,
                      embed=False, avgref=False, baseline_corr=False)
        params.update(updates)
        # Version 3 follows MNE's inclusive baseline endpoint at t=0.
        prepared = x-x[:, (self.times >= -150.) & (self.times <= 0.)].mean(axis=1, keepdims=True)
        with redirect_stdout(io.StringIO()):
            return self.pci_st.calc_PCIst(prepared, self.times, full_return=True, **params)

    def test_primary_matches_original_with_sweep_enabled_or_disabled(self):
        for seed, gain in ((7, 1.), (31, 2.)):
            with self.subTest(seed=seed, response_gain=gain):
                x = self.signal(seed, gain)
                expected = self.original(x)
                disabled = self.calculate(x, pcist_baseline_sweep=False)
                enabled = self.calculate(x, pcist_baseline_sweep=True)
                for actual in (disabled, enabled):
                    self.assertAlmostEqual(actual["value"], float(expected["PCI"]), places=11)
                    self.assertEqual(actual["n_dims"], int(expected["n_dims"]))
                    np.testing.assert_allclose(actual["dnst"], expected["dNST"], atol=1e-12)
                self.assertEqual(disabled["value"], enabled["value"])

    def test_each_baseline_matches_original_library(self):
        x = self.signal()
        actual = self.calculate(x, pcist_baseline_sweep=True)
        sweep = actual["baseline_sweep"]
        self.assertEqual([tuple(r["baseline_window_ms"]) for r in sweep["windows"]], grid())
        self.assertEqual((sweep["n_valid"], sweep["n_error"]), (6, 0))
        self.assertEqual(sweep["status"], "ok")
        for row in sweep["windows"]:
            with self.subTest(baseline=row["baseline_window_ms"]):
                expected = self.original(x, baseline=tuple(row["baseline_window_ms"]))
                self.assertEqual(row["status"], "ok")
                self.assertAlmostEqual(row["value"], float(expected["PCI"]), places=11)
                self.assertEqual(row["n_dims"], int(expected["n_dims"]))
        values = [r["value"] for r in sweep["windows"]]
        self.assertAlmostEqual(sweep["median"], np.median(values), places=12)
        self.assertAlmostEqual(sweep["iqr"], np.subtract(*np.percentile(values, [75, 25])), places=12)

    def test_configured_primary_and_response_reach_every_calculation(self):
        x = self.signal(72)
        params = dict(pcist_baseline_window_ms=(-180., -20.),
                      pcist_response_window_ms=(20., 250.), pcist_k=1.4,
                      pcist_min_snr=1.2, pcist_max_var=95., pcist_n_steps=41,
                      pcist_baseline_sweep=True)
        original_calc = self.pci_st.calc_PCIst
        with patch.object(self.pci_st, "calc_PCIst", wraps=original_calc) as spy:
            result = self.calculate(x, **params)
        self.assertEqual(spy.call_count, 7)
        self.assertEqual(tuple(spy.call_args_list[0].kwargs["baseline_window"]), (-180., -20.))
        for call in spy.call_args_list:
            self.assertEqual(tuple(call.kwargs["response_window"]), (20., 250.))
            self.assertEqual(call.kwargs["k"], 1.4)
            self.assertEqual(call.kwargs["min_snr"], 1.2)
            self.assertEqual(call.kwargs["max_var"], 95.)
            self.assertEqual(call.kwargs["n_steps"], 41)
        expected = self.original(x, baseline=(-180., -20.), response=(20., 250.),
                                 k=1.4, min_snr=1.2, max_var=95., n_steps=41)
        self.assertAlmostEqual(result["value"], float(expected["PCI"]), places=11)

    def test_sweep_disabled_does_not_call_extra_baselines(self):
        with patch.object(self.pci_st, "calc_PCIst", wraps=self.pci_st.calc_PCIst) as spy:
            result = self.calculate(self.signal(), pcist_baseline_sweep=False)
        self.assertEqual(spy.call_count, 1)
        self.assertEqual(result["baseline_sweep"]["status"], "disabled")
        self.assertEqual(result["baseline_sweep"]["windows"], [])

    def test_no_selected_components_is_valid_zero(self):
        result = self.calculate(self.signal(), pcist_min_snr=1e12, pcist_baseline_sweep=True)
        self.assertEqual(result["value"], 0.)
        self.assertEqual(result["n_dims"], 0)
        self.assertEqual(result["dnst"], [])
        sweep = result["baseline_sweep"]
        self.assertEqual((sweep["n_valid"], sweep["n_error"]), (6, 0))
        self.assertEqual((sweep["median"], sweep["iqr"]), (0., 0.))
        self.assertTrue(all(r["value"] == 0. and r["n_dims"] == 0 and r["status"] == "ok"
                            for r in sweep["windows"]))

    def test_zero_baseline_nonzero_response_matches_original_including_valid_zero(self):
        # Keep t=0 at zero: the MNE-compatible correction now includes t=0.
        response = self.times > 0
        random_response = np.zeros((4, 205))
        # Two inactive channels also exercise 0/0 SNR: NaN components are dropped.
        random_response[:2, response] = np.random.default_rng(117).normal(size=(2, response.sum()))
        constant_response = np.zeros((4, 205))
        constant_response[:, response] = np.array([1., -1., 2., -2.])[:, None]
        for label, x in (("varying", random_response), ("constant", constant_response)):
            with self.subTest(response=label), np.errstate(divide="ignore", invalid="ignore"):
                expected = self.original(x)
                actual = self.calculate(x, pcist_baseline_sweep=True)
                # Positive response power / zero baseline power gives +inf SNR,
                # which the author's routine retains rather than treating as failure.
                self.assertGreater(int(expected["n_dims"]), 0)
                self.assertTrue(np.isinf(expected["snrs"]).any())
                self.assertTrue(np.isfinite(actual["value"]))
                self.assertAlmostEqual(actual["value"], float(expected["PCI"]), places=11)
                self.assertEqual(actual["n_dims"], int(expected["n_dims"]))
                self.assertEqual(actual["baseline_sweep"]["status"], "ok")
                self.assertEqual(actual["baseline_sweep"]["n_error"], 0)
                for row in actual["baseline_sweep"]["windows"]:
                    reference = self.original(x, baseline=tuple(row["baseline_window_ms"]))
                    self.assertEqual(row["status"], "ok")
                    self.assertTrue(np.isfinite(row["value"]))
                    self.assertAlmostEqual(row["value"], float(reference["PCI"]), places=11)
                if label == "constant":
                    self.assertEqual(actual["value"], 0.)
                    self.assertTrue(all(row["value"] == 0. for row in actual["baseline_sweep"]["windows"]))

    def test_constant_average_becomes_valid_zero_after_centering(self):
        x = np.broadcast_to(np.array([1., 2., 3., 4.])[:, None], (4, 205)).copy()
        # A constant/zero average can result from cancellation of valid trials;
        # version 3 preserves the author's valid zero result in this case.
        with patch.object(self.pci_st, "calc_PCIst", wraps=self.pci_st.calc_PCIst) as spy, np.errstate(divide="ignore", invalid="ignore"):
            result = self.calculate(x, pcist_baseline_sweep=True)
        self.assertEqual(spy.call_count, 7)
        self.assertEqual((result["value"], result["n_dims"]), (0., 0))
        self.assertTrue(all(row["value"] == 0. and row["n_dims"] == 0
                            for row in result["baseline_sweep"]["windows"]))

    def test_zero_response_variable_baseline_keeps_valid_zero_and_bounded_dimensions(self):
        x = np.zeros((4, 205))
        before_zero = self.times < 0
        alternating = np.tile([-1., 1.], before_zero.sum()//2)
        x[:, before_zero] = np.array([1., 2., 3., 4.])[:, None]*alternating
        # Exact zero centering mean keeps the response identically zero, so its
        # eigenvalues are all zero; author calc_maxdim can then report n+1.
        self.assertTrue(np.all(x[:, (self.times >= -150.) & (self.times < 0.)].mean(1) == 0.))
        with np.errstate(divide="ignore", invalid="ignore"):
            expected = self.original(x)
            actual = self.calculate(x, pcist_baseline_sweep=True)
            self.assertTrue(np.all(expected["eigenvalues"] == 0.))
            self.assertEqual(actual["value"], float(expected["PCI"]))
            self.assertEqual(actual["value"], 0.)
            self.assertEqual(actual["n_dims"], 0)
            self.assertTrue(0 <= actual["n_before_snr"] <= x.shape[0])
            self.assertEqual(actual["baseline_sweep"]["status"], "ok")
            self.assertEqual(actual["baseline_sweep"]["n_error"], 0)
            for row in actual["baseline_sweep"]["windows"]:
                reference = self.original(x, baseline=tuple(row["baseline_window_ms"]))
                self.assertEqual(row["value"], float(reference["PCI"]))
                self.assertEqual(row["value"], 0.)
                self.assertEqual(row["n_dims"], 0)
                self.assertTrue(0 <= row["n_before_snr"] <= x.shape[0])
                self.assertEqual(row["status"], "ok")

    def test_one_baseline_exception_is_partial_missing_not_zero(self):
        original_calc = self.pci_st.calc_PCIst
        def selective_failure(*args, **kwargs):
            if tuple(kwargs["baseline_window"]) == (-160., -10.):
                raise ArithmeticError("synthetic baseline failure")
            return original_calc(*args, **kwargs)
        x = self.signal()
        expected_primary = self.original(x)["PCI"]
        with patch.object(self.pci_st, "calc_PCIst", side_effect=selective_failure):
            result = self.calculate(x, pcist_baseline_sweep=True)
        self.assertAlmostEqual(result["value"], float(expected_primary), places=11)
        sweep = result["baseline_sweep"]
        self.assertEqual(sweep["status"], "partial")
        self.assertEqual((sweep["n_valid"], sweep["n_error"]), (5, 1))
        bad = next(r for r in sweep["windows"] if tuple(r["baseline_window_ms"]) == (-160., -10.))
        self.assertIsNone(bad["value"])
        self.assertNotEqual(bad["status"], "ok")
        self.assertIn("synthetic baseline failure", str(bad))
        valid = [r["value"] for r in sweep["windows"] if r["status"] == "ok"]
        self.assertAlmostEqual(sweep["median"], np.median(valid), places=12)
        self.assertAlmostEqual(sweep["iqr"], np.subtract(*np.percentile(valid, [75, 25])), places=12)

    def test_all_sweep_failures_do_not_replace_primary_or_invent_zero(self):
        original_calc = self.pci_st.calc_PCIst
        def sweep_failure(*args, **kwargs):
            if tuple(kwargs["baseline_window"]) != (-150., -10.):
                raise ArithmeticError("synthetic sweep failure")
            return original_calc(*args, **kwargs)
        x = self.signal()
        expected_primary = self.original(x)["PCI"]
        with patch.object(self.pci_st, "calc_PCIst", side_effect=sweep_failure):
            result = self.calculate(x, pcist_baseline_sweep=True)
        self.assertAlmostEqual(result["value"], float(expected_primary), places=11)
        sweep = result["baseline_sweep"]
        self.assertIn(sweep["status"], ("failed", "unavailable"))
        self.assertEqual((sweep["n_valid"], sweep["n_error"]), (0, 6))
        self.assertIsNone(sweep["median"])
        self.assertIsNone(sweep["iqr"])
        self.assertTrue(all(r["value"] is None for r in sweep["windows"]))

    def test_input_signal_and_json_configuration_are_not_mutated(self):
        x = self.signal()
        before = x.copy()
        params = {"pcist_baseline_window_ms": [-150., -10.], "pcist_baseline_sweep": True}
        old_params = copy.deepcopy(params)
        config = self.api["_rest_fe_pcist_config"](params, sfreq=256)
        old_config = copy.deepcopy(config)
        with redirect_stdout(io.StringIO()):
            self.api["_rest_fe_pcist_calculate"](x, config=config)
        np.testing.assert_array_equal(x, before)
        self.assertEqual(params, old_params)
        self.assertEqual(config, old_config)

    def test_invalid_configuration_is_rejected(self):
        invalid = [
            {"pcist_baseline_window_ms": (-450., -10.)},
            {"pcist_baseline_window_ms": (-10., -9.)},
            {"pcist_baseline_window_ms": (-100., 10.)},
            {"pcist_response_window_ms": (-10., 200.)},
            {"pcist_response_window_ms": (10., 450.)},
            {"pcist_k": float("nan")}, {"pcist_min_snr": -1.},
            {"pcist_max_var": 101.}, {"pcist_n_steps": 1},
            {"pcist_n_steps": True}, {"pcist_embed": "False"},
            {"pcist_baseline_sweep": "False"},
            {"pcist_baseline_sweep_step_ms": 0.},
            {"pcist_baseline_sweep_min_duration_ms": 1.},
        ]
        for parameters in invalid:
            with self.subTest(parameters=parameters), self.assertRaises(ValueError):
                self.api["_rest_fe_pcist_config"](parameters, sfreq=256)

    def test_rest_config_clips_sweep_to_actual_sample_grid(self):
        config = self.api["_rest_fe_pcist_config"]({"pcist_baseline_sweep_start_ms": -500.}, sfreq=256)
        windows = config["baseline_sweep"]["windows"]
        self.assertEqual(windows[-1][0], self.times[0])
        self.assertTrue(all(self.times[0] <= lo < hi <= self.times[-1] for lo, hi in windows))
        self.assertEqual(tuple(config["parameters"]["response_window"]), (10., 300.))

    def test_embedding_preflight_checks_primary_and_shortest_sweep_baseline(self):
        invalid_primary = dict(pcist_embed=True, pcist_embedding_dimension=10,
                               pcist_embedding_delay_samples=4, pcist_baseline_sweep=False)
        with self.assertRaisesRegex(ValueError, "embedding"):
            self.api["_rest_fe_pcist_config"](invalid_primary, sfreq=256)
        # L=5 is valid for the 140-ms primary baseline, but not for the
        # shortest 50-ms sweep baseline after 16 samples are discarded.
        primary_only = dict(pcist_embed=True, pcist_embedding_dimension=5,
                            pcist_embedding_delay_samples=4, pcist_baseline_sweep=False)
        self.api["_rest_fe_pcist_config"](primary_only, sfreq=256)
        with self.assertRaisesRegex(ValueError, "embedding"):
            self.api["_rest_fe_pcist_config"](dict(primary_only, pcist_baseline_sweep=True), sfreq=256)

    def test_default_embedding_matches_original_for_primary_and_all_baselines(self):
        x = self.signal(418)
        actual = self.calculate(x, pcist_embed=True, pcist_baseline_sweep=True)
        expected = self.original(x, embed=True, L=3, tau=4)
        self.assertAlmostEqual(actual["value"], float(expected["PCI"]), places=11)
        self.assertEqual(actual["n_dims"], int(expected["n_dims"]))
        self.assertEqual(actual["baseline_sweep"]["status"], "ok")
        for row in actual["baseline_sweep"]["windows"]:
            with self.subTest(baseline=row["baseline_window_ms"]):
                reference = self.original(x, baseline=tuple(row["baseline_window_ms"]),
                                          embed=True, L=3, tau=4)
                self.assertAlmostEqual(row["value"], float(reference["PCI"]), places=11)
                self.assertEqual(row["n_dims"], int(reference["n_dims"]))
                if tuple(row["baseline_window_ms"]) == (-60., -10.):
                    # Author's cropped time grid; embedding discards (L-1)*tau.
                    embedded_times = reference["times"][8:]
                    self.assertEqual(np.count_nonzero((embedded_times >= -60.) &
                                                      (embedded_times < -10.)), 5)

    def raw(self):
        import mne
        data = np.random.default_rng(42).normal(0, 1e-6, (4, 5*256))
        return mne.io.RawArray(data, mne.create_info(["F3", "F4", "C3", "C4"], 256, "eeg"), verbose=False)

    def test_temporal_aggregates_primary_separately_and_reports_partial_sweep(self):
        # Skewed values distinguish arithmetic mean from the old outer median.
        primary_values = iter((1., 2., 9.))
        sweep_values = iter((10., 20., 90.))
        calls = []
        def fake_calculate(x, config=None):
            calls.append(copy.deepcopy(config))
            value, median = next(primary_values), next(sweep_values)
            fail_one = len(calls) == 2
            windows = [dict(baseline_window_ms=[a, b], value=median,
                            n_dims=1, status="ok") for a, b in config["baseline_sweep"]["windows"]]
            if fail_one:
                windows[0].update(value=None, n_dims=None, status="error", error="test failure")
            return dict(value=value, n_dims=1, dnst=[value], n_before_snr=1,
                        baseline_sweep=dict(enabled=True, status="partial" if fail_one else "ok",
                                            windows=windows, n_valid=5 if fail_one else 6,
                                            n_error=int(fail_one), median=median, iqr=0.))
        parameters = {"pcist_baseline_window_ms": [-180., -20.], "pcist_baseline_sweep": True}
        with patch.dict(self.api, {"_rest_fe_pcist_calculate": fake_calculate}):
            metrics, diagnostics = self.api["_rest_fe_temporal"](
                self.raw(), parameters, ["rest_pcist"], {"pcist_windows": 3, "pcist_replicates": 3})
        self.assertEqual(metrics, {"rest_pcist|mean": 4., "rest_pcist|std": np.sqrt(19.)})
        self.assertEqual(len(calls), 3)
        self.assertTrue(all(tuple(c["parameters"]["baseline_window"]) == (-180., -20.) for c in calls))
        group = diagnostics["groups"]["rest_pcist"]
        self.assertEqual((diagnostics["status"], group["status"]), ("partial", "partial"))
        self.assertEqual((group["n_valid"], group["n_error"]), (3, 0))
        summary = group["baseline_sweep"]
        self.assertEqual(summary["mean"], 40.)
        self.assertAlmostEqual(summary["std"], np.sqrt(1900.))
        self.assertEqual((group["std_ddof"], summary["std_ddof"]), (1, 1))
        self.assertNotIn("median", summary)
        self.assertNotIn("iqr", summary)
        self.assertEqual([r["baseline_sweep"]["median"] for r in group["replicates"]], [10., 20., 90.])
        self.assertEqual(summary["mean"], np.mean([r["baseline_sweep"]["median"] for r in group["replicates"]]))
        self.assertEqual(summary["status"], "partial")
        self.assertEqual(summary["n_complete_replicates"], 2)
        self.assertEqual(summary["n_valid_replicates"], 3)
        self.assertEqual(summary["n_failed_baselines"], 1)
        self.assertIn("rest_pcist_baseline_sweep", diagnostics["errors"])
        self.assertTrue(all("artificial_zero_seconds" in r
                            for replicate in group["replicates"] for r in replicate["windows"]))

    def test_inner_baseline_sweep_keeps_median_for_skewed_values(self):
        # Primary=10; six sweep values have median2 and arithmetic mean4.
        values = iter((10., 1., 1., 2., 2., 9., 9.))
        def fake_author(*args, **kwargs):
            value = next(values)
            return {"PCI": value, "n_dims": 1, "dNST": np.array([value]),
                    "eigenvalues": np.array([1.])}
        with patch.object(self.pci_st, "calc_PCIst", side_effect=fake_author):
            result = self.calculate(self.signal(), pcist_baseline_sweep=True)
        self.assertEqual(result["value"], 10.)
        self.assertEqual(result["baseline_sweep"]["median"], 2.)
        self.assertEqual(result["baseline_sweep"]["iqr"], 6.)
        # Existing secondary diagnostics are preserved alongside the median.
        self.assertEqual(result["baseline_sweep"]["mean"], 4.)
        self.assertAlmostEqual(result["baseline_sweep"]["std"], np.std([1., 1., 2., 2., 9., 9.], ddof=1))

    def test_real_temporal_sweep_switch_preserves_primary_aggregate(self):
        raw = self.raw()
        before = raw.get_data().copy()
        with redirect_stdout(io.StringIO()):
            disabled, d_disabled = self.api["_rest_fe_temporal"](
                raw, {"pcist_baseline_sweep": False}, ["rest_pcist"], {"pcist_windows": 3, "pcist_replicates": 3})
            enabled, d_enabled = self.api["_rest_fe_temporal"](
                raw, {"pcist_baseline_sweep": True}, ["rest_pcist"], {"pcist_windows": 3, "pcist_replicates": 3})
        self.assertEqual(disabled, enabled)
        self.assertTrue(all(v is not None for v in enabled.values()))
        self.assertEqual(d_disabled["groups"]["rest_pcist"]["baseline_sweep"]["status"], "disabled")
        self.assertEqual(d_enabled["groups"]["rest_pcist"]["baseline_sweep"]["n_expected_baselines_per_replica"], 6)
        self.assertEqual(d_enabled["groups"]["rest_pcist"]["n_valid"], 3)
        np.testing.assert_array_equal(raw.get_data(), before)


class TepSharedBaselineGridTests(unittest.TestCase):
    def test_tep_uses_shared_bounded_grid_and_preserves_fixed_response(self):
        """Exercise the TEP wrapper, including its real CSV/JSON export, on mock PCI."""
        import matplotlib
        matplotlib.use("Agg", force=True)
        from common import tmspath_pcist
        source = MODULE.parents[1] / "tep" / "tmspath_utils.py"
        tree = ast.parse(source.read_text(encoding="utf-8-sig"), str(source))
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                        and n.name == "compute_pcist_baseline_sweep")
        ns = {}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), ns)
        calls = []
        def fake_pci(signal, times, full_return=False, **parameters):
            calls.append(copy.deepcopy(parameters))
            return abs(parameters["baseline_window"][0])/100.
        base = dict(baseline_window=(-150., -10.), response_window=(10., 300.), k=1.2)
        settings = {"pcist_baseline_sweep": True,
                    "pcist_baseline_sweep_start_ms": -300., "pcist_baseline_sweep_end_ms": -10.,
                    "pcist_baseline_sweep_step_ms": 50., "pcist_baseline_sweep_min_duration_ms": 50.}
        with tempfile.TemporaryDirectory(prefix="tep-shared-grid-") as temporary:
            with patch.object(tmspath_pcist, "pcist_baseline_windows", wraps=pcist_baseline_windows) as spy:
                with redirect_stdout(io.StringIO()):
                    frame, summary = ns[function.name](SimpleNamespace(calc_PCIst=fake_pci),
                        np.ones((3, 205)), np.arange(-102, 103)*1000/256,
                        base, temporary, "SYN001", settings)
            self.assertEqual(spy.call_count, 1)
            self.assertEqual([tuple(c["baseline_window"]) for c in calls], grid())
            self.assertTrue(all(tuple(c["response_window"]) == (10., 300.) for c in calls))
            self.assertEqual(frame["baseline_start_ms"].tolist(), [-60., -110., -160., -210., -260., -300.])
            self.assertEqual(summary["n_windows_requested"], 6)
            self.assertEqual(summary["n_windows_valid"], 6)
            self.assertTrue(Path(summary["csv"]).is_file())
            saved = json.loads(Path(summary["summary_json"]).read_text(encoding="utf-8"))
            self.assertEqual(saved["n_windows_requested"], 6)
            self.assertEqual(base["baseline_window"], (-150., -10.))


if __name__ == "__main__":
    unittest.main(verbosity=2)
