"""Synthetic REST/TEP FOOOF equivalence and data-integrity checks.

The reference executes the actual TEP extract_psd_features AST. Only plotting
and file output are stubbed; Welch, FOOOF and the TEP feature formulas run.
Legacy equivalence is explicitly selected with both FOOOF options set to None.
Current REST defaults are tested in test_rest_fooof_bandlimited.py.
No patient recordings or GUI module imports are required.
"""

import ast
from contextlib import redirect_stdout
import copy
import csv
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import mne
import numpy as np
import pandas as pd
from scipy import signal
from fooof import FOOOF


MODULE = Path(os.environ.get("REST_FEATURE_MODULE", str(Path(__file__).resolve().parents[1] / "rest" / "tmspath_utils_rest.py")))
TEP_MODULE = Path(os.environ.get("TEP_FEATURE_MODULE", str(MODULE.parents[1] / "tep" / "tmspath_utils.py")))
sys.path.insert(0, str(MODULE.parents[1]))
TEP_COLUMNS = ["channel", "channel_index", "intercept", "slope", "fiterror", "r2", "n_resonances"]


def load_api():
    tree = ast.parse(MODULE.read_text(encoding="utf-8-sig"), str(MODULE))
    definitions = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                   and (n.name in ("extractRestFeatures", "getRestFeatureCatalog")
                        or n.name.startswith(("_rest_fe_", "_extract_selected_")))]
    ns = {"__name__": "rest_fooof_tep_tests", "__file__": str(MODULE)}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(MODULE), "exec"), ns)
    return ns


def recording(fs=512., samples=8192, channels=2, first_samp=0):
    rng = np.random.default_rng(907)
    frequencies = np.fft.rfftfreq(samples, 1/fs)
    spectrum = np.fft.rfft(rng.normal(size=(channels, samples)))
    spectrum[:, 1:] /= frequencies[None, 1:]**.75
    spectrum[:, 0] = 0
    data = np.fft.irfft(spectrum, n=samples)
    data = data/data.std(axis=1, keepdims=True)*1e-6
    time = np.arange(samples)/fs
    data += .7e-6*np.sin(2*np.pi*10*time)[None, :]
    data *= np.linspace(1., 2., channels)[:, None]
    names = ["F3", "F4", "C3", "C4"][:channels]
    return mne.io.RawArray(data, mne.create_info(names, fs, "eeg"), first_samp=first_samp, verbose=False)


class NullPath:
    """Disable only the reference function's output directory creation."""
    def __init__(self, *args):
        pass
    def __truediv__(self, other):
        return self
    def mkdir(self, **kwargs):
        pass
    def __str__(self):
        return "disabled-test-output"


def run_actual_tep(raw):
    """Run unchanged TEP computation on epochs whose concatenation equals Raw."""
    tree = ast.parse(TEP_MODULE.read_text(encoding="utf-8-sig"), str(TEP_MODULE))
    definition = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "extract_psd_features")
    captures = {}
    def welch(*args, **kwargs):
        captures["data"] = np.asarray(args[0]).copy()
        captures["welch_kwargs"] = kwargs.copy()
        answer = signal.welch(*args, **kwargs)
        captures["frequencies"], captures["psd"] = answer
        return answer
    class NoPlotFooof(FOOOF):
        def plot(self, *args, **kwargs):
            return None
    plt = MagicMock()
    axes = np.empty((2, 2), dtype=object)
    for index in np.ndindex(axes.shape):
        axes[index] = MagicMock()
    plt.subplots.return_value = (MagicMock(), axes)
    ns = {"np": np, "pd": pd, "welch": welch, "FOOOF": NoPlotFooof,
          "Path": NullPath, "plt": plt, "sns": MagicMock()}
    exec(compile(ast.Module(body=[definition], type_ignores=[]), str(TEP_MODULE), "exec"), ns)
    data = raw.get_data()
    # Two real trial blocks ensure the reference's concatenate operation runs.
    split = data.shape[1]//2
    epochs_data = np.stack((data[:, :split], data[:, split:]))
    epochs = SimpleNamespace(info=raw.info, ch_names=raw.ch_names,
                             get_data=lambda: epochs_data.copy())
    with patch.object(pd.DataFrame, "to_csv"), patch.object(pd.DataFrame, "to_pickle"), redirect_stdout(io.StringIO()):
        frame = ns["extract_psd_features"](epochs, "synthetic", "unused", {"l_freq": .1, "h_freq": 45.})
    return frame, captures


class RestFooofTepTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.api = load_api()

    def helper(self, raw, parameters=None, options=None):
        options = dict({"fooof_window_seconds": None, "fit_range": None}, **({} if options is None else options))
        _, cfg = self.api["_rest_fe_sc_config"]("spectral", ["aperiodic"], options)
        return self.api["_rest_fe_fooof_tep"](raw, {} if parameters is None else parameters, cfg)

    def spectral(self, raw, parameters=None, selected=None, options=None):
        options = dict({"fooof_window_seconds": None, "fit_range": None}, **({} if options is None else options))
        return self.api["_rest_fe_spectral"](raw, {} if parameters is None else parameters,
                                             ["aperiodic"] if selected is None else selected, options)

    def test_native_psd_and_core_channel_columns_match_actual_tep_function(self):
        for fs, samples in ((128.,8192), (512.,8192), (1024.,8192), (512.,512)):
            with self.subTest(sfreq=fs, samples=samples):
                raw = recording(fs=fs, samples=samples)
                expected, captured = run_actual_tep(raw)
                with patch.object(signal, "welch", wraps=signal.welch) as welch_spy:
                    frequencies, psd, background, diagnostics = self.helper(raw, {"l_freq": .1, "h_freq": 45.})
                self.assertEqual(welch_spy.call_count, 1)
                self.assertTrue(welch_spy.call_args.args[0].flags.c_contiguous)
                np.testing.assert_array_equal(welch_spy.call_args.args[0], captured["data"])
                np.testing.assert_array_equal(captured["data"], raw.get_data())
                self.assertEqual(captured["welch_kwargs"], {"fs": fs, "average": "mean", "nperseg": 1024})
                positive = captured["frequencies"] > 0
                np.testing.assert_array_equal(frequencies, captured["frequencies"][positive])
                np.testing.assert_allclose(psd, captured["psd"][:, positive], rtol=2e-14, atol=0.)
                self.assertEqual(background.shape, psd.shape)
                self.assertEqual(diagnostics["sfreq"], fs)
                self.assertEqual(diagnostics["psd_units"], "V^2/Hz")
                self.assertFalse(diagnostics["resampled"])
                self.assertTrue(diagnostics["equivalent_to_tep"])
                self.assertEqual(diagnostics["welch"]["nperseg_effective"], min(1024, samples))
                self.assertEqual(diagnostics["welch"]["nperseg_reduced"], samples < 1024)
                for actual, reference in zip(diagnostics["channels"], expected.to_dict("records")):
                    self.assertTrue(actual["fit_ok"], actual)
                    self.assertEqual(actual["channel"], reference["channel"])
                    for column in TEP_COLUMNS[1:]:
                        np.testing.assert_allclose(actual[column], reference[column], rtol=2e-11, atol=1e-12,
                                                   equal_nan=True, err_msg=column)

    def test_global_parameters_are_means_of_valid_channel_fits(self):
        raw = recording(channels=3)
        metrics, diagnostics = self.spectral(raw)
        valid = [row for row in diagnostics["channels"] if row["fit_ok"]]
        self.assertEqual(len(valid), 3)
        self.assertAlmostEqual(metrics["fooof|offset"], np.mean([r["intercept"] for r in valid]), places=12)
        self.assertAlmostEqual(metrics["fooof|exponent"], np.mean([r["slope"] for r in valid]), places=12)

    def test_power_unit_conversion_shifts_only_offset_by_twelve(self):
        raw = recording()
        scaled = raw.copy()
        scaled._data *= 1e6  # Same spectrum shape; PSD multiplier is 1e12.
        _, _, _, first = self.helper(raw)
        _, _, _, second = self.helper(scaled)
        for a, b in zip(first["channels"], second["channels"]):
            self.assertAlmostEqual(b["intercept"]-a["intercept"], 12., places=6)
            self.assertAlmostEqual(b["slope"], a["slope"], places=6)

    def test_full_fit_includes_above_40_hz_and_explicit_range_is_opt_out(self):
        raw = recording(fs=512.)
        actual_fit = FOOOF.fit
        calls = []
        def capture(instance, *args, **kwargs):
            calls.append((np.asarray(args[0]).copy(), args[2:] if len(args) > 2 else (), kwargs.copy()))
            return actual_fit(instance, *args, **kwargs)
        with patch.object(FOOOF, "fit", capture):
            frequencies, _, _, full = self.helper(raw)
        self.assertEqual(frequencies[-1], 256.)
        self.assertTrue(all(c[0][-1] == 256. and not c[1] and not c[2].get("freq_range") for c in calls))
        cropped, _, _, explicit = self.helper(raw, options={"fit_range": (1., 80.)})
        self.assertGreater(cropped[-1], 40.)
        self.assertLessEqual(cropped[-1], 80.)
        self.assertTrue(full["equivalent_to_tep"])
        self.assertFalse(explicit["equivalent_to_tep"])
        self.assertIsNone(full["fit_range_requested"])
        self.assertEqual(tuple(explicit["fit_range_requested"]), (1., 80.))

    def test_legacy_power_options_do_not_change_native_fooof(self):
        raw = recording(fs=512.)
        first = self.helper(raw)
        second = self.helper(raw, options={"sfreq": 256., "window_seconds": 2., "nfft": 2048, "overlap": .25})
        for a, b in zip(first[:3], second[:3]):
            np.testing.assert_array_equal(a, b)
        self.assertEqual(first[3]["channels"], second[3]["channels"])

    def test_bad_edge_and_nonfinite_samples_are_removed_before_welch(self):
        raw = recording(samples=16384, first_samp=333)
        raw.set_annotations(mne.Annotations([2., 12.], [1., 0.], ["BAD_motion", "EDGE_boundary"]))
        raw._data[0, round(20.*raw.info["sfreq"])] = np.nan
        before = raw.get_data().copy()
        valid = self.api["_rest_fe_valid_mask"](raw)
        expected = before[:, valid]
        real_welch = signal.welch
        calls = []
        def capture(data, *args, **kwargs):
            calls.append(np.asarray(data).copy())
            return real_welch(data, *args, **kwargs)
        with patch.object(signal, "welch", capture):
            self.helper(raw)
        self.assertEqual(len(calls), 1)
        np.testing.assert_array_equal(calls[0], expected)
        np.testing.assert_array_equal(raw.get_data(), before)

    def test_only_active_bad_channels_are_dropped_historical_interpolated_channels_remain(self):
        raw = recording(channels=3)
        raw.info["bads"] = ["F4"]
        parameters = {"bad_channels": ["F3"], "ICA_bad_channels_preserved": ["C3"],
                      "REST_channels_interpolated": ["F3", "C3"]}
        before, previous_parameters = raw.get_data().copy(), copy.deepcopy(parameters)
        _, _, _, diagnostics = self.helper(raw, parameters)
        self.assertEqual([r["channel"] for r in diagnostics["channels"]], ["F3", "C3"])
        self.assertEqual(raw.info["bads"], ["F4"])
        np.testing.assert_array_equal(raw.get_data(), before)
        self.assertEqual(parameters, previous_parameters)

    def test_one_failed_fit_does_not_discard_other_channels(self):
        raw = recording(channels=3)
        original_fit = FOOOF.fit
        seen = []
        def fail_second(instance, *args, **kwargs):
            seen.append(True)
            if len(seen) == 2:
                raise ValueError("synthetic fit failure")
            return original_fit(instance, *args, **kwargs)
        with patch.object(FOOOF, "fit", fail_second):
            metrics, diagnostics = self.spectral(raw)
        self.assertEqual(diagnostics["status"], "partial")
        self.assertEqual([r["fit_ok"] for r in diagnostics["channels"]], [True, False, True])
        valid = [r for r in diagnostics["channels"] if r["fit_ok"]]
        self.assertAlmostEqual(metrics["fooof|offset"], np.mean([r["intercept"] for r in valid]), places=12)
        self.assertIn("synthetic fit failure", str(diagnostics))
        self.assertIsNone(diagnostics["channels"][1].get("intercept"))

    def test_corrected_power_uses_native_psd_background_and_microvolt_squared_output(self):
        raw = recording(fs=512.)
        frequencies, psd, background, diagnostics = self.helper(raw)
        valid = [i for i, row in enumerate(diagnostics["channels"]) if row["fit_ok"]]
        metrics, _ = self.spectral(raw, selected=["corrected_power"])
        corrected = (psd[valid]-background[valid]).mean(axis=0)*1e12
        bands = {"delta": (1., 4.), "theta": (4., 8.), "alpha": (8., 13.), "beta": (13., 30.), "gamma": (30., 40.)}
        for name, (lo, hi) in bands.items():
            grid = np.r_[lo, frequencies[(frequencies > lo) & (frequencies < hi)], hi]
            expected = np.trapz(np.interp(grid, frequencies, corrected), grid)
            self.assertAlmostEqual(metrics["corrected_power|"+name], expected, places=11)

    def test_native_grid_does_not_extrapolate_uncovered_delta_band(self):
        # Native Fs=2048 / Welch1024 gives a first positive bin at2Hz.
        metrics, diagnostics = self.spectral(recording(fs=2048., channels=1),
                                               selected=["aperiodic", "corrected_power", "peaks"])
        self.assertIsNone(metrics["corrected_power|delta"])
        self.assertIsNone(metrics["peak_cf|delta"])
        self.assertIsNotNone(metrics["corrected_power|alpha"])
        self.assertEqual(diagnostics["status"], "partial")
        self.assertIn("no extrapolation", diagnostics["missing_reasons"]["corrected_power|delta"])

    def test_save_false_does_not_write_and_save_true_exports_channel_schema(self):
        raw = recording()
        before = raw.get_data().copy()
        with tempfile.TemporaryDirectory(prefix="rest-fooof-tee-") as temporary:
            target = Path(temporary)/"new-output"
            result, _ = self.api["extractRestFeatures"](raw, {}, target, "SYN", spectral=["fooof_aperiodic"], save=False)
            self.assertFalse(target.exists())
            self.assertEqual(result["files"], {})
            self.assertEqual(result["method_version"], "rest-selected-1.6")
            saved, parameters = self.api["extractRestFeatures"](raw, {}, target, "SYN", spectral=["fooof_aperiodic"], save=True)
            path = Path(saved["files"]["fooof_channels_csv"])
            self.assertEqual(path, target/"5.Extra"/"FE"/"SYN_REST_fooof_channels.csv")
            self.assertEqual(parameters["REST_fooof_channels_csv"], str(path))
            with path.open(encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                columns, rows = reader.fieldnames, list(reader)
            self.assertEqual(set(columns), set(TEP_COLUMNS+["status", "reason"]))
            self.assertEqual(len(rows), len(raw.ch_names))
            self.assertEqual([r["channel"] for r in rows], raw.ch_names)
            self.assertAlmostEqual(float(rows[0]["intercept"]), saved["diagnostics"]["spectral"]["channels"][0]["intercept"], places=12)
            summary = json.loads(Path(saved["files"]["summary_json"]).read_text(encoding="utf-8"))
            self.assertEqual(summary, saved)
        np.testing.assert_array_equal(raw.get_data(), before)


if __name__ == "__main__":
    unittest.main(verbosity=2)
