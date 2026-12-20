"""Exercise TEP notebook routing and rejection IDs at recording boundaries."""
import ast
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import pickle
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import mne
import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [str(SCRIPTS), *sys.path]):
    from tep.restart import reuse_rejections


class TrialRejectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Exercise the actual pipeline functions without opening the Qt backend.
        source = SCRIPTS / "tep" / "tmspath_utils.py"
        names = {"clean_trials_channels", "prepare_epochs", "_trial_browser_scalings",
                 "_manual_trial_preview"}
        defs = [n for n in ast.parse(source.read_bytes()).body
                if isinstance(n, ast.FunctionDef) and n.name in names]
        assert len(defs) == len(names)
        cls.fn = dict(mne=mne, np=np, Path=Path, json=json, pickle=pickle,
                      basicPlots=lambda *a, **k: None,
                      compute_condition_number_epochs_average=lambda ep: 1.0)
        exec(compile(ast.Module(body=defs, type_ignores=[]), str(source), "exec"), cls.fn)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        (self.directory / "7.pkls").mkdir()
        info = mne.create_info(["F3", "F4", "Cz", "Pz"], 200., "eeg")
        data = np.random.default_rng(42).standard_normal((4, 6000)) * 1e-6
        self.raw = mne.io.RawArray(data, info, verbose=False)
        # Event 0 is too close to the start. Event 4 fits the short preview but
        # fails the unchanged eligibility window. Only IDs 1, 2 and 3 are eligible.
        self.events = np.array([[s, 0, 1] for s in (15, 400, 1800, 3200, 5400)])
        self.pars = dict(subject="EXAMPLE", hemispheric_stimulation="SX", l_freq=0.1,
                         h_freq=45, r_sfreq=200, epochs_timewindow_min=-.4,
                         epochs_timewindow_max=.4, do_chan_trials_selection_automatic=False)

    def clean(self, params):
        with redirect_stdout(io.StringIO()), mne.utils.use_log_level("ERROR"):
            return self.fn["clean_trials_channels"](self.raw, self.events, params,
                                                     self.directory, "EXAMPLE")

    def test_manual_changes_replay_by_event_id_and_reach_final_epochs(self):
        def review(epochs, **kw):
            self.assertEqual(epochs.selection.tolist(), [1, 2, 3])
            epochs.info["bads"] = ["F4"]
            epochs.drop([1], reason="USER")  # row 1 is event 2

        with patch.object(mne.BaseEpochs, "plot", review):
            manual, saved = self.clean(dict(self.pars))
        self.assertEqual(saved["bad_trials"], [2])
        self.assertEqual(saved["retained_trial_ids"], [1, 3])
        restored = reuse_rejections(self.pars, self.directory / "EXAMPLE_pars.json")
        with patch.object(mne.BaseEpochs, "plot", side_effect=AssertionError("Unexpected GUI")):
            replay, params = self.clean(restored)
        self.assertEqual(replay.info["bads"], ["F4"])
        np.testing.assert_array_equal(replay.events, manual.events)
        np.testing.assert_array_equal(replay.get_data(copy=True), manual.get_data(copy=True))
        with redirect_stdout(io.StringIO()), mne.utils.use_log_level("ERROR"):
            epochs, p = self.fn["prepare_epochs"](self.raw, self.events, replay, params,
                                                   self.directory, "EXAMPLE")
            manual_epochs, _ = self.fn["prepare_epochs"](self.raw, self.events, manual, saved,
                                                          self.directory, "EXAMPLE")
        self.assertEqual((epochs.tmin, epochs.tmax), (-.4, .4))
        np.testing.assert_array_equal(epochs.get_data(copy=True), manual_epochs.get_data(copy=True))
        self.assertEqual(p["epochs_final_trial_ids"], [1, 3])
        np.testing.assert_array_equal(epochs.events, self.events[[1, 3]])

    def test_preview_keeps_high_frequencies_out_of_analysis_decisions(self):
        # A broadband-only oscillation is visible in review while the 45 Hz
        # rejection trace remains unchanged for a fixed decision.
        sfreq = 1000.
        samples = np.arange(24000) / sfreq
        tone = 10e-6 * np.sin(2 * np.pi * 125. * samples)
        info = mne.create_info(["F3", "F4", "Cz", "Pz"], sfreq, "eeg")
        self.raw = mne.io.RawArray(np.array([tone, -tone, tone, -tone]), info, verbose=False)
        self.events = np.array([[s, 0, 1] for s in (3500, 6500, 9500, 12500)])
        original = self.raw.get_data()
        outputs = []
        for freq in (250., 175.):
            def review(view, **kw):
                self.assertEqual(view.info["lowpass"], freq)
                self.assertEqual((view.tmin, view.tmax), (-0.8, 0.8))
                self.assertEqual(view.info["sfreq"], sfreq)
                self.assertEqual(len(view.times), 1601)
                self.assertGreater(np.std(view.get_data(copy=True)[1, 0]), 5e-6)
                view.info["bads"] = ["F4"]
                view.drop([2], reason="USER")

            with patch.object(mne.BaseEpochs, "plot", review):
                kept, p = self.clean(dict(self.pars, broad_band_h_freq=freq, r_sfreq=1000))
            self.assertEqual(kept.info["lowpass"], 45.)
            self.assertLess(np.std(kept.get_data(copy=True)[1, 0]), 0.3e-6)
            self.assertEqual(p["trial_preview"]["passband_hz"], [0.1, freq])
            self.assertEqual(p["trial_preview"]["event_ids"], [0, 1, 2, 3])
            self.assertEqual(kept.selection.tolist(), [0, 1, 3])
            self.assertEqual(kept.info["bads"], ["F4"])
            np.testing.assert_array_equal(original, self.raw.get_data())
            outputs.append(kept.get_data(copy=True))
        np.testing.assert_array_equal(*outputs)

    def test_standard_preview_is_an_independent_copy_without_filtering_twice(self):
        with mne.utils.use_log_level("ERROR"):
            raw = self.raw.copy().filter(0.1, 75., method="iir")
            eligible = mne.Epochs(raw, self.events, tmin=-.8, tmax=8., preload=True)
            data = raw.get_data()
            with patch.object(mne.io.BaseRaw, "filter", side_effect=AssertionError("Double filtering")):
                view = self.fn["_manual_trial_preview"](
                    raw, self.events, eligible, dict(self.pars, broad_band_h_freq=75.),
                    raw_is_broadband=True)
            self.assertEqual(view.selection.tolist(), [1, 2, 3])
            self.assertEqual((view.tmin, view.tmax), (-.8, .8))
            self.assertEqual(view.info["lowpass"], 75.)
            view.drop([1], reason="USER")
            view.info["bads"] = ["Cz"]
            self.assertEqual(eligible.selection.tolist(), [1, 2, 3])
            self.assertEqual(eligible.info["bads"], [])
            np.testing.assert_array_equal(raw.get_data(), data)

    def test_choice_changes_only_the_display_with_fixed_decisions(self):
        sfreq = 1000.
        samples = np.arange(24000) / sfreq
        burst = 10e-6 * np.sin(2 * np.pi * 125. * samples)
        info = mne.create_info(["F3", "F4", "Cz", "Pz"], sfreq, "eeg")
        raw = mne.io.RawArray(np.array([burst, -burst, burst, -burst]), info, verbose=False)
        raw.filter(.1, 250., method="iir", verbose=False)
        events = np.array([[s, 0, 1] for s in (3500, 6500, 9500, 12500)])
        original = raw.get_data()
        outputs = []
        for cutoff in (250, 45):
            cfg = dict(self.pars, broad_band_h_freq=250, trial_preview_h_freq=cutoff)
            def review(view, **kwargs):
                self.assertIn(f"TEP trial review | 0.1–{cutoff} Hz", kwargs["title"])
                self.assertEqual(view.info["lowpass"], cutoff)
                self.assertEqual((view.tmin, view.tmax), (-.8, .8))
                self.assertEqual(view.selection.tolist(), [0, 1, 2, 3])
                amplitude = np.std(view.get_data(copy=False)[1, 0])
                if cutoff == 250:
                    self.assertGreater(amplitude, 5e-6)
                else:
                    self.assertLess(amplitude, .3e-6)
                view.info["bads"] = ["F4"]
                view.drop([2], reason="USER")
            with redirect_stdout(io.StringIO()), mne.utils.use_log_level("ERROR"), \
                    patch.object(mne.BaseEpochs, "plot", review):
                kept, p = self.fn["clean_trials_channels"](
                    raw, events, cfg, self.directory, "EXAMPLE", raw_is_broadband=True)
                final, p = self.fn["prepare_epochs"](raw, events, kept, p, self.directory, "EXAMPLE")
            self.assertEqual(p["trial_preview"]["passband_hz"], [.1, cutoff])
            self.assertEqual((p["broad_band_h_freq"], p["h_freq"]), (250, 45))
            self.assertEqual(final.selection.tolist(), [0, 1, 3])
            self.assertEqual(final.info["bads"], ["F4"])
            np.testing.assert_array_equal(original, raw.get_data())
            outputs.append(final.get_data(copy=True))
        np.testing.assert_array_equal(*outputs)

    def test_reject_unsupported_preview_settings(self):
        for value in (None, "45", 0, 90, True, 500, float("nan")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "45 or 250"):
                self.fn["_manual_trial_preview"](
                    self.raw, self.events, None, dict(self.pars, trial_preview_h_freq=value),
                    raw_is_broadband=True)
        with self.assertRaisesRegex(ValueError, "broad_band_h_freq"):
            self.fn["_manual_trial_preview"](
                self.raw, self.events, None,
                dict(self.pars, trial_preview_h_freq=250, broad_band_h_freq=45),
                raw_is_broadband=True)

    def test_automatic_selection_skips_browser_and_preview(self):
        with patch.dict(self.fn, _manual_trial_preview=Mock(side_effect=AssertionError("Preview"))):
            with patch.object(mne.BaseEpochs, "plot", side_effect=AssertionError("Browser")):
                _, params = self.clean(dict(self.pars, do_chan_trials_selection_automatic=True,
                                            trial_preview={"event_ids": [99]}))
        self.assertNotIn("trial_preview", params)

    def test_automatic_rejection_records_original_ids(self):
        kept, p = self.clean(dict(self.pars, do_chan_trials_selection_automatic=True))
        self.assertEqual(sorted(p["bad_trials"] + kept.selection.tolist()), [1, 2, 3])
        self.assertEqual(len(p["bad_trials"]), 2)

    def test_retries_do_not_bypass_event_validation(self):
        for key in ("samples", "codes"):
            cfg = dict(self.pars, reuse_trial_decisions=True)
            cfg["expected_event_" + key] = [9] * len(self.events)
            for attempt in range(2):
                with self.subTest(key=key, attempt=attempt), self.assertRaisesRegex(
                        ValueError, "different event " + key):
                    self.clean(cfg)

    def test_reject_incompatible_events_and_missing_channels(self):
        for changes in ({"expected_event_codes": [2]*5}, {"expected_event_samples": [1]*5},
                        {"bad_trials": [0]}, {"bad_channels": ["UNKNOWN"]},
                        {"bad_trials": [1, 2, 3]}, {"do_chan_trials_selection_automatic": True}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.clean(dict(self.pars, reuse_trial_decisions=True, **changes))


class WorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path, = SCRIPTS.glob("*_TEP_*.ipynb")
        cls.cells = ["".join(c["source"]) for c in json.loads(path.read_bytes())["cells"]
                     if c["cell_type"] == "code"]

    def stage(self, ns, marker):
        source, = [cell for cell in self.cells if marker in cell]
        with redirect_stdout(io.StringIO()):
            exec(compile(source, marker, "exec"), ns)

    def test_standard_preprocesses_raw_without_loading_old_decisions(self):
        ns = dict(date="today", start_time=0, tmsu=Mock())
        self.stage(ns, "detrendType=")
        cfg = ns["json_data"]
        self.assertEqual(cfg["trial_preview_h_freq"], 250)
        self.assertEqual(cfg["broad_band_h_freq"], 250)
        self.assertEqual(cfg["h_freq"], 45)
        loaded = dict(cfg, sfreq=4096)
        tmsu = ns["tmsu"]
        tmsu.setup_tep_analysis.return_value = (cfg, Path("new"), "EXAMPLE", "record", "out")
        tmsu.load_and_prepare_raw_data.return_value = ("raw", "events", loaded)
        tmsu.computeBasicSteps.return_value = (None, None, "epochs", None, loaded)
        for name in ("setup_tep_analysis", "load_and_prepare_raw_data", "computeBasicSteps"):
            self.stage(ns, "tmsu." + name + "(")
            getattr(tmsu, name).assert_called_once()
        self.assertIs(tmsu.computeBasicSteps.call_args.args[2], loaded)
        self.assertEqual(ns["detrendedEpochs"], "epochs")
        for key in ("restart_pkl", "restart_params", "restart_output_parent", "rejection_params"):
            self.assertNotIn(key, ns)
        self.assertFalse(any("load_restart" in cell for cell in self.cells))


if __name__ == "__main__":
    unittest.main()
