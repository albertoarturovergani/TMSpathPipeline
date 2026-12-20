"""Offline TEP marker checks on synthetic EEG, including nonzero first_samp."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import mne
import numpy as np

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):
    from tep.triggers import inspect_triggers, select_events


class TriggerTests(unittest.TestCase):
    def setUp(self):
        self.events = np.array([[30, 0, 1], [41, 0, 1015], [53, 0, 1015], [64, 0, 1015]])
        self.mapping = {"segment": 1, "Response/R 15": 1015}

    def test_select_by_site_code_label_or_unique_tep(self):
        for options in (dict(default=1015), dict(requested="1015"),
                        dict(requested="Response/R 15", default=1128)):
            selected, info = select_events(self.events, self.mapping, **options)
            np.testing.assert_array_equal(selected, self.events[1:])
            self.assertEqual(info["counts"], {"1": 1, "1015": 3})
        selected, info = select_events(self.events, {"other": 1, "TEP": 1015})
        self.assertEqual(info["code"], 1015)

    def test_ambiguous_code_missing_events_and_duplicate_samples(self):
        for params in ({}, {"default": 1128}, {"requested": "invalid"}, {"requested": True}):
            with self.assertRaisesRegex(ValueError, "tep_trigger_code"):
                select_events(self.events, self.mapping, **params)
        with self.assertRaisesRegex(ValueError, "No events"):
            select_events(self.events[:0], {})
        self.events[-1, 0] = self.events[-2, 0]
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            select_events(self.events, self.mapping, default=1015)

    def test_marker_timing_browser_and_no_source_changes(self):
        import matplotlib
        matplotlib.use("Agg", force=True)
        eeg = np.zeros((2, 4000))
        samples = np.array([400, 1400, 2700])
        eeg[:, samples + 1] = 100e-6
        raw = mne.io.RawArray(eeg, mne.create_info(["C3", "C4"], 1000, "eeg"),
                              first_samp=200, verbose=False)
        raw.set_annotations(mne.Annotations([0.1, 0.4, 1.4, 2.7], 0, ["A", "TEP", "TEP", "TEP"]))
        mk = np.zeros(raw.n_times)
        mk[samples + 2] = 16
        params = dict(tep_show_trigger_browser=True)
        with tempfile.TemporaryDirectory() as tmp, patch.object(mne.io.BaseRaw, "plot") as browser:
            events = inspect_triggers(raw, params, tmp, "synthetic", marker=mk)
            check = params["tep_trigger_check"]
            np.testing.assert_array_equal(events[:, 0], samples + 200)
            self.assertEqual(check["ascii_mk"]["max_abs_offset_ms"], 2.)
            self.assertEqual(check["alignment"]["median_step_latency_ms"], 1.)
            self.assertEqual(check["alignment"]["valid_windows"], 3)
            self.assertEqual(len(browser.call_args.kwargs["events"]), 4)
            self.assertTrue((Path(tmp) / "1.basic" / "synthetic_trigger_check.png").is_file())
            params.update(tep_show_trigger_browser=False)
            shifted = inspect_triggers(raw, params, tmp, "synthetic", shift_samples=1)
            np.testing.assert_array_equal(shifted[:, 0], events[:, 0] + 1)
            browser.assert_called_once()
            json.dumps(params, allow_nan=False)
        np.testing.assert_array_equal(raw.get_data(), eeg)
        np.testing.assert_array_equal(mne.events_from_annotations(raw, verbose=False)[0][1:, 0],
                                      samples + 200)
