"""Report61 should keep all 61 keys when connectivity is unavailable."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rest import rest61_nov as nov, rest61_pipeline as report


class Report61ConnectivityTests(unittest.TestCase):
    def setUp(self):
        self.keys = report.protocol()["candidate_features"]
        self.conn = {key for key in self.keys if key.startswith("conn|")}
        self.names = [members[0] for members in nov.ROIS.values()]

    def test_not_enough_epochs_keeps_all_keys_without_imputation(self):
        for count in (0, 8, 9):
            with self.subTest(count=count):
                # Each separate 16-second run yields one usable 8-second epoch.
                runs = [(20*i*nov.FS, (20*i+16)*nov.FS) for i in range(count)]
                result, qc = nov._connectivity(Mock(), self.names, runs)
                self.assertEqual(qc["status"], "insufficient_epochs")
                self.assertEqual(qc["candidate_epochs"], count)
                self.assertEqual(qc["required_epochs"], 10)
                self.assertEqual(qc["n_epochs"], 0)
                self.assertEqual(result, dict.fromkeys(self.conn))
                values = dict.fromkeys(self.keys, 0.0)
                values.update(result)
                spectral, reasons = report._missing_reasons(values, qc)
                self.assertFalse(spectral)
                self.assertEqual(reasons, dict.fromkeys(self.conn, qc["reason"]))
                self.assertEqual(sum(v is not None for v in values.values()), 41)

    def test_empty_roi_has_specific_reason_even_with_ten_epochs(self):
        result, qc = nov._connectivity(Mock(), self.names[1:], [(0, 88*nov.FS)])
        self.assertEqual(result, dict.fromkeys(self.conn))
        self.assertEqual(qc["candidate_epochs"], 10)
        self.assertEqual(qc["status"], "missing_roi")
        self.assertIn(next(iter(nov.ROIS)), qc["reason"])

    def test_ten_epochs_reach_estimator_and_unrelated_errors_propagate(self):
        raw = Mock()
        raw.get_data.return_value = np.zeros((len(self.names), 88*nov.FS))
        with patch.object(nov.mc, "spectral_connectivity_epochs",
                          side_effect=ValueError("estimator error")) as estimator:
            with self.assertRaisesRegex(ValueError, "estimator error"):
                nov._connectivity(raw, self.names, [(0, 88*nov.FS)])
            self.assertEqual(estimator.call_args.args[0].shape[0], 10)

    def test_peak_and_connectivity_reasons_are_separate(self):
        values, qc = nov._connectivity(Mock(), self.names, [])
        values["peak_pw|gamma"] = None
        spectral, conn = report._missing_reasons(values, qc)
        self.assertEqual(set(spectral), {"peak_pw|gamma"})
        self.assertEqual(set(conn), self.conn)
        self.assertNotEqual(spectral["peak_pw|gamma"], qc["reason"])

    def test_unexplained_or_partial_blocks_still_fail(self):
        values, qc = nov._connectivity(Mock(), self.names, [])
        with self.assertRaises(ValueError):
            report._missing_reasons(values, {})
        with self.assertRaises(ValueError):
            report._missing_reasons({**values, "fooof|offset": None}, qc)
        values[next(iter(self.conn))] = 0.0
        with self.assertRaises(ValueError):
            report._missing_reasons(values, qc)


if __name__ == "__main__":
    unittest.main()
