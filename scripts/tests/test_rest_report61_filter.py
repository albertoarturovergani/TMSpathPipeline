"""Regression checks for the REST report61 source filter and analysis bands."""
import ast
import json
from pathlib import Path
import sys
import unittest


SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
from rest import rest61_pipeline as report


class Report61FilterTest(unittest.TestCase):
    def setUp(self):
        self.panel = report.protocol()
        self.params = dict(l_freq=0.1, h_freq=45.0, REST_final_l_freq=0.1,
                           REST_final_h_freq=45.0, REST_final_reference="average")

    def test_notebook_and_profile_agree(self):
        notebook = json.loads((SCRIPTS / "20261209_REST_v1.ipynb").read_bytes())
        values = {}
        for cell in notebook["cells"]:
            if cell["cell_type"] != "code" or "REST_feature_profile" not in "".join(cell["source"]):
                continue
            for node in ast.walk(ast.parse("".join(cell["source"]))):
                if not isinstance(node, ast.Dict):
                    continue
                for key, value in zip(node.keys, node.values):
                    if isinstance(key, ast.Constant) and key.value in ("l_freq", "h_freq", "REST_feature_profile"):
                        values[key.value] = ast.literal_eval(value)
        self.assertEqual(values, dict(l_freq=0.1, h_freq=45, REST_feature_profile="report61"))
        self.assertEqual(self.panel["source_signal_filter_hz"], [0.1, 45])
        self.assertEqual(self.panel["requested_eeg_filter"], [0.1, 45])
        self.assertEqual(self.panel["method_version"], report.METHOD)
        report._check_source_filter(self.params, self.panel)

    def test_previous_filter_or_inconsistent_source_requires_reprocessing(self):
        for changed in [dict(l_freq=0.5), dict(REST_final_l_freq=0.5),
                        dict(l_freq=0.5, REST_final_l_freq=0.5),
                        dict(REST_final_h_freq=40), dict(REST_final_reference="none")]:
            with self.subTest(changed=changed), self.assertRaisesRegex(ValueError, "Reprocess"):
                report._check_source_filter({**self.params, **changed}, self.panel)
        with self.assertRaises(ValueError):
            report._check_source_filter({}, self.panel)

    def test_analysis_bands_unchanged(self):
        self.assertEqual(len(set(self.panel["candidate_features"])), 61)
        for key in ["spectral_power_range_hz", "relative_power_denominator_hz",
                    "connectivity_analysis_bandpass_hz"]:
            self.assertEqual(self.panel[key], [1, 40])
        self.assertEqual(report.OPTIONS["spectral"]["fit_range"], [1, 40])


if __name__ == "__main__":
    unittest.main()
