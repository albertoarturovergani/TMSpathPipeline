"""TEP seed handling on synthetic MNE epochs. No participant data or GUI required."""
import ast
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import mne
import numpy as np
import pandas as pd
from scipy.spatial.distance import euclidean
from scipy.stats import linregress


class TepRoiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import matplotlib
        matplotlib.use("Agg", force=True)
        module = Path(__file__).resolve().parents[1] / "tep" / "tmspath_utils.py"
        names = {"resolve_tep_seed_channels", "computeSlopes_v4", "computeTimeMasks",
                 "make_json_serializable",
                 "check_detrend_need", "computeFeatExtraction_v2", "compute_tep_natural_frequency"}
        tree = ast.parse(module.read_text(encoding="utf-8-sig"), str(module))
        body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
        cls.tep = dict(np=np, pd=pd, euclidean=euclidean, linregress=linregress, tqdm=iter)
        exec(compile(ast.Module(body=body, type_ignores=[]), str(module), "exec"), cls.tep)

    def setUp(self):
        names = ["Cz", "FC1", "Fz", "AF3", "F3"]
        info = mne.create_info(names, sfreq=250, ch_types="eeg")
        info.set_montage("standard_1020")
        # A monotonic signal in the offset window gives a well-defined slope.
        data = np.arange(1, 202) * (np.arange(10).reshape(2, 5, 1) + 1) * 1e-8
        self.epochs = mne.EpochsArray(data, info, tmin=-0.4, verbose=False)
        self.cfg = dict(seedChans=["AF3", "F3", "Fz", "FC1"],
                        detrend_minTimeWindowOffset=0.01, detrend_maxTimeWindowOffset=0.05)
        self.resolve = self.tep["resolve_tep_seed_channels"]

    def test_seed_order_and_unrelated_bads(self):
        self.epochs.info["bads"] = ["Cz"]
        original = self.cfg["seedChans"].copy()
        self.assertEqual(self.resolve(self.epochs, self.cfg), original)
        self.assertEqual(self.cfg["seedChans_requested"], original)
        self.assertEqual(self.cfg["seedChans_bad"], [])
        self.assertEqual(self.cfg["seedChans_missing"], [])

    def test_slope_centre_excludes_missing_and_flagged_seeds(self):
        self.epochs.drop_channels(["FC1"])
        self.epochs.info["bads"] = ["AF3"]
        self.cfg["bad_channels"] = ["F3"]
        with redirect_stdout(io.StringIO()) as output:
            slopes = self.tep["computeSlopes_v4"](self.epochs, self.cfg, None, "TEST")
        self.assertIn("Reduced TEP ROI", output.getvalue())
        self.assertEqual(self.cfg["seedChans"], ["Fz"])
        self.assertEqual(self.cfg["seedChans_missing"], ["FC1"])
        self.assertEqual(self.cfg["seedChans_bad"], ["AF3", "F3"])
        self.assertEqual(set(slopes["chan"]), set(self.epochs.ch_names))
        self.assertTrue(np.all(slopes.loc[slopes.chan == "Fz", "distanceFromSeed"] == 0))
        self.assertTrue(np.all(slopes.loc[slopes.chan != "Fz", "distanceFromSeed"] > 0))

    def test_no_valid_seed_stops_before_offset_analysis(self):
        self.epochs.drop_channels(["FC1", "Fz"])
        self.epochs.info["bads"] = ["F3", "AF3"]
        with self.assertRaisesRegex(ValueError, "No valid EEG channels in the TEP ROI"):
            self.tep["check_detrend_need"](self.epochs, self.cfg, None, "TEST")
        self.assertEqual(self.cfg["seedChans"], [])

    def test_rejected_seeds_stay_out_of_both_features_after_interpolation(self):
        self.epochs.info["bads"] = ["FC1"]
        with redirect_stdout(io.StringIO()):
            self.resolve(self.epochs, self.cfg)
        # Interpolation resets MNE flags. Also exercise a saved historical rejection.
        self.epochs.info["bads"] = []
        self.cfg["channels_interpolated_after_ica"] = ["AF3"]
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()), \
                patch("matplotlib.figure.Figure.savefig"):
            values, params = self.tep["computeFeatExtraction_v2"](self.epochs, self.cfg, folder, "TEST")
            saved = json.loads((Path(folder) / "TEST_pars.json").read_bytes())
            self.assertEqual(saved["seedChans_requested"], ["AF3", "F3", "Fz", "FC1"])
            self.assertEqual(saved["seedChans_bad"], ["AF3", "FC1"])
            self.assertEqual(saved["seedChans"], ["F3", "Fz"])
            _, params = self.tep["compute_tep_natural_frequency"](self.epochs, params, folder, "TEST", save=False)
        self.assertEqual(params["standard_features_seed_channels"], ["F3", "Fz"])
        self.assertEqual(params["TEP_natural_frequency_seed_channels"], ["F3", "Fz"])
        expected = self.epochs.copy().pick(["F3", "Fz"]).average().data.mean(axis=0) * 1e6
        mask = (self.epochs.times >= .01) & (self.epochs.times <= .3)
        self.assertAlmostEqual(values["energy_uV2"], np.mean(expected[mask] ** 2))


if __name__ == "__main__":
    unittest.main()
