"""Synthetic MNE epochs only. The GUI and patient data are never loaded."""
import hashlib
import json
from pathlib import Path
import pickle
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mne
import numpy as np

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):
    from tep.restart import load_restart, record_restart, reuse_rejections


def _setup(params):
    root = Path(params["experiment_dir"])
    if list(root.iterdir()):
        raise AssertionError("Restart must target a new empty directory")
    (root / "4.postICA").mkdir()
    (root / "SYN001_pars.json").write_text(json.dumps(params), encoding="utf-8")
    return params, str(root), params["subject"]


class TepRestartTests(unittest.TestCase):
    def setUp(self):
        tree = tempfile.TemporaryDirectory()
        self.addCleanup(tree.cleanup)
        self.parent = Path(tree.name).resolve()
        self.source = self.parent / "SYN001" / "old session"
        self.pkl = self.source / "7.pkls" / "SYN001_detrendedEpochs.pkl"
        self.pkl.parent.mkdir(parents=True)
        self.json = self.source / "SYN001_pars.json"
        info = mne.create_info(["C3", "C4", "Fz"], 250., "eeg")
        info["bads"] = ["C3"]
        data = np.arange(60, dtype=float).reshape(4, 3, 5) * 1e-6
        self.epochs = mne.EpochsArray(data, info, verbose=False)[[0, 2]]
        self.pkl.write_bytes(pickle.dumps(self.epochs))
        self.params = dict(
            subject="SYN001", subject_id="SYN001", emispheric_stimulation="SX",
            recording_name="SYN001SX", analysis_id="old session", experiment_dir=str(self.source),
            input_file_stem="session_A", sourceData="MAYER", dataType="ASCII",
            intertrial_n_trials=4, sfreq=1000, r_sfreq=250, epochs_final_trials=2,
            ch_names=self.epochs.ch_names, epochs_final_ch_names=self.epochs.ch_names,
            bad_trials=[1, 3], bad_channels=["C3"], trial_event_samples=[0, 1, 2, 3],
            trial_event_codes=[1, 1, 1, 1], retained_trial_ids=[0, 2], epochs_final_trial_ids=[0, 2],
            do_ica=True, ICA_seed=42, do_pcist=True, do_fooof_features=False,
            do_tep_natural_frequency=True, do_features_extraction=True, pcist_baseline_sweep=True,
            ICA_timestamp="old", ICA_finalExcludedComponents=[0], PCIst=8, PCIst_baseline_sweep=[9],
            TEP_natural_frequency_hz=12, final_epochs_pkl="obsolete", postICA_dir="obsolete",
            feature_extraction_dir="obsolete", channels_interpolated_after_ica=["C3"],
        )
        self.assertIsNone(record_restart(self.params, self.pkl))
        self.write_json()
        self.enterContext(patch.dict(sys.modules, {"tep.tmspath_utils": SimpleNamespace(directorySetup=_setup)}))

    def write_json(self, **updates):
        self.json.write_text(json.dumps({**self.params, **updates}), encoding="utf-8")

    def test_restart_preserves_trials_and_does_not_overwrite(self):
        before = {p: p.read_bytes() for p in self.source.rglob("*") if p.is_file()}
        epochs, params, root, sub = load_restart(self.pkl)
        _, _, second, _ = load_restart(self.pkl)
        self.assertNotEqual(root, second)
        self.assertEqual(root.parent, self.source.parent)
        self.assertEqual({p: p.read_bytes() for p in self.source.rglob("*") if p.is_file()}, before)
        self.assertEqual(sub, "SYN001")
        self.assertEqual(params["analysis_id"], root.name)
        self.assertEqual(params["restart_source"]["params"], str(self.json))
        self.assertEqual(json.loads((root / self.json.name).read_bytes()), params)
        self.assertEqual(params["hemispheric_stimulation"], "SX")
        np.testing.assert_array_equal(epochs.selection, [0, 2])
        np.testing.assert_array_equal(epochs.get_data(), self.epochs.get_data())
        for field in ("do_features_extraction", "do_pcist", "ICA_seed", "do_fooof_features",
                      "do_tep_natural_frequency", "pcist_baseline_sweep", "bad_trials", "bad_channels"):
            self.assertEqual(self.params[field], params[field])
        for stale in ("ICA_timestamp", "ICA_finalExcludedComponents", "PCIst", "PCIst_baseline_sweep",
                      "TEP_natural_frequency_hz", "postICA_dir", "feature_extraction_dir",
                      "channels_interpolated_after_ica", "final_epochs_pkl"):
            self.assertNotIn(stale, params)

    def test_legacy_hashes_and_relocated_archive(self):
        checkpoint = self.params.pop("detrended_checkpoint")
        self.params.pop("do_features_extraction")
        self.write_json(
            do_standard_features=True, experiment_dir="Z:/old/staging",
            pkl_hashes={"7.pkls\\" + self.pkl.name: {"sha256": checkpoint["sha256"]}},
        )
        dest = self.parent / "risultati già verificati"
        _, params, root, _ = load_restart(self.pkl, self.json, output_parent=dest)
        self.assertEqual(root.parent, dest / "SYN001")
        self.assertTrue(params["do_features_extraction"])
        self.assertNotIn("pkl_hashes", params)

    def test_missing_ambiguous_and_explicit_json(self):
        self.json.unlink()
        with self.assertRaises(FileNotFoundError):
            load_restart(self.pkl)
        self.write_json()
        other = self.source / "SYN001_pars_old.json"
        other.write_bytes(self.json.read_bytes())
        with self.assertRaisesRegex(ValueError, "Multiple"):
            load_restart(self.pkl)
        self.assertEqual(load_restart(self.pkl, self.json)[3], "SYN001")
        outside = self.parent / self.json.name
        outside.write_bytes(self.json.read_bytes())
        with self.assertRaisesRegex(ValueError, "same analysis"):
            load_restart(self.pkl, outside)
        with self.assertRaisesRegex(ValueError, "outside"):
            load_restart(self.pkl, self.json, output_parent=self.source)

    def test_mismatch_refused_before_deserialization_or_output(self):
        root = self.parent / "never-created"
        with patch("pickle.load") as loader:
            for updates in (
                {"subject_id": "SYN002"}, {"analysis_id": "unrelated"},
                {"hemispheric_stimulation": "DX"}, {"recording_name": "SYN001DX"},
                {"detrended_checkpoint": None},
                {"pkl_hashes": {"7.pkls/" + self.pkl.name: {"sha256": "0" * 64}}},
            ):
                self.write_json(**updates)
                with self.subTest(updates=updates), self.assertRaises(ValueError):
                    load_restart(self.pkl, output_parent=root)
            self.write_json()
            self.pkl.write_bytes(self.pkl.read_bytes() + b"mismatch")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_restart(self.pkl, output_parent=root)
            loader.assert_not_called()
        self.assertFalse(root.exists())

    def test_hash_alone_does_not_override_epoch_checks(self):
        for updates in (
            {"r_sfreq": 255}, {"epochs_final_trials": 4}, {"epochs_final_trial_ids": [2, 0]},
            {"bad_channels": []}, {"bad_trials": [2]}, {"epochs_final_ch_names": ["C4", "C3", "Fz"]},
            {"retained_trial_ids": [2, 1]},
        ):
            self.write_json(**updates)
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                load_restart(self.pkl)
        self.pkl.write_bytes(pickle.dumps({"not": "epochs"}))
        self.write_json(detrended_checkpoint={**self.params["detrended_checkpoint"],
                                            "sha256": hashlib.sha256(self.pkl.read_bytes()).hexdigest()})
        with self.assertRaisesRegex(ValueError, "MNE"):
            load_restart(self.pkl)

    def test_meanwise_epoch(self):
        self.pkl.write_bytes(pickle.dumps(self.epochs[:1]))
        self.params["trials_wise"] = False
        record_restart(self.params, self.pkl)
        self.write_json()
        self.assertEqual(len(load_restart(self.pkl)[0]), 1)

    def test_reuse_only_decisions_and_expected_events(self):
        new = dict(subject="SYN001", hemispheric_stimulation="SX", input_file_stem="session_A",
                   bad_trials=[], bad_channels=[], do_chan_trials_selection_automatic=True,
                   do_ica_manualCheck=True, ICA_seed=67, intertrial_n_trials=4)
        self.write_json(bad_trials=[3], bad_channels=["C4"])
        result = reuse_rejections(new, self.json)
        self.assertTrue(result["reuse_trial_decisions"])
        self.assertFalse(result["do_chan_trials_selection_automatic"])
        self.assertEqual(result["bad_trials"], [3])
        self.assertEqual(result["bad_channels"], ["C4"])
        self.assertEqual(result["expected_event_samples"], [0, 1, 2, 3])
        self.assertEqual(result["expected_event_codes"], [1, 1, 1, 1])
        self.assertEqual(result["ICA_seed"], 67)
        self.assertTrue(result["do_ica_manualCheck"])
        self.assertEqual(new["bad_trials"], [])
        self.assertNotIn("PCIst", result)

    def test_reuse_rejects_mismatched_recordings_and_bad_indices(self):
        for changes in ({"subject_id": "SYN002"}, {"sourceData": "UNIMI"}, {"intertrial_n_trials": 5},
                        {"recording_name": "SYN001DX", "emispheric_stimulation": "DX"},
                        {"input_file_stem": "session_B"}, {"bad_trials": [4]},
                        {"bad_trials": [-1]}, {"bad_trials": [True]}, {"bad_channels": ["X"]}):
            self.write_json(**changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                reuse_rejections(self.params, self.json)


if __name__ == "__main__":
    unittest.main()
