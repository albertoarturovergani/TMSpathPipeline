"""Session routing with synthetic filenames only, no patient records or live dialogs."""
import ast
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

SCRIPTS = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [str(SCRIPTS), *sys.path]):
    from tep import session_setup as setup


class SessionSetupTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.subject = self.root / "SUB001"
        self.subject.mkdir()
        self.session = self.root / "L'équipe 1" / "session 2"
        self.session.mkdir(parents=True)
        self.out = self.root / "output folder"
        self.out.mkdir()
        self.config = dict(subject="SUB001", mainDir=str(self.out), inputDir=str(self.session),
                           sourceData="MAYER", dataType="ASCII", hemispheric_stimulation="SX")

    def pair(self, stem, folder=None):
        edf = (folder or self.session) / (stem + ".EDF")
        edf.write_bytes(b"EDF")
        edf.with_suffix(".asc").write_bytes(b"ASCII")
        return edf

    def test_batch_legacy_json_and_modern_keys(self):
        for suffix in ("EMISFEROSX", "EMISFERODX", "REST", "POST", "SHAM", "EMISFEROSX_POST", "EMISFERODXSHAM"):
            self.pair("SUB001" + suffix, self.subject)
        with patch.object(setup, "_QtDialogs", side_effect=AssertionError("Unexpected Qt")):
            for side, seeds in (("SX", ["AF3", "F3", "Fz", "FC1"]), ("DX", ["Fz", "AF4", "F4", "FC2"])):
                for key in ("emispheric_stimulation", "hemispheric_stimulation"):
                    with self.subTest(side=side, key=key):
                        cfg = json.loads(json.dumps({"subject": "sub001", "mainDir": str(self.root),
                                                    key: side.lower()}))
                        result = setup.resolve_tep_session(cfg)
                        self.assertEqual(result["hemispheric_stimulation"], side)
                        self.assertEqual(result["emispheric_stimulation"], side)
                        self.assertEqual(result["seedChans"], seeds)
                        self.assertEqual(result["seedChans_requested"], seeds)
                        self.assertEqual(result["input_file_stem"], str(self.subject / ("SUB001EMISFERO" + side)))
                        self.assertEqual(json.loads(json.dumps(result)), result)

    def test_sides_and_conflicts(self):
        self.assertEqual(setup.normalize_tep_side({"hemisphere": "sinistra"}), "SX")
        self.assertEqual(setup.normalize_tep_side({"stimulation_side": "R"}), "DX")
        self.assertEqual(setup.normalize_tep_side(dict(self.config, emispheric_stimulation="left")), "SX")
        for cfg in ({}, {"hemispheric_stimulation": "unknown"}, dict(self.config, emispheric_stimulation="DX"),
                    dict(self.config, stimulation_side="right")):
            with self.subTest(cfg=cfg), self.assertRaises(ValueError):
                setup.normalize_tep_side(cfg)

    def test_separate_locations_underscores_and_explicit_output(self):
        edf = self.pair("SUB001_EMISFERO_SX")
        self.pair("SUB001_EMISFERO_DX")
        self.pair("SUB002_EMISFERO_SX")
        experiment = str(self.out / "custom")
        cfg = dict(self.config, experiment_dir=experiment, seedChans=["FC2"], seedChans_bad=["FC2"])
        original = dict(cfg)
        result = setup.resolve_tep_session(cfg)
        self.assertEqual(cfg, original)
        self.assertEqual(result["experiment_dir"], experiment)
        self.assertEqual(result["mainDir"], str(self.out))
        self.assertEqual(result["input_file"], str(edf))
        self.assertEqual(result["ascii_file"], str(edf.with_suffix(".asc")))
        self.assertNotIn("seedChans_bad", result)
        self.assertNotIn("FC2", result["seedChans"])
        self.assertFalse(Path(experiment).exists())

    def test_ambiguous_names_never_selected_by_order(self):
        a = self.pair("SUB001_EMISFERO_SX")
        b = self.pair("SUB001EMISFEROSX")
        with self.assertRaisesRegex(ValueError, "input_file"):
            setup.resolve_tep_session(self.config)
        for choice in (a, a.with_suffix(".asc"), b):
            chosen = setup.resolve_tep_session(dict(self.config, input_file=choice.name))
            self.assertEqual(Path(chosen["input_file"]).stem, choice.stem)
        self.assertEqual(a.read_bytes(), b"EDF")
        self.assertEqual(a.with_suffix(".asc").read_bytes(), b"ASCII")
        self.assertFalse(list(self.out.iterdir()))

    def test_missing_partner_and_explicit_wrong_side(self):
        (self.session / "SUB001EMISFEROSX.EDF").touch()
        with self.assertRaisesRegex(FileNotFoundError, "ASCII"):
            setup.resolve_tep_session(self.config)
        for title in ("SUB001EMISFERODX", "SUB001_EMISFERO_DX", "SUB002EMISFEROSX", "SUB001_REST",
                      "SUB001DX", "SUB001EMISFEROSXPOST", "SUB001EMISFERODXsession"):
            path = self.pair(title)
            with self.subTest(path=path), self.assertRaises(ValueError):
                setup.resolve_tep_session(dict(self.config, input_file=str(path)))

    def test_brainvision_arbitrary_stems_and_suffix_case(self):
        path = self.session / "London participant.session.1.VHDR"
        path.touch()
        for source in ("Chalfont", "UNIMI"):
            cfg = dict(self.config, dataType="VHDR", sourceData=source)
            result = setup.resolve_tep_session(cfg)
            self.assertEqual(result["input_file"], str(path))
            self.assertEqual(result["input_file_stem"], str(path.with_suffix("")))
            self.assertNotIn("ascii_file", result)
        other = self.session / "SUB002_run-1.vhdr"
        other.touch()
        with self.assertRaisesRegex(ValueError, "input_file"):
            setup.resolve_tep_session(dict(cfg, input_file=str(other)))
        (self.session / "second.vhdr").touch()
        with self.assertRaisesRegex(ValueError, "input_file"):
            setup.resolve_tep_session(cfg)
        chosen = setup.resolve_tep_session(dict(cfg, inputDir=None, input_file=str(path)))
        self.assertEqual(chosen["inputDir"], str(self.session))

    def test_unimi_and_sims(self):
        (self.session / "trial.edf").touch()
        asc = self.session / "trial.ASC"
        asc.touch()
        r = setup.resolve_tep_session(dict(self.config, sourceData="UNIMI"))
        self.assertEqual(r["ascii_file"], str(asc))
        (self.out / "OTHER.fif").touch()
        with self.assertRaises(FileNotFoundError):
            setup.resolve_tep_session(dict(self.config, sourceData="SIMS", inputDir=None))
        fif = self.out / "SUB001.fif"
        fif.touch()
        sims = setup.resolve_tep_session(dict(self.config, sourceData="SIMS", inputDir=None))
        self.assertEqual(sims["input_file"], str(fif))
        self.assertEqual(sims["dataType"], "FIF")

    def test_ignore_stale_generated_output_and_roi(self):
        self.pair("SUB001EMISFEROSX")
        old = str(self.out / "old run")
        cfg = dict(self.config, analysis_id="old run", output_directory=old, experiment_dir=old,
                   seedChans_missing=["F3"], channels_interpolated_after_ica=["F3"])
        result = setup.resolve_tep_session(cfg)
        for key in ("analysis_id", "output_directory", "experiment_dir", "seedChans_missing",
                    "channels_interpolated_after_ica"):
            self.assertNotIn(key, result)

    def test_dialog_inputs_take_precedence_and_choose_a_recording(self):
        self.pair("SUB001EMISFERODX")
        selected = self.pair("SUB001_EMISFERO_DX")
        ui = Mock()
        ui.directory.side_effect = [self.subject, self.session, self.out]
        ui.choice.side_effect = ["DX", selected.name]
        result = setup.resolve_tep_session(
            dict(self.config, subject="OLD", use_session_dialogs=True, input_file="stale.EDF"),
            dialogs=ui)
        self.assertEqual(result["subject"], "SUB001")
        self.assertEqual(result["input_file"], str(selected))
        self.assertEqual(result["mainDir"], str(self.out))
        self.assertEqual(result["hemispheric_stimulation"], "DX")
        self.assertEqual(result["seedChans"], ["Fz", "AF4", "F4", "FC2"])
        self.assertEqual(ui.directory.call_count, 3)
        self.assertEqual(ui.choice.call_count, 2)

    def test_cancel_any_dialog_before_writes(self):
        self.pair("SUB001EMISFEROSX")
        self.pair("SUB001_EMISFERO_SX")
        before = sorted(self.root.rglob("*"))
        for index in range(5):
            answers = [self.subject, self.session, self.out, "SX", "SUB001EMISFEROSX.EDF"]
            answers[index] = ""
            ui = Mock()
            ui.directory.side_effect = answers[:3]
            ui.choice.side_effect = answers[3:]
            cfg = dict(self.config, use_session_dialogs=True)
            with self.subTest(index=index), self.assertRaises(setup.SessionCancelled):
                setup.resolve_tep_session(cfg, dialogs=ui)
            self.assertEqual(sorted(self.root.rglob("*")), before)
            self.assertEqual(cfg, dict(self.config, use_session_dialogs=True))

    def test_qt_wrapper_reuses_running_application(self):
        widgets = Mock()
        widgets.QFileDialog.getExistingDirectory.side_effect = [str(self.subject), str(self.session),
                                                               str(self.out)]
        widgets.QInputDialog.getItem.return_value = ("DX", True)
        self.pair("SUB001EMISFERODX")
        with patch.dict(sys.modules, {"PyQt5": Mock(QtWidgets=widgets)}):
            result = setup.resolve_tep_session(dict(self.config, use_session_dialogs=True))
            self.assertEqual(result["hemispheric_stimulation"], "DX")
            widgets.QApplication.assert_not_called()
            self.assertEqual(widgets.QFileDialog.getExistingDirectory.call_count, 3)
            widgets.QInputDialog.getItem.return_value = ("SX", False)
            self.assertIsNone(setup._QtDialogs().choice("Lato", ["SX", "DX"]))

    def test_pipeline_setup_routes_and_preserves_sessions(self):
        # Load the actual notebook entry points without starting GUI backends.
        path = SCRIPTS / "tep" / "tmspath_utils.py"
        names = {"setup_tep_analysis", "directorySetup", "make_json_serializable",
                 "load_pipeline_version"}
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        body = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name in names]
        namespace = {"__file__": str(path), "Path": Path}
        exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), namespace)
        start = namespace["setup_tep_analysis"]
        source = self.pair("SUB001_EMISFERO_SX")
        inputs = {p: p.read_bytes() for p in self.session.iterdir()}
        with patch.object(sys, "path", [str(SCRIPTS), *sys.path]), redirect_stdout(io.StringIO()):
            with patch.object(setup, "_QtDialogs") as gui:
                gui.return_value.directory.return_value = ""
                with self.assertRaises(setup.SessionCancelled):
                    start(dict(self.config, use_session_dialogs=True))
                self.assertFalse(list(self.out.iterdir()))
            with self.assertRaises(ValueError):
                start(dict(self.config, emispheric_stimulation="DX"))
            self.assertFalse(list(self.out.iterdir()))
            explicit = self.out / "custom run"
            params, folder, subject, stem, _ = start(dict(self.config, experiment_dir=str(explicit)))
            self.assertEqual(folder, explicit)
            self.assertEqual(subject, "SUB001")
            self.assertEqual(stem, str(source.with_suffix("")))
            report = folder / "SUB001_pars.json"
            original = report.read_bytes()
            saved = json.loads(original)
            self.assertEqual(saved["input_file"], str(source))
            self.assertEqual(saved["ascii_file"], str(source.with_suffix(".asc")))
            self.assertEqual(saved["hemispheric_stimulation"], "SX")
            self.assertEqual(saved["emispheric_stimulation"], "SX")
            self.assertEqual(saved["seedChans_requested"], ["AF3", "F3", "Fz", "FC1"])
            self.assertEqual(saved["output_directory"], str(explicit))
            # Reusing a resolved config is a new run, even inside the same second.
            _, fresh, *_ = start(params)
            _, again, *_ = start(params)
            self.assertNotEqual(fresh, again)
            self.assertEqual(fresh.parent, self.out / subject)
            self.assertEqual(again.parent, self.out / subject)
            self.assertEqual(report.read_bytes(), original)
        self.assertEqual(inputs, {p: p.read_bytes() for p in self.session.iterdir()})

    def test_invalid_routing_never_creates_output(self):
        for override in (dict(subject="../other"), dict(subject=""), dict(dataType="VHDR"),
                         dict(sourceData="Unknown"), dict(use_session_dialogs="False")):
            with self.subTest(override=override), self.assertRaises(ValueError):
                setup.resolve_tep_session({**self.config, **override})
        self.assertFalse(list(self.out.iterdir()))


if __name__ == "__main__":
    unittest.main()
