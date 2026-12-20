"""Exercise the actual parameter cells with disposable recordings and a fake picker."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [str(SCRIPTS), *sys.path]):
    from common import subject_folder


class FolderSelectionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve() / "L'équipe 1" / "SUB002"
        self.root.mkdir(parents=True)
        self.both = self.root / "REST"
        self.both.mkdir()
        self.ns = {"date": "20000101", "start_time": 0, "Path": Path}
        self.picker = self.enterContext(patch.object(subject_folder, "_pick_directory"))
        self.picker.return_value = str(self.root)
        self.enterContext(patch.object(sys, "path", [str(SCRIPTS), *sys.path]))

    def pair(self, name, folder=None):
        edf = (folder or self.root) / f"{name}.EDF"
        edf.touch()
        edf.with_suffix(".asc").touch()
        return edf

    def params(self, kind, value=False, replacements=()):
        path, = SCRIPTS.glob(f"*_{kind}_*.ipynb")
        code, = ("".join(c["source"]) for c in json.loads(path.read_bytes())["cells"]
                 if c["cell_type"] == "code" and "json_data={" in "".join(c["source"]))
        self.assertTrue(code.startswith("open_file_gui = False"))
        code = code.replace("open_file_gui = False", f"open_file_gui = {value!r}", 1)
        for old, new in replacements:
            self.assertIn(old, code)
            code = code.replace(old, new)
        with redirect_stdout(io.StringIO()):
            exec(compile(code, str(path), "exec"), self.ns)
        return self.ns["json_data"]

    def test_default_paths_require_no_dialog(self):
        t = self.params("TEP")
        self.assertEqual((t["mainDir"], t["subject"]), ("../data", "SUB001"))
        self.assertEqual(t["trial_preview_h_freq"], 250)
        r = self.params("REST")
        self.assertEqual(Path(self.ns["fileName"]), Path("../data/SUB001/SUB001REST"))
        self.assertEqual(r["subject_id"], "SUB001")
        self.assertFalse(t["open_file_gui"] or r["open_file_gui"])
        self.picker.assert_not_called()

    def test_tep_uses_one_folder_and_configured_side(self):
        from tep.session_setup import resolve_tep_session
        for suffix in ("EMISFEROSX", "EMISFERODX", "POST", "REST", "SHAM"):
            self.pair("SUB002" + suffix)
        for side, seed in (("SX", "F3"), ("DX", "F4")):
            self.picker.reset_mock()
            t = self.params("TEP", True, [('"hemispheric_stimulation":"SX"',
                                           f'"hemispheric_stimulation":"{side}"')])
            self.picker.assert_called_once()
            self.assertEqual(t["subject"], "SUB002")
            self.assertIn(seed, t["seedChans"])
            self.assertEqual(Path(t["mainDir"]) / t["subject"], self.root)
            self.assertEqual(Path(t["input_file"]), self.root / f"SUB002EMISFERO{side}.EDF")
            self.assertFalse(t["use_session_dialogs"])
            # Running the following setup step must not prompt again.
            self.assertEqual(resolve_tep_session(t)["input_file"], t["input_file"])

    def test_rest_flat_and_nested_layouts_exclude_other_sessions(self):
        sx = self.pair("SUB002EMISFEROSX")
        self.pair("SUB002POST")
        self.pair("SUB002SHAM")
        for location in (self.both, self.root):
            edf = self.pair("SUB002REST", location)
            for pick in {self.root, location}:
                self.picker.return_value = str(pick)
                r = self.params("REST", True)
                self.assertEqual(r["subject_id"], "SUB002")
                self.assertEqual(r["subject"], "SUB002REST")
                self.assertEqual(Path(self.ns["fileName"]), edf.with_suffix(""))
                self.assertEqual(Path(r["mainDir"]), location)
                self.assertEqual(r["analysis_id"], "20000101_SUB002REST")
                self.assertEqual(Path(r["tep_sx_file"]), sx)
                self.assertIsNone(r["tep_dx_file"])
                self.assertEqual(r["REST_feature_profile"], "report61")
            edf.unlink()
            edf.with_suffix(".asc").unlink()

    def test_cancel_or_invalid_flag_stops_setup_without_output(self):
        for kind in ("TEP", "REST"):
            self.picker.return_value = ""
            self.params(kind)
            with self.assertRaisesRegex(RuntimeError, "cancelled"):
                self.params(kind, True)
            self.assertEqual(self.ns["json_data"], {})
            with self.assertRaisesRegex(ValueError, "True or False"):
                self.params(kind, "False")
            self.assertFalse(list(self.both.iterdir()))
            self.assertEqual(list(self.root.iterdir()), [self.both])

    def test_missing_ambiguous_mismatched_and_wrong_side(self):
        self.pair("SUB002EMISFERODX")
        with self.assertRaises(FileNotFoundError):
            self.params("TEP", True)
        self.pair("SUB002EMISFEROSX")
        self.pair("SUB002_EMISFERO_SX")
        with self.assertRaisesRegex(ValueError, "open_file_gui = False"):
            self.params("TEP", True)
        self.pair("SUB003REST", self.both)
        with self.assertRaisesRegex(ValueError, "different IDs"):
            self.params("REST", True)
        edf = self.pair("SUB002REST")
        with self.assertRaisesRegex(ValueError, "Multiple REST"):
            self.params("REST", True)
        self.picker.return_value = str(self.both)
        bad = self.both / "SUB003REST.EDF"
        bad.rename(self.both / edf.name)
        with self.assertRaisesRegex(FileNotFoundError, "ASCII"):
            self.params("REST", True)

    def test_sims_keeps_the_fif_extension(self):
        f = self.both / "SUB002REST.fif"
        f.touch()
        self.params("REST", True, [('"sourceData":"MAYER"', '"sourceData":"SIMS"')])
        self.assertEqual(Path(self.ns["fileName"]), f)


if __name__ == "__main__":
    unittest.main()
