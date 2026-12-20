"""Offline TEP regression tests. No recordings or interactive windows are required."""
import ast
import csv
import sys
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np


SCRIPTS = Path(__file__).resolve().parents[1]
TEP = SCRIPTS / "tep" / "tmspath_utils.py"
REST = SCRIPTS / "rest" / "tmspath_utils_rest.py"


def functions(path, *names):
    """Load selected definitions without importing the GUI or executing a notebook."""
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), str(path))
    body = [node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name in names]
    namespace = {"__file__": str(path)}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


class TepNotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path, = SCRIPTS.glob("*_TEP_*.ipynb")
        cls.nb = json.loads(path.read_bytes())
        cls.sources = ["".join(c["source"]) for c in cls.nb["cells"]
                       if c["cell_type"] == "code" and c["source"]]
        ns = {"date": "20000101", "start_time": 0}
        params, = (s for s in cls.sources if "json_data={" in s.replace(" ", ""))
        exec(compile(params, str(path), "exec"), ns)
        cls.params = ns["json_data"]

    def test_notebook_defaults_without_automated_comparison_overrides(self):
        p = self.params
        self.assertEqual(p["l_freq"], 0.1)
        self.assertEqual(p["h_freq"], 45)
        self.assertEqual(p["detrend_typeOffsetDecay"], "wind_poly_3")
        self.assertTrue(p["do_features_extraction"])
        for key in ("do_pcist", "do_tep_natural_frequency", "do_fooof_features"):
            self.assertFalse(p[key], key)
        self.assertEqual(tuple(p["pcist_baseline_window_ms"]), (-150, -10))
        self.assertEqual(tuple(p["pcist_response_window_ms"]), (10, 300))

    def test_tep_sweep_retains_all_seven_historical_windows(self):
        import matplotlib
        matplotlib.use("Agg", force=True)
        sweep = functions(TEP, "compute_pcist_baseline_sweep")["compute_pcist_baseline_sweep"]
        p = self.params
        self.assertTrue(p["pcist_baseline_sweep"])
        base = dict(baseline_window=p["pcist_baseline_window_ms"],
                    response_window=p["pcist_response_window_ms"])
        expected = [-60., -110., -160., -210., -260., -300., -310.]
        calls = []
        def mock_pci(signal, times, **kwargs):
            calls.append(kwargs)
            return -kwargs["baseline_window"][0] / 100.

        times = np.arange(-400., 401.)
        for extras in (p["pcist_baseline_sweep_extra_starts_ms"], [-300, -310, -300, -350, -20]):
            settings = dict(p, pcist_baseline_sweep_extra_starts_ms=extras)
            calls.clear()
            with self.subTest(extras=extras), tempfile.TemporaryDirectory() as out, \
                    patch.object(sys, "path", [str(SCRIPTS), *sys.path]), redirect_stdout(io.StringIO()):
                frame, summary = sweep(SimpleNamespace(calc_PCIst=mock_pci),
                                       np.ones((3, len(times))), times, base, out, "SYN001", settings)
                self.assertEqual([c["baseline_window"] for c in calls], [(s, -10.) for s in expected])
                self.assertTrue(all(c["response_window"] == (10, 300) for c in calls))
                self.assertEqual(base["baseline_window"], (-150, -10))
                self.assertEqual(frame["baseline_duration_ms"].tolist(), [50, 100, 150, 200, 250, 290, 300])
                with open(summary["csv"], encoding="utf-8", newline="") as stream:
                    self.assertEqual([float(r["baseline_start_ms"]) for r in csv.DictReader(stream)], expected)
                saved = json.loads(Path(summary["summary_json"]).read_bytes())
                self.assertEqual(saved["baseline_starts_ms"], expected)
                self.assertEqual(saved["n_windows_requested"], 7)
                self.assertEqual(saved["n_windows_valid"], 7)
                values = -np.asarray(expected) / 100.
                self.assertAlmostEqual(saved["PCIst_mean"], np.mean(values))
                self.assertAlmostEqual(saved["PCIst_std"], np.std(values, ddof=1))

    def test_manual_review_setting_at_ica(self):
        ns = {"json_data": dict(self.params)}
        for source in self.sources:
            if "tmsu.ICAprocessing(" in source:
                break
            if source.strip().startswith(("json_data['do_ica_manualCheck']", 'json_data["do_ica_manualCheck"]')):
                exec(source, ns)
        else:
            self.fail("ICA stage missing")
        self.assertTrue(ns["json_data"]["do_ica_manualCheck"])

    def test_feature_switch_skips_the_extraction_cell(self):
        source, = (s for s in self.sources if "tmsu.extractFeatures(" in s)
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                p = dict(self.params, do_features_extraction=enabled)
                extract = Mock(return_value=({}, p))
                ns = dict(tmsu=SimpleNamespace(extractFeatures=extract), json_data=p,
                          final_epochs=object(), experiment_dir="example", sub="SUB001")
                exec(source, ns)
                self.assertEqual(extract.call_count, int(enabled))

    def test_clean_distribution_notebook(self):
        self.assertEqual(self.params["subject"], "SUB001")
        self.assertFalse(Path(self.params["mainDir"]).is_absolute())
        for cell in self.nb["cells"]:
            self.assertFalse(cell.get("outputs"))
            self.assertIsNone(cell.get("execution_count"))


class TepModuleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tep = functions(TEP, "load_pipeline_version", "extractFeatures",
                            "computeFeatExtraction_v2", "resolve_tep_seed_channels",
                            "make_json_serializable",
                            "create_butterfly_topomap_gif")

    def test_shared_version_record(self):
        rest = functions(REST, "load_pipeline_version")["load_pipeline_version"]()
        tep = self.tep["load_pipeline_version"]()
        self.assertEqual(tep, rest)
        self.assertEqual(Path(tep["pipeline_version_file"]), SCRIPTS / "TMSpathPipeline_versions.txt")
        self.assertEqual(tep["pipeline_name"], "TMSpathPipeline")

    def test_old_feature_flag_and_precedence_without_optional_analysis(self):
        for config, enabled in (({}, True), ({"do_standard_features": False}, False),
                                ({"do_standard_features": False, "do_features_extraction": True}, True),
                                ({"do_standard_features": True, "do_features_extraction": False}, False)):
            with self.subTest(config=config), tempfile.TemporaryDirectory() as folder:
                p = dict(config)
                standard = Mock(return_value=({"energy_uV2": 1.25}, p))
                stubs = {"computeFeatExtraction_v2": standard, "make_json_serializable": lambda x: x}
                with patch.dict(self.tep, stubs), redirect_stdout(io.StringIO()):
                    result, _ = self.tep["extractFeatures"](object(), p, folder, "SUB001")
                self.assertEqual(standard.call_count, int(enabled))
                self.assertEqual("standard" in result, enabled)
                self.assertEqual(set(p["feature_extraction_sections"]), {"standard"} if enabled else set())

    def test_standard_features_use_seed_mean_and_response_window(self):
        import matplotlib
        matplotlib.use("Agg", force=True)
        # Exclude the first sample and the non-seed channel. The three
        # remaining seed averages in microvolts are -2, 1 and 3.
        data = np.array([[80., -3., 0., 4.], [80., -1., 2., 2.], [70.] * 4]) * 1e-6
        ep = SimpleNamespace(times=np.array([0., .01, .02, .03]), ch_names=["F3", "Fz", "Cz"],
                             average=lambda: SimpleNamespace(get_data=lambda: data))
        config = {"seedChans": ["F3", "Fz"], "pcist_response_window_ms": [10, 300],
                  "do_features_extraction": True, "do_pcist": False, "do_tep_natural_frequency": False}
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            result, params = self.tep["extractFeatures"](ep, config, folder, "SUB001")
            self.assertEqual(params["feature_extraction_sections"], ["standard"])
            values = result["standard"]
            self.assertEqual(set(values), {"energy_uV2", "absolute_integral_uV_ms"})
            self.assertAlmostEqual(values["energy_uV2"], 14 / 3)
            self.assertAlmostEqual(values["absolute_integral_uV_ms"], 35.)
            saved = Path(folder) / "5.Extra/FE/SUB001_features_summary.json"
            self.assertEqual(json.loads(saved.read_bytes())["standard"], values)

    def test_topomap_limits_in_microvolts(self):
        import matplotlib
        matplotlib.use("Agg", force=True)
        from matplotlib import pyplot as plt
        data = np.array([[-3e-6, 2e-6, 4e-6], [-2e-6, 3e-6, 1e-6]])
        evoked = SimpleNamespace(times=np.array([-0.01, 0., 0.01]), data=data, plot_topomap=Mock())
        with tempfile.TemporaryDirectory() as folder, patch("imageio.mimsave"), redirect_stdout(io.StringIO()):
            try:
                self.tep["create_butterfly_topomap_gif"](
                    evoked, {}, folder, "SUB001", tmin=0.0, tmax=0.0, step=0.001,
                    vlim=(-5e-6, 5e-6), save_static=False, dpi=50)
                evoked.plot_topomap.assert_called_once()
                np.testing.assert_allclose(evoked.plot_topomap.call_args.kwargs["vlim"], (-5., 5.))
            finally:
                plt.close("all")


if __name__ == "__main__":
    unittest.main()
