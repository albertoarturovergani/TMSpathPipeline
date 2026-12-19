"""Selected REST API contract tests, without importing the GUI-heavy module.

Run with the scientific Python environment. In the repository this file may
live at scripts/tests/test_rest_selected_features.py. Override the module with
REST_FEATURE_MODULE when testing a staged copy. REST_FEATURE_ORIGINAL enables
an additional migration-only comparison against the original function body.

Numerical EEG kernels are intentionally stubbed here; their numerical and
signal-integrity checks belong to the separate synthetic EEG test suite.
"""

import ast
import copy
import csv
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest


MODULE_PATH = Path(os.environ.get(
    "REST_FEATURE_MODULE",
    str(Path(__file__).resolve().parents[1] / "rest" / "tmspath_utils_rest.py"),
))
sys.path.insert(0, str(MODULE_PATH.parents[1]))


def load_selected_api():
    """Compile the actual function definitions, without module-level GUI code."""
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8-sig"), str(MODULE_PATH))
    definitions = [
        node for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and (
            node.name in {"getRestFeatureCatalog", "extractRestFeatures"}
            or node.name.startswith(("_rest_fe_", "_extract_selected_"))
        )
    ]
    namespace = {"__name__": "selected_rest_api_contract", "__file__": str(MODULE_PATH)}
    code = ast.fix_missing_locations(ast.Module(body=definitions, type_ignores=[]))
    exec(compile(code, str(MODULE_PATH), "exec"), namespace)
    required = {"extractRestFeatures", "getRestFeatureCatalog", "_extract_selected_rest_features"}
    missing = required - set(namespace)
    if missing:
        raise AssertionError(f"Missing selected REST API functions in {MODULE_PATH}: {sorted(missing)}")
    return namespace


class SelectedRestApiTests(unittest.TestCase):
    def setUp(self):
        self.api = load_selected_api()
        self.temp = tempfile.TemporaryDirectory(prefix="rest-selected-api-")
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.target = self.base / "new-experiment"
        # Native-sampling PCIst preflight reads the final Raw sampling rate.
        self.raw = SimpleNamespace(data=[[1.0, 2.0, 3.0]], annotations=[{"onset": 1.0}],
                                   info={"sfreq": 512.0})
        self.parameters = {"unrelated_setting": {"retain": True}}
        self.calls = []
        self.outputs = {
            "spectral": ({"relative_power|alpha": 0.25}, {"status": "completed"}),
            "connectivity": ({"conn|average|alpha|imcoh_abs|global_roi": 0.1}, {"status": "completed"}),
            "temporal": ({"temporal|hjorth_mobility_per_s": 12.0, "temporal|hjorth_complexity": 1.2}, {"status": "completed"}),
        }
        for family in self.outputs:
            self.api[f"_rest_fe_{family}"] = self.make_kernel(family)

    def make_kernel(self, family):
        def kernel(raw, parameters, selected, options):
            self.calls.append((family, list(selected), copy.deepcopy(options)))
            self.assertIs(raw, self.raw)
            self.assertIs(parameters, self.parameters)
            result = self.outputs[family]
            if isinstance(result, Exception):
                raise result
            return copy.deepcopy(result)
        return kernel

    def extract(self, **kwargs):
        arguments = dict(
            postICA_rest=self.raw,
            json_data=self.parameters,
            experiment_dir=self.target,
            sub="TEST001",
            save=False,
        )
        arguments.update(kwargs)
        return self.api["extractRestFeatures"](**arguments)

    def test_only_requested_family_runs_and_duplicates_do_not_repeat_it(self):
        result, parameters = self.extract(temporal=["hjorth", "hjorth"])
        self.assertEqual(self.calls, [("temporal", ["hjorth"], {})])
        self.assertEqual(result["configuration"]["selection"], {
            "spectral": [], "connectivity": [], "temporal": ["hjorth"],
        })
        self.assertEqual(result["diagnostics"]["spectral"]["status"], "disabled")
        self.assertEqual(result["diagnostics"]["connectivity"]["status"], "disabled")
        self.assertEqual(result["n_features"], 2)
        self.assertEqual(result["n_available"], 2)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["method_version"], "rest-selected-1.6")
        self.assertIs(parameters, self.parameters)

    def test_empty_lists_disable_every_family(self):
        result, parameters = self.extract(temporal=[], connectivity=[], spectral=[])
        self.assertEqual(self.calls, [])
        self.assertEqual(result["metrics"], {})
        self.assertEqual(result["status"], "skipped")
        self.assertFalse(parameters["REST_feature_extraction_done"])
        self.assertFalse(self.target.exists())

    def test_unknown_selector_is_rejected_before_computation_or_io(self):
        before = copy.deepcopy(self.parameters)
        with self.assertRaisesRegex(ValueError, "Unknown spectral"):
            self.extract(temporal=["hjorth"], spectral=["not_a_measure"])
        self.assertEqual(self.calls, [])
        self.assertEqual(self.parameters, before)
        self.assertFalse(self.target.exists())

    def test_selector_types_are_not_silently_coerced(self):
        for value in ("hjorth", {"hjorth"}, 42, ["hjorth", None], [False]):
            with self.subTest(value=value), self.assertRaises(TypeError):
                self.extract(temporal=value)
        self.assertEqual(self.calls, [])
        self.assertFalse(self.target.exists())

    def test_tuple_selection_is_supported(self):
        result, _ = self.extract(temporal=("hjorth",))
        self.assertEqual(self.calls[0][1], ["hjorth"])
        self.assertEqual(result["n_available"], 2)

    def test_scientific_names_expand_to_canonical_selectors_without_duplicates(self):
        result, _ = self.extract(
            temporal=["hjorth"],
            connectivity=["imcoh", "imcoh_abs", "psi"],
            spectral=["fooof", "fooof_periodic", "aperiodic"],
        )
        self.assertEqual(result["configuration"]["selection"], {
            "spectral": ["aperiodic", "peaks"],
            "connectivity": ["imcoh_abs", "psi"],
            "temporal": ["hjorth"],
        })
        self.assertEqual([call[:2] for call in self.calls], [
            ("spectral", ["aperiodic", "peaks"]),
            ("connectivity", ["imcoh_abs", "psi"]),
            ("temporal", ["hjorth"]),
        ])

    def test_selector_case_spaces_and_hyphens_are_normalized(self):
        result, _ = self.extract(
            temporal=[" HJORTH "],
            connectivity=["ImCoH"],
            spectral=["FOOOF Aperiodic", "FOOOF-PERIODIC"],
        )
        self.assertEqual(result["configuration"]["selection"], {
            "spectral": ["aperiodic", "peaks"],
            "connectivity": ["imcoh_abs"],
            "temporal": ["hjorth"],
        })

    def test_unknown_option_group_and_names_are_rejected_before_computation(self):
        invalid = [
            {"not_a_family": {}},
            {"spectral": {"not_an_option": 1}},
            {"temporal": {"window_secods": 5}},
        ]
        for options in invalid:
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.extract(temporal=["hjorth"], feature_options=options)
        self.assertEqual(self.calls, [])
        self.assertFalse(self.target.exists())

    def test_options_require_mapping_objects(self):
        for options in ([], "default", {"temporal": []}, {"spectral": None}):
            with self.subTest(options=options), self.assertRaises(TypeError):
                self.extract(temporal=["hjorth"], feature_options=options)
        self.assertEqual(self.calls, [])

    def test_feature_options_without_a_selection_do_not_enter_legacy_mode(self):
        with self.assertRaisesRegex(ValueError, "requires an explicit"):
            self.extract(feature_options={"temporal": {"window_seconds": 5}})
        self.assertEqual(self.calls, [])
        self.assertFalse(self.target.exists())

    def test_family_options_are_forwarded_without_mutating_the_options(self):
        options = {"temporal": {"pcist_windows": 100, "pcist_replicates": 100, "pcist_seed": 42}}
        before = copy.deepcopy(options)
        self.extract(temporal=["rest_pcist"], feature_options=options)
        self.assertEqual(self.calls, [("temporal", ["rest_pcist"], options["temporal"])])
        self.assertEqual(options, before)

    def test_save_false_does_not_create_files_or_modify_the_input_signal(self):
        sentinel = self.base / "existing.txt"
        sentinel.write_text("retain", encoding="utf-8")
        before_raw = copy.deepcopy(self.raw)
        result, parameters = self.extract(temporal=["hjorth"], save=False)
        self.assertEqual(self.raw, before_raw)
        self.assertEqual(list(self.base.iterdir()), [sentinel])
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "retain")
        self.assertEqual(result["files"], {})
        self.assertIsNone(result["feature_directory"])
        self.assertEqual(parameters["unrelated_setting"], {"retain": True})

    def test_save_requires_an_explicit_boolean(self):
        for value in ("False", "True", 0, 1, None):
            with self.subTest(value=value), self.assertRaises(TypeError):
                self.extract(temporal=["hjorth"], save=value)
        self.assertEqual(self.calls, [])
        self.assertFalse(self.target.exists())

    def test_in_memory_run_does_not_claim_previous_files_are_current(self):
        old_paths = {
            "REST_feature_extraction_dir": "previous/5.Extra/FE",
            "REST_feature_extraction_summary_json": "previous/summary.json",
            "REST_selected_features_summary_json": "previous/selected.json",
            "REST_selected_features_csv": "previous/features.csv",
            "REST_fooof_channels_csv": "previous/fooof_channels.csv",
        }
        self.parameters.update(old_paths)
        self.parameters["REST_selected_features_saved"] = True
        result, parameters = self.extract(temporal=["hjorth"], save=False)
        for name in old_paths:
            self.assertNotIn(name, parameters)
        self.assertFalse(parameters["REST_selected_features_saved"])
        self.assertEqual(parameters["REST_previous_feature_files"], old_paths)
        self.assertEqual(result["files"], {})
        self.assertFalse(self.target.exists())

    def test_save_true_round_trip_preserves_nulls_and_valid_zero(self):
        self.outputs["spectral"] = (
            {"peak_cf|delta": None, "relative_power|alpha": 0.0, "fooof|exponent": float("nan")},
            {"status": "completed", "fit_error": float("nan"), "warnings": ["No delta peak"]},
        )
        result, parameters = self.extract(spectral=["peaks", "relative_power", "aperiodic"], save=True)
        summary_path = Path(result["files"]["summary_json"])
        csv_path = Path(result["files"]["features_csv"])
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        self.assertEqual(summary["metrics"], {
            "peak_cf|delta": None, "relative_power|alpha": 0.0, "fooof|exponent": None,
        })
        self.assertIsNone(summary["diagnostics"]["spectral"]["fit_error"])
        self.assertEqual(summary["n_available"], 1)
        self.assertEqual(set(summary["missing_features"]), {"peak_cf|delta", "fooof|exponent"})
        self.assertEqual(summary["status"], "completed")
        with csv_path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["subject"], "TEST001")
        self.assertEqual(rows[0]["peak_cf|delta"], "")
        self.assertEqual(rows[0]["fooof|exponent"], "")
        self.assertEqual(float(rows[0]["relative_power|alpha"]), 0.0)
        saved_parameters = json.loads((self.target / "TEST001_pars.json").read_text(encoding="utf-8"))
        self.assertEqual(saved_parameters["REST_feature_selection"], parameters["REST_feature_selection"])
        self.assertEqual(saved_parameters["REST_selected_feature_available"], 1)
        self.assertEqual(summary_path.parent, self.target / "5.Extra" / "FE")
        # A requested FOOOF group now also exports its per-channel CSV. This
        # API-only stub supplies no channel rows, so it contains its header.
        channel_path = Path(result["files"]["fooof_channels_csv"])
        self.assertEqual(set(summary_path.parent.iterdir()), {summary_path, csv_path, channel_path})
        with channel_path.open(encoding="utf-8-sig", newline="") as handle:
            self.assertEqual(list(csv.DictReader(handle)), [])

    def test_family_failure_is_not_reported_as_success(self):
        self.outputs["temporal"] = (
            {"temporal|hjorth_mobility_per_s": None, "temporal|hjorth_complexity": None},
            {"status": "failed", "reason": "insufficient clean data"},
        )
        result, parameters = self.extract(temporal=["hjorth"])
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["n_available"], 0)
        self.assertEqual(result["errors"]["temporal"], "insufficient clean data")
        self.assertFalse(parameters["REST_feature_extraction_done"])

    def test_pcist_mean_and_sample_std_csv_schema_has_no_previous_aliases(self):
        self.outputs["temporal"] = (
            {"rest_pcist|mean": 4., "rest_pcist|std": 19.**.5},
            {"status": "ok", "groups": {"rest_pcist": {"std_ddof": 1}}},
        )
        result, _ = self.extract(temporal=["rest_pcist"], save=True)
        self.assertEqual((result["n_features"], result["n_available"]), (2, 2))
        self.assertEqual(result["method_version"], "rest-selected-1.6")
        with Path(result["files"]["features_csv"]).open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            names, rows = reader.fieldnames, list(reader)
        self.assertIn("rest_pcist|mean", names)
        self.assertIn("rest_pcist|std", names)
        self.assertNotIn("rest_pcist|iqr", names)
        self.assertNotIn("rest_pcist|median", names)
        self.assertEqual(float(rows[0]["rest_pcist|mean"]), 4.)
        self.assertAlmostEqual(float(rows[0]["rest_pcist|std"]), 19.**.5)
        saved = json.loads(Path(result["files"]["summary_json"]).read_text(encoding="utf-8"))
        self.assertEqual(saved["metrics"], result["metrics"])

    def test_partial_family_results_keep_values_and_failure_diagnostics(self):
        self.outputs["connectivity"] = (
            {"conn|average|alpha|imcoh_abs|global_roi": None},
            {"status": "failed", "errors": {"csd": "missing electrode geometry"}},
        )
        result, parameters = self.extract(temporal=["hjorth"], connectivity=["imcoh_abs"])
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["n_available"], 2)
        self.assertEqual(result["errors"]["connectivity"], {"csd": "missing electrode geometry"})
        self.assertFalse(parameters["REST_feature_extraction_done"])

    def test_kernel_exception_does_not_write_outputs_or_update_parameters(self):
        self.outputs["temporal"] = RuntimeError("synthetic kernel failure")
        before = copy.deepcopy(self.parameters)
        with self.assertRaisesRegex(RuntimeError, "synthetic kernel failure"):
            self.extract(temporal=["hjorth"], save=True)
        self.assertEqual(self.parameters, before)
        self.assertFalse(self.target.exists())

    def test_duplicate_output_names_fail_before_save(self):
        self.outputs["spectral"] = ({"shared_metric": 1.0}, {"status": "completed"})
        self.outputs["temporal"] = ({"shared_metric": 2.0}, {"status": "completed"})
        with self.assertRaisesRegex(RuntimeError, "Duplicate REST output"):
            self.extract(spectral=["aperiodic"], temporal=["hjorth"], save=True)
        self.assertFalse(self.target.exists())

    def test_documented_default_panel_and_optional_gc_counts(self):
        catalog = self.api["getRestFeatureCatalog"]()
        primary = {
            "spectral": ["fooof_aperiodic", "relative_power", "corrected_power", "fooof_periodic"],
            "connectivity": ["wpli2_debiased", "imcoh"],
            "temporal": ["lz", "hjorth", "permutation_entropy", "sample_entropy", "acf_decay", "rms_variability", "rest_pcist"],
        }
        self.assertEqual(sum(catalog[g][name]["n_features"] for g, names in primary.items() for name in names), 56)
        self.assertEqual(sum(catalog["connectivity"][name]["n_features"] for name in ("gc", "trgc")), 48)


class LegacyMigrationTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("REST_FEATURE_ORIGINAL"), "Migration-only original source not supplied")
    def test_legacy_body_and_positional_contract_are_unchanged(self):
        original_path = Path(os.environ["REST_FEATURE_ORIGINAL"])
        original_tree = ast.parse(original_path.read_text(encoding="utf-8-sig"))
        current_tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8-sig"))
        original = next(n for n in original_tree.body if isinstance(n, ast.FunctionDef) and n.name == "extractRestFeatures")
        current = next(n for n in current_tree.body if isinstance(n, ast.FunctionDef) and n.name == "extractRestFeatures")
        self.assertEqual(ast.dump(ast.arguments(
            posonlyargs=original.args.posonlyargs, args=original.args.args,
            vararg=original.args.vararg, kwonlyargs=[], kw_defaults=[],
            kwarg=original.args.kwarg, defaults=original.args.defaults,
        )), ast.dump(ast.arguments(
            posonlyargs=current.args.posonlyargs, args=current.args.args,
            vararg=current.args.vararg, kwonlyargs=[], kw_defaults=[],
            kwarg=current.args.kwarg, defaults=current.args.defaults,
        )))
        self.assertEqual([a.arg for a in current.args.kwonlyargs], ["temporal", "connectivity", "spectral", "feature_options", "profile"])
        self.assertTrue(all(isinstance(v, ast.Constant) and v.value is None for v in current.args.kw_defaults))
        self.assertEqual(
            [ast.dump(node) for node in original.body],
            [ast.dump(node) for node in current.body[-len(original.body):]],
        )


if __name__ == "__main__":
    unittest.main()
