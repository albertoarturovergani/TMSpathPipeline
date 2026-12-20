"""Automated REST notebook replay and a second, like-for-like legacy readout.

The primary readout uses each notebook's own settings. The secondary readout
keeps the v1.0.5 Welch and TEP-triggered control settings on both final signals.
It is saved outside the primary experiment. The trigger side does not indicate
a subset of REST channels, unlike the hemisphere-specific report61 measurements.
"""
from pathlib import Path
import ast
import copy
import csv
import json
import math
import statistics

ARTIFACTS = ("channel noise", "eye blink", "heart beat", "line noise", "muscle artifact")
KEEP = ("brain", "other")
STAGES = (
    ("directorySetup", None, None),
    ("load_and_prepare_raw_data", "raw", "raw"),
    ("computeBasicSteps", "clean", "raw_clean"),
    ("run_optional_rest_ica", "ica", "raw_after_optional_ica"),
    ("finalize_rest_raw", "final", "rest_final"),
    ("extractRestFeatures", "features", None),
    ("saveLoadTestFinal", None, None),
)
# Configuration for the common diagnostic, never applied to primary extraction.
LEGACY = dict(
    epochs_timewindow_min=-.4, epochs_timewindow_max=.4,
    baseline_cor_tmin=-.15, baseline_cor_tmax=0.,
    rest_features_n_per_seg=2000, rest_features_n_overlap=0, rest_features_n_fft=2048,
    rest_features_fmin=1., rest_features_fmax=40., rest_features_relative=True,
    rest_features_remove_aperiodic=True, rest_features_aperiodic_fmin=1.,
    rest_features_aperiodic_fmax=40., rest_features_aperiodic_mode="fixed",
    rest_compute_bands=True, rest_compute_null_pcist=True, rest_compute_random_pcist=False,
    rest_tep_reject_by_annotation=True, rest_tep_resample_to_tep=False, do_pcist=True,
    pcist_baseline_window_ms=(-150., -10.), pcist_response_window_ms=(10., 300.),
    pcist_k=1.2, pcist_min_snr=1.1, pcist_max_var=99., pcist_embed=False,
    pcist_n_steps=100, pcist_baseline_corr=False, pcist_baseline_sweep=False,
    pcist_baseline_sweep_step_ms=10., pcist_safe_margin_ms=2.,
)


def notebook_parts(path, date, start):
    """Use the checked-out notebook's own parameters and pipeline calls."""
    cells = json.loads(path.read_bytes())["cells"]
    code = [(i, "".join(c["source"])) for i,c in enumerate(cells) if c["cell_type"] == "code"]
    assignments, steps = [], []
    for i, source in code:
        tree = ast.parse(source)
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "json_data" for t in node.targets
            ) and isinstance(node.value, ast.Dict):
                assignments.append(node.value)
        calls = [node.func.attr for node in ast.walk(tree) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name)
                 and node.func.value.id == "tmsr"]
        if calls and calls != ["import_modules"]:
            if len(calls) != 1:
                raise RuntimeError(f"Unrecognized REST cell {i}: {calls!r}")
            steps.append((calls[0], compile(source, str(path) + f":cell_{i}", "exec")))
    if len(assignments) != 1 or [name for name, _ in steps] != [name for name,_,_ in STAGES]:
        raise RuntimeError("The REST notebook changed. Review the adapter before running.")
    config = eval(compile(ast.Expression(assignments[0]), str(path), "eval"),
                  {"__builtins__": {}}, {"date": date, "start_time": start})
    return config, steps


def check_ica(params, ica):
    labels = [str(x).lower().strip() for x in params["ICA_labels"]]
    if not labels or set(labels).difference(ARTIFACTS, KEEP):
        raise RuntimeError("Invalid ICLabel output")
    rejected = [i for i, label in enumerate(labels) if label not in KEEP]
    if len(rejected) == len(labels) or sorted(ica.exclude) != rejected:
        raise RuntimeError("REST ICA is inconsistent with the automated Brain + Other policy")


def legacy_readout(result, p, directory):
    """Mean over finite values by channel. Keep an undefined band missing."""
    if not p.get("REST_null_PCIst_computed"):
        raise RuntimeError(p.get("REST_null_PCIst_error", "Missing REST null PCIst"))
    values = {}
    for kind, field in (("relative", "postICA_raw_csv"),
                        ("adjusted_relative", "postICA_apec_csv"),
                        ("aperiodic", "postICA_aperiodic_csv")):
        path = Path(result["bands"][field]).resolve(strict=True)
        if not path.is_relative_to(Path(directory).resolve()):
            raise RuntimeError("The legacy REST readout was written outside its experiment")
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if not rows or len(set(r["channel"] for r in rows)) != len(rows):
            raise RuntimeError("Expected one REST row per channel in " + path.name)
        columns = ("exponent", "offset") if kind == "aperiodic" else ("delta","theta","alpha","beta","gamma")
        for col in columns:
            x = [float(r[col]) for r in rows if r[col] and math.isfinite(float(r[col]))]
            values[f"legacy|{kind}|{col}"] = statistics.fmean(x) if x else None
    for side in ("SX", "DX"):
        values["legacy|pcist_trigger|" + side] = float(result["null_pcist"][side]["value"])
    return values


def run(ctx):
    """Run in an isolated process with the unmodified snapshot on sys.path."""
    import shutil
    import matplotlib.pyplot as plt
    # Use the notebook's own import, including for releases predating rest/.
    cells = json.loads(ctx.notebook.read_bytes())["cells"]
    setup = next(c for c in cells if c["cell_type"] == "code" and "".join(c["source"]).strip())
    imports = [n for n in ast.parse("".join(setup["source"])).body
               if isinstance(n, (ast.Import, ast.ImportFrom)) and any(a.asname == "tmsr" for a in n.names)]
    if len(imports) != 1:
        raise RuntimeError("Expected one REST module import in the notebook")
    ns = {}
    exec(compile(ast.Module(body=imports, type_ignores=[]), str(ctx.notebook), "exec"), ns)
    tmsr = ns["tmsr"]
    module = ctx.scripts / "rest" / "tmspath_utils_rest.py"
    if not module.exists():
        module = ctx.scripts / module.name
    if Path(tmsr.__file__).resolve() != module.resolve(strict=True):
        raise RuntimeError("Unexpected REST source module")
    # Historical notebooks read the montage from ./outputFile.csv.
    montage = ctx.scripts / "outputFile.csv"
    local = ctx.work / montage.name
    if not local.exists():
        shutil.copyfile(montage, local)
    if local.read_bytes() != montage.read_bytes():
        raise RuntimeError("The working montage must match the source snapshot")
    date, start = tmsr.import_modules()
    cfg, steps = notebook_parts(ctx.notebook, date, start)
    if cfg.get("use_synthetic_rest_signal"):
        raise ValueError("The reference check requires real REST recordings")
    sub = ctx.subject + "REST"
    output = ctx.work / "rest"
    overrides = dict(
        subject=ctx.subject+"REST", subject_id=ctx.subject, mainDir=str(ctx.subject_dir),
        analysis_id="reference_REST", experiment_dir=str(output),
        tep_sx_file=str(ctx.subject_dir/(ctx.subject+"EMISFEROSX.EDF")),
        tep_dx_file=str(ctx.subject_dir/(ctx.subject+"EMISFERODX.EDF")),
        do_chan_trials_selection_automatic=True,
        rest_crop_edges=True, rest_preselect_edges_as_bad=False,
        rest_crop_start_sec=30., rest_crop_end_sec=30.,
        do_ica=True, do_ica_automaticRej=True, do_ica_manualCheck=False,
        ica_random_state=getattr(ctx, "seed", 42),
        do_label_prob_threshold=0., ica_artifact_tags=list(ARTIFACTS),
        showPlotsEnd=False, show_postICA_preview=False,
    )
    ctx.config(copy.deepcopy(cfg), copy.deepcopy(overrides))
    cfg.update(overrides)
    ns = dict(tmsr=tmsr, json_data=cfg, fileName=str(ctx.subject_dir/sub))
    for (name, code), (_, stage, obj) in zip(steps, STAGES):
        print(f"REST {name}", flush=True)
        exec(code, ns)
        plt.close("all")
        p = ns["json_data"]
        if Path(p["experiment_dir"]).resolve() != output.resolve():
            raise RuntimeError("The REST experiment folder changed")
        if stage == "ica":
            check_ica(p, ns["ica_model"])
        if obj:
            ctx.phase(stage, signal=ns[obj], params=p)
        if stage == "final":
            before_features = copy.deepcopy(p)
        if stage == "features":
            result = ns["rest_results"]
            is_report = p.get("REST_feature_profile") == "report61"
            if is_report:
                metrics = result["metrics"]
                protocol, = ctx.scripts.rglob("rest61_protocol.json")
                expected = json.loads(protocol.read_bytes())["candidate_features"]
                if len(metrics) != 61 or set(metrics) != set(expected):
                    raise RuntimeError("Report61 metric names or count differ from the declared panel")
                on_disk = json.loads(Path(result["files"]["summary_json"]).read_bytes())
                if on_disk["metrics"] != metrics:
                    raise RuntimeError("Inconsistent report61 JSON export")
            else:
                metrics = legacy_readout(result, p, output)
            ctx.phase("features", params=p, metrics=metrics)

    # v1.0.5 used the common parameters natively. If the primary run differs,
    # repeat only the old readout on the same in-memory final and pre-ICA signals.
    same = not is_report and all(before_features.get(k, v) == v for k,v in LEGACY.items())
    if same:
        common = metrics
    else:
        print("REST additional legacy readout on the current signals", flush=True)
        aux = ctx.work / "legacy"
        aux.mkdir()
        q = dict(before_features, **LEGACY, experiment_dir=str(aux))
        q.pop("REST_feature_profile", None)
        q.pop("REST_feature_method_version", None)
        _, _, _ = tmsr.directorySetup(q)
        aux_result, q = tmsr.extractRestFeatures(
            postICA_rest=ns["rest_final"], preICA_rest=ns["raw_clean"],
            json_data=q, experiment_dir=str(aux), sub=sub,
            pcist_module_name="tmspath_utils", save=True,
        )
        common = legacy_readout(aux_result, q, aux)
        plt.close("all")
    ctx.phase("rest_common", params=LEGACY.copy(), metrics=common)
