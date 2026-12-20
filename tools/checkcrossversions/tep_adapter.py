"""Automated TMS–EEG release regression with original notebook cells and isolated inputs.

The TEP reference profile keeps each notebook's own acquisition filter and
detrending strategy. Only the reviewed, explicit non-interactive settings
below are harmonised to ensure the same outcomes are requested on both sides.
"""
from pathlib import Path
import ast
import copy
import json
import math
import os
import pickle
import random

_OPERATIONS = ("setup_tep_analysis", "load_and_prepare_raw_data", "computeBasicSteps",
               "ICAprocessing", "finalize_tep_epochs", "extractFeatures", "saveLoadTestFinal")


def _cells(notebook):
    """Match scientific cells by actual calls. Fail closed if new steps appear."""
    code = []
    for i, cell in enumerate(json.loads(notebook.read_bytes())["cells"]):
        if cell["cell_type"] != "code":
            continue
        tree = ast.parse("".join(cell["source"]), filename=f"{notebook.name}:cell_{i}")
        if tree.body:
            code.append((i, tree))
    if len(code) < 2:
        raise ValueError("Missing import or parameter cell in TEP notebook")
    setup, config, *stages = code
    additional = {}
    calls = {}
    for i, tree in stages:
        stmt = tree.body[0]
        if len(tree.body) == 1 and isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            target = stmt.targets[0]
            if (isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name)
                    and target.value.id == "json_data" and isinstance(target.slice, ast.Constant)
                    and target.slice.value == "do_ica_manualCheck"):
                additional[target.slice.value] = ast.literal_eval(stmt.value)
                continue
        ops = [n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call)
               and isinstance(n.func, ast.Attribute) and n.func.attr in _OPERATIONS]
        if len(ops) != 1 or ops[0] in calls:
            raise ValueError(f"Unrecognised TEP processing cell {i}. Review the test adapter.")
        calls[ops[0]] = i, tree
    if tuple(calls) != _OPERATIONS:
        raise ValueError("Unexpected TEP processing sequence. Review the test adapter.")
    return setup, config, calls, additional


def _metrics(pars, features):
    # Keep the clinical measures separate from file paths, references and settings.
    values = dict(features["standard"])
    for key in ("PCIst", "PCIst_n_dims", "PCIst_dNST_mean", "PCIst_baseline_sweep_mean",
                "PCIst_baseline_sweep_std", "PCIst_baseline_sweep_range",
                "TEP_natural_frequency_hz", "TEP_natural_frequency_power_db"):
        values[key] = pars[key]
    values.update({"nf_band_" + band: val for band, val in
                   features["TEP_natural_frequency"]["band_power_db"].items()})
    for key in ("TEP_final_GMFP_peak_uV", "TEP_final_GMFP_peak_latency_ms"):
        if key in pars:
            values[key] = pars[key]
    for key in ("absolute_integral_uV_ms", "energy_uV2", "PCIst", "TEP_natural_frequency_hz"):
        if not math.isfinite(float(values[key])):
            raise ValueError(f"Missing or non-finite required TEP metric {key}")
    return values


def run(ctx):
    """Process one stimulation side using only its private raw file copies."""
    import numpy as np
    import matplotlib.pyplot as plt
    subject = ctx.subject
    side = ctx.side
    if side not in ("SX", "DX"):
        raise ValueError("TEP requires side SX or DX")
    stem = ctx.subject_dir / f"{subject}EMISFERO{side}"
    if not stem.resolve().is_relative_to(ctx.work.resolve()):
        raise ValueError("The subject folder must be a private local copy")
    for suffix in (".asc", ".EDF"):
        path = stem.with_suffix(suffix)
        if not path.resolve().is_relative_to(ctx.work.resolve()) or not path.is_file():
            raise FileNotFoundError(f"Missing isolated TEP input {suffix}")
    setup, config, calls, additional = _cells(ctx.notebook)
    ns = {}
    def execute(cell):
        i, tree = cell
        print(f"TEP {side} cell {i}", flush=True)
        exec(compile(tree, f"{ctx.notebook.name}:cell_{i}", "exec"), ns)
    random.seed(42)
    np.random.seed(42)
    execute(setup)
    module = ctx.scripts / "tep" / "tmspath_utils.py"
    if not module.exists():
        module = ctx.scripts / module.name
    if Path(ns["tmsu"].__file__).resolve() != module.resolve(strict=True):
        raise RuntimeError("Unexpected TEP source module")
    plt.switch_backend("Agg")
    plt.ioff()
    # The folder picker is evaluated before ordinary overrides. Disable only
    # its literal switch in the private replay, even if the notebook was saved with True.
    for stmt in config[1].body:
        if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name) and stmt.targets[0].id == "open_file_gui"):
            if not isinstance(stmt.value, ast.Constant) or type(stmt.value.value) is not bool:
                raise ValueError("Expected a literal open_file_gui switch.")
            stmt.value.value = False
    execute(config)
    pars = ns["json_data"]
    defaults = copy.deepcopy(pars)
    defaults.update(additional)  # Notebook cell toggling manual ICA before fitting.
    changes = dict(mainDir=str(ctx.data), subject=subject, emispheric_stimulation=side,
                   do_chan_trials_selection_automatic=True, do_ica=True,
                   do_ica_automaticRej=True, do_ica_manualCheck=False,
                   do_label_prob_threshold=0, do_ica_eigThresh=0,
                   ICA_seed=42, detrend_noise_seed=42,
                   do_tep_natural_frequency=True, do_pcist=True,
                   do_fooof_features=False)
    # Always run from the isolated recording, even if a working notebook was
    # last saved with interactive dialogs, a restart PKL or rejection overrides.
    # Apply one identical routing policy to both releases. Older notebooks
    # read only the legacy side spelling and ignore the extra dialog controls.
    changes.update(hemispheric_stimulation=side, inputDir=None, input_file=None,
                   use_session_dialogs=False, open_file_gui=False,
                   reuse_trial_decisions=False, tep_show_trigger_browser=False)
    for key in ("experiment_dir", "output_directory"):
        if key in pars:
            changes[key] = None
    for name in ("restart_pkl", "restart_params", "restart_output_parent", "rejection_params"):
        if name in ns:
            ns[name] = None
    if "sourceData" in pars:
        changes.update(sourceData="MAYER", dataType="ASCII")
    ctx.config(defaults, changes)
    pars.update(changes)
    if pars.get("use_synthetic_tep_ground_truth") or pars.get("do_artifact"):
        raise ValueError("Synthetic input is not allowed in the TEP reference test")
    execute(calls["setup_tep_analysis"])
    output = Path(ns["experiment_dir"]).resolve()
    if not output.is_relative_to(ctx.work.resolve()) or Path(ns["fileName"]).resolve() != stem.resolve():
        raise RuntimeError("Unexpected input/output routing in TEP")
    # The MAYER ASCII loader reads its montage from ./outputFile.csv.
    prev = Path.cwd()
    try:
        os.chdir(ctx.scripts)
        execute(calls["load_and_prepare_raw_data"])
    finally:
        os.chdir(prev)
    if len(ns["events"]) < 3 or not np.all(np.diff(ns["events"][:, 0]) > 0):
        raise ValueError("Missing, duplicate or unsorted TEP event samples")
    ctx.phase("raw", signal=ns["raw"], params=ns["json_data"])
    plt.close("all")
    execute(calls["computeBasicSteps"])
    ctx.phase("clean", signal=ns["detrendedEpochs"], params=ns["json_data"])
    plt.close("all")
    execute(calls["ICAprocessing"])
    ica = ns["ica_model"]
    kept = set(range(ica.n_components_)) - set(ica.exclude)
    brain = set(ica.labels_.get("brain", ()))
    if not kept or not kept <= brain:
        raise ValueError("Automatic TEP ICA must retain at least one IC, all labelled brain")
    ctx.phase("ica", signal=ns["epochs_after_optional_ica"], params=ns["json_data"])
    plt.close("all")
    execute(calls["finalize_tep_epochs"])
    final = ns["final_epochs"]
    if not np.isfinite(final.get_data(copy=False)).all():
        raise ValueError("Non-finite samples in final TEP signal")
    ctx.phase("final", signal=final, params=ns["json_data"])
    plt.close("all")
    execute(calls["extractFeatures"])
    plt.close("all")
    execute(calls["saveLoadTestFinal"])
    plt.close("all")
    # Verify a trusted file created in this process only, never an input pickle.
    out_file = output / "7.pkls" / f"{subject}_postICA_final.pkl"
    with out_file.open("rb") as stream:
        saved = pickle.load(stream)
    if not np.array_equal(final.get_data(copy=False), saved.get_data(copy=False)):
        raise ValueError("Native TEP serialization changed the signal")
    pars = json.loads((output / f"{subject}_pars.json").read_bytes())
    if not pars.get("feature_extraction_completed"):
        raise ValueError("TEP feature extraction did not complete")
    results = json.loads((output / "5.Extra" / "FE" / f"{subject}_features_summary.json").read_bytes())
    ctx.phase("features", params=pars, metrics=_metrics(pars, results))
