# Manual cross-version check

Run this tool from the repository root in the pipeline environment with Git and Python 3.12. It runs the REST, left TEP and right TEP pipelines for a reference revision and a candidate using the same six input files. It does not install Git hooks, commit or push.

## Private configuration

Save a file named `private.json` outside the repository. Replace the example paths and subject code with your own. Keep the archive outside both the repository and the input directory. Use a separate config file for each reference participant.

```json
{
  "repo": "D:/projects/TMSpathPipeline",
  "data": "D:/data/SUB001",
  "subject": "SUB001",
  "archive": "D:/audit/history",
  "reference": "v1.0.5",
  "seed": 42
}
```

The subject directory must contain `SUB001EMISFEROSX` and `SUB001EMISFERODX` file pairs. The `REST/` subdirectory must contain the `SUB001REST` pair. Each pair consists of one `.asc` file and one `.EDF` file. Use the fixed seed 42. The reference can be a local commit or tag.

## Compare and verify

For the first run, `--init` records the six input hashes in `private.inputs.json` beside the config file. Omit `--init` on subsequent runs. The tool rejects changes to the pinned inputs.

```sh
python tools/checkcrossversions/checkcrossversions.py --config D:/audit/private.json --init --mode working
python tools/checkcrossversions/checkcrossversions.py --config D:/audit/private.json --mode staged --reference v1.0.5
```

Each command runs a full comparison. Choose `working` for local files, `staged` for the Git index or `head` for the current commit. Review `confronto.html` and `risultati.json` in the new run directory. Check the recorded overrides and any changes before deciding whether to commit. A successful command can still produce a `REVIEW REQUIRED` report.

To check the archived files, input fingerprints and pipeline snapshot without reprocessing, replace `RUN_ID` with the directory name of the completed run and select the target mode.

```sh
python tools/checkcrossversions/checkcrossversions.py --config D:/audit/private.json --verify RUN_ID --mode staged
```

Verification uses byte-level comparisons. Changes in line endings can affect the result. Keep the configuration, hashes, reports, logs and intermediate data private. Reports include recording identifiers and local paths.

## Signal comparison log

Each completed run adds one row to `unitTest/README.md` in the configured repository.
Review that local change before committing it. The tool never stages, commits or pushes.
It records the test time, source fingerprints, checkout mode or commit, filter settings
and exact signal matches per stage. Input hashes, EEG digests, IDs, free text,
feature values and file paths stay in the private archive. A 12/12 match can still
require review of metadata or feature changes.

To restore a missing row from a completed archive, run the following command.
It verifies the archive, skips a matching row and refuses a conflicting timestamp.
Neither `--verify` nor `--note` creates another comparison.

```sh
python tools/checkcrossversions/checkcrossversions.py --config D:/audit/private.json --log-only RUN_ID
```
