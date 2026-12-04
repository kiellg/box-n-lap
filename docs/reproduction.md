# Reproduction

## Installation

The reference environment is Windows x64, Python 3.11.9, PyTorch 2.11.0+cu128, CUDA 12.8, cuDNN 9.19.0, and an RTX 4070 Laptop GPU with NVIDIA driver 616.56. The [dependency snapshot](../requirements-lock.txt) pins the installed Windows dependencies. Install the PyTorch wheel separately. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m pip install --no-deps "torch==2.11.0+cu128" --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip check
~~~

For portable installs, use `python -m venv .venv` on Windows or `python3 -m venv .venv` on macOS and Linux. Install `requirements.txt` with the environment's Python. The following are CPU verification and NVIDIA alternatives for Linux or Windows. Use `.venv/bin/python` on macOS and Linux and `.\.venv\Scripts\python.exe` on Windows. On macOS, install `torch==2.11.0` from the default index.

~~~bash
.venv/bin/python -m pip install -r requirements.txt
# Linux CPU verification
.venv/bin/python -m pip install "torch==2.11.0" --index-url https://download.pytorch.org/whl/cpu
# Linux NVIDIA CUDA 12.8
.venv/bin/python -m pip install "torch==2.11.0+cu128" --index-url https://download.pytorch.org/whl/cu128
~~~

## Inspect and verify the saved study

Read the [research summary](research_summary.md), [test configuration metrics](../results/final_test/configuration_summary.csv), [test seed metrics](../results/final_test/seed_metrics.csv), and [paired race-bootstrap intervals](../results/final_test/paired_race_bootstrap.csv). These require no dataset or training. The [manifest](../experiments/final_evaluation_manifest.json) identifies the 30 published checkpoints, which total 3,128,190 bytes. The frozen preprocessing metadata is included at its original path.

~~~powershell
.\.venv\Scripts\python.exe -m src.evaluate_final --verify-manifest
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
~~~

The verifier reads the frozen metadata and loads the checkpoints in weights-only mode on CPU. It leaves the test arrays unopened. To run `.\.venv\Scripts\python.exe -m src.audit_validation`, first restore the [supplement](#supplementary-archive) and prepare the original five-lap and common ten-lap training and validation inputs. The audit cross-checks all 90 completed runs and needs their detailed records and best checkpoints.

## Data preparation

Download version 1 of Tanvinur Rahman Siam's release using **Download All** and save it as `mendeley-f1-v1.zip`. Extract the archive, and any nested release archive, so `datasets/year=*/event=*_session=R.parquet` remains intact. [Mendeley Data, DOI 10.17632/djr8rnjtjp.1](https://data.mendeley.com/datasets/djr8rnjtjp/1)

~~~powershell
New-Item -ItemType Directory -Force .\data\raw\mendeley | Out-Null
tar -xf "$env:USERPROFILE\Downloads\mendeley-f1-v1.zip" -C .\data\raw\mendeley
$boxLapDataset = (Resolve-Path .\data\raw\mendeley).Path
~~~

On macOS or Linux, use `mkdir -p data/raw/mendeley` and `unzip ~/Downloads/mendeley-f1-v1.zip -d data/raw/mendeley`. Windows users can use a shorter directory such as `C:\f1-data` if extraction hits the path limit.

Run preparation in a scratch workspace to preserve the published outputs. In the commands below, `$boxLapDataset` is the absolute path to the extracted data. On macOS and Linux, use `.venv/bin/python` and your absolute dataset path.

~~~powershell
.\.venv\Scripts\python.exe src/preprocess.py --dataset-root "$boxLapDataset"
.\.venv\Scripts\python.exe src/eda.py
.\.venv\Scripts\python.exe src/dataset.py --sequence-length 5
~~~

The general sequence and baseline commands accept 3, 5, and 10 inputs. The length study uses `src.sequence_length_data` to fit one feature transform for all input lengths on the ten-lap eligibility cohort. [Eligibility and preprocessing](preprocessing.md)

## Scratch workspace

From the published checkout, create a separate source-only workspace without the archived runs or final outputs. Install the reference environment in that directory and prepare the dataset there. Keep `$boxLapPublished` as the path back to the published checkout.

~~~powershell
$boxLapPublished = (Get-Location).Path
$boxLapScratch = Join-Path (Split-Path -Parent $boxLapPublished) ('box-n-lap-repro-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $boxLapScratch -ErrorAction Stop | Out-Null
$boxLapArchive = Join-Path $boxLapScratch 'source.tar'
git archive --format=tar --output="$boxLapArchive" HEAD -- src models tests requirements.txt requirements-lock.txt experiments/run_recurrent.ps1 experiments/run_seeds.ps1 experiments/run_sequence_lengths.ps1 experiments/run_hidden_sizes.ps1 experiments/run_feature_ablation.ps1
if ($LASTEXITCODE -ne 0) { throw 'Source export failed' }
tar -xf "$boxLapArchive" -C "$boxLapScratch"
if ($LASTEXITCODE -ne 0) { throw 'Source extraction failed' }
Set-Location -LiteralPath $boxLapScratch
~~~

### Score the exact frozen models

Use the original five-lap preparation in the scratch workspace. Copy the manifest and its checkpoints from the published checkout. Compare the regenerated metadata values before restoring the original metadata bytes. The evaluator also checks the regenerated training array fingerprint.

~~~powershell
$boxLapManifestPath = 'experiments/final_evaluation_manifest.json'
Copy-Item -LiteralPath (Join-Path $boxLapPublished $boxLapManifestPath) -Destination $boxLapManifestPath
$boxLapManifest = Get-Content -LiteralPath $boxLapManifestPath -Raw | ConvertFrom-Json
foreach ($boxLapModel in $boxLapManifest.models) {
    $boxLapCheckpoint = $boxLapModel.checkpoint_path
    New-Item -ItemType Directory -Force (Split-Path -Parent $boxLapCheckpoint) | Out-Null
    Copy-Item -LiteralPath (Join-Path $boxLapPublished $boxLapCheckpoint) -Destination $boxLapCheckpoint
}
$boxLapMetadata = $boxLapManifest.preprocessing.path
$boxLapPublishedMetadata = Join-Path $boxLapPublished $boxLapMetadata
.\.venv\Scripts\python.exe -c "import json, pathlib, sys; a,b=(json.loads(pathlib.Path(p).read_bytes()) for p in sys.argv[1:]); sys.exit(0 if a==b else 'Rebuilt metadata differs from the frozen metadata')" "$boxLapPublishedMetadata" "$boxLapMetadata"
if ($LASTEXITCODE -ne 0) { throw 'Preprocessing verification failed' }
Copy-Item -LiteralPath $boxLapPublishedMetadata -Destination $boxLapMetadata -Force
.\.venv\Scripts\python.exe -m src.evaluate_final --verify-manifest
~~~

Authorize scoring only in the isolated workspace, with its own output directories. The published evaluation has [fixed provenance](../results/final_test/evaluation.json).

~~~powershell
.\.venv\Scripts\python.exe -u -m src.evaluate_final --confirm-test-evaluation --device cuda:0
~~~

### Independently train the experiments

Start with a fresh scratch workspace and prepared data. Initialize the local ledger from the published header. The original baseline, smoke, and full-study commands are below. Individual run commands and phase notes are available after restoring the supplement. Interrupted training commands accept `--resume`. Independently trained checkpoint hashes may differ even with matching seeds.

~~~powershell
Get-Content -LiteralPath (Join-Path $boxLapPublished 'experiments/experiment_log.csv') -TotalCount 1 |
    Set-Content -Encoding ascii experiments/experiment_log.csv
.\.venv\Scripts\python.exe src/baseline.py --sequence-length 5
.\.venv\Scripts\python.exe -u -m src.train --experiment-id DL01 --architecture rnn --prediction-mode direct --device cuda --epochs 2 --smoke
.\experiments\run_recurrent.ps1
.\.venv\Scripts\python.exe -m src.compare_recurrent
.\.venv\Scripts\python.exe -m src.compare_seeds --verify-seed42
.\.venv\Scripts\python.exe -m src.compare_seeds --plan
.\experiments\run_seeds.ps1
.\.venv\Scripts\python.exe -m src.compare_seeds
.\.venv\Scripts\python.exe -m src.sequence_length_data
.\.venv\Scripts\python.exe -m src.compare_sequence_lengths --plan
.\experiments\run_sequence_lengths.ps1
.\.venv\Scripts\python.exe -m src.compare_sequence_lengths
.\.venv\Scripts\python.exe -m src.compare_hidden_sizes --verify-reuse
.\.venv\Scripts\python.exe -m src.compare_hidden_sizes --plan
.\experiments\run_hidden_sizes.ps1
.\.venv\Scripts\python.exe -m src.compare_hidden_sizes
.\.venv\Scripts\python.exe -m src.compare_feature_ablation --diagnose-archives
.\.venv\Scripts\python.exe -m src.compare_feature_ablation --plan
.\experiments\run_feature_ablation.ps1
.\.venv\Scripts\python.exe -m src.compare_feature_ablation
.\.venv\Scripts\python.exe -m src.audit_validation
~~~

Use `src.audit_validation --freeze` only to create a separate manifest for independently trained models in the scratch workspace. The submitted manifest and results identify the original frozen evaluation.

## Supplementary archive

`artifacts/box-n-lap-experimental-artifacts.zip` contains **563 files** plus `inventory.json`. It preserves the bytes and original relative paths of detailed predictions, run configurations, metrics, learning curves, additional figures and notes, and 60 other best checkpoints needed for the full audit. The inventory records byte size, SHA256, and whether each file was Git-tracked when packaged. Prepared arrays and optimizer resume states stay local. The ZIP is **58,893,484 bytes** with SHA256 `47cea2413e1165448ef462eab4cefb522525f0df0b5a78f7e83f0b1ceed4fd01`.

Place the ZIP in `artifacts/` from the local copy or the repository's supplementary Release asset once published. The verifier checks every member against its inventory. Restoration recreates the original paths, skips byte-identical files, and refuses conflicting files. Use `--restore .` from the repository root to restore locally, or provide an empty directory to inspect the contents separately. After restoring and preparing data, `src.audit_validation` and the validation comparison scripts can read their original paths. To regenerate comparison outputs, use a scratch workspace so the published tables and figures stay intact.

~~~powershell
Get-FileHash -Algorithm SHA256 artifacts/box-n-lap-experimental-artifacts.zip
python experiments/restore_artifacts.py
python experiments/restore_artifacts.py --restore .
~~~

On macOS or Linux, use `shasum -a 256 artifacts/box-n-lap-experimental-artifacts.zip` and `python3 experiments/restore_artifacts.py`.

### Manual publication and untracking

1. Verify the local ZIP against the SHA256 above. Copy it to independent storage and verify the copied SHA256, or publish it and verify a fresh download before staging the removals.
2. In GitHub, open **Releases**, choose **Draft a new release**, and select or create a tag for the research snapshot. Attach `box-n-lap-experimental-artifacts.zip` and its `.sha256` file from `artifacts/`. Include the SHA256 and the restoration link in the release notes. Review, then publish manually. [GitHub release instructions](https://docs.github.com/en/repositories/releasing-projects-on-github/managing-releases-in-a-repository)
3. After the archive has been safely backed up or published and verified, generate the exact 503-path list from the ZIP. Review the dry run before staging. The real command stages removals from Git while preserving the local files.

~~~powershell
$boxLapUntrack = python experiments/restore_artifacts.py --list-tracked
if ($LASTEXITCODE -ne 0) { throw 'Supplement verification failed' }
$boxLapUntrack | Set-Content -Encoding ascii artifacts/box-n-lap-untrack.txt
git --literal-pathspecs rm --cached --dry-run --pathspec-from-file=artifacts/box-n-lap-untrack.txt
# After reviewing the dry run and verifying the independent archive copy
git --literal-pathspecs rm --cached --pathspec-from-file=artifacts/box-n-lap-untrack.txt
git diff --cached --stat
git diff --check
git status --short
~~~

The exact path list includes 93 prediction CSVs, 351 detailed per-run files (including 81 learning curves), one aggregate epoch table, 39 figures, ten historical documents, and nine placeholders. The 15 retained figures, nine representative curves, numeric summary tables, and frozen artifacts are outside this list. Restoring the supplement keeps that evidence inspectable without adding it back to Git.

Untracking reduces the size of the current checkout. Older commits still retain their original files.
