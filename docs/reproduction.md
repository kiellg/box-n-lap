# Reproducing Box N' Lap

Use the workflow that matches your goal. Reading published results, rebuilding data, evaluating the exact frozen checkpoints, and independently retraining models have different inputs and outputs.

## Installation

The recorded environment is **Windows x64, CPython 3.11.9, PyTorch 2.11.0+cu128, CUDA 12.8, cuDNN 9.19.0**, and an **NVIDIA GeForce RTX 4070 Laptop GPU** with driver **616.56**. The local dependency snapshot pins the installed project dependencies and the dependencies of the CUDA PyTorch wheel. It includes pandas 3.1.2, PyArrow 26.0.1, NumPy 2.4.6, Matplotlib 3.11.2, scikit-learn 1.9.1, tqdm 4.70.1, and Jupyter 1.1.1. PyTorch is installed separately from its official wheel index. [Windows dependency snapshot](../requirements-lock.txt) · [Official CUDA 12.8 wheel index](https://download.pytorch.org/whl/cu128/torch/)

**Reference Windows environment, PowerShell**

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m pip install --no-deps "torch==2.11.0+cu128" --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "import sys, torch; print(sys.version); print(torch.__version__, torch.version.cuda, torch.backends.cudnn.version()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
~~~

For the portable Windows install, use the following commands. Install the matching CUDA wheel above for an NVIDIA GPU, or use the PyTorch CPU index for offline verification.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# CPU alternative for verification
.\.venv\Scripts\python.exe -m pip install "torch==2.11.0" --index-url https://download.pytorch.org/whl/cpu
~~~

**macOS or Linux**

~~~bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
# macOS CPU verification
.venv/bin/python -m pip install "torch==2.11.0"
~~~

On Linux, choose the CPU wheel for verification or the CUDA 12.8 wheel for a compatible NVIDIA system.

~~~bash
# Linux CPU
.venv/bin/python -m pip install "torch==2.11.0" --index-url https://download.pytorch.org/whl/cpu
# Linux NVIDIA CUDA 12.8
.venv/bin/python -m pip install "torch==2.11.0+cu128" --index-url https://download.pytorch.org/whl/cu128
~~~

The PowerShell runners assume this project's Windows virtual environment path. On macOS or Linux, use the corresponding [individual experiment commands](#d-independently-reproduce-training) with `.venv/bin/python`. CPU verification checks checkpoint contents and SHA256 hashes. Hardware, library builds, and device choice can affect training and inference reproducibility. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

## A. Inspect the published results

Reading CSVs and PNGs requires neither dataset preparation nor training. Start with the [research summary](research_summary.md), [final configuration metrics](../results/final_test/configuration_summary.csv), [seed metrics](../results/final_test/seed_metrics.csv), [paired bootstrap intervals](../results/final_test/paired_race_bootstrap.csv), and [evaluation provenance](../results/final_test/evaluation.json). The [frozen manifest](../experiments/final_evaluation_manifest.json) identifies the models scored on 2025 and records validation MAE and artifact hashes.

The published predictions CSV is 78,914,108 bytes (75.26 MiB), the largest existing tracked file. It exceeds GitHub's 50 MiB warning threshold and fits within the 100 MiB single-file limit. It remains at its original path with its original contents. [Test predictions](../results/final_test/test_predictions.csv) · [GitHub file limits](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)

## B. Download the dataset and reproduce preprocessing

Download version 1 of Tanvinur Rahman Siam's FastF1-derived release using **Download All** and save it as `mendeley-f1-v1.zip` in Downloads. Extract the archive, and any nested release archive, so paths matching `datasets/year=*/event=*_session=R.parquet` remain intact. [Mendeley Data release, DOI 10.17632/djr8rnjtjp.1, CC BY 4.0](https://data.mendeley.com/datasets/djr8rnjtjp/1)

Extract from the published repository root, then use that dataset path from a scratch workspace. The commands that rebuild preprocessing and figures write into the current source workspace. The scratch setup under [exact-model evaluation](#c-restore-and-verify-the-exact-frozen-models) also works for preprocessing alone.

~~~powershell
New-Item -ItemType Directory -Force .\data\raw\mendeley | Out-Null
tar -xf "$env:USERPROFILE\Downloads\mendeley-f1-v1.zip" -C .\data\raw\mendeley
$boxLapDataset = (Resolve-Path .\data\raw\mendeley).Path
# In the scratch workspace
.\.venv\Scripts\python.exe src/preprocess.py --dataset-root "$boxLapDataset"
.\.venv\Scripts\python.exe src/eda.py
.\.venv\Scripts\python.exe src/dataset.py --sequence-length 5
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
~~~

If Windows extraction hits a path limit, extract into a shorter path such as `C:\f1-data` and pass `--dataset-root 'C:\f1-data'` to preprocessing. On macOS or Linux, the equivalent commands are:

~~~bash
mkdir -p data/raw/mendeley
unzip ~/Downloads/mendeley-f1-v1.zip -d data/raw/mendeley
box_lap_dataset="$(cd data/raw/mendeley && pwd)"
# In the scratch workspace
.venv/bin/python src/preprocess.py --dataset-root "$box_lap_dataset"
.venv/bin/python src/eda.py
.venv/bin/python src/dataset.py --sequence-length 5
.venv/bin/python -m unittest discover -s tests -v
~~~

Preprocessing writes split Parquets. Sequence preparation fits transforms on the 2022–2023 histories and uses them for the validation and reserved test sequences. This preparation is separate from evaluating the 2025 test targets. The general sequence and baseline commands accept lengths 3, 5, and 10. Adding `--target-history-length 10` to both commands limits comparisons to targets with ten eligible history laps. The dedicated Phase 6B command also shares the same ten-lap feature fit across all three lengths. [Preprocessing and cohort rules](preprocessing.md) · [Sequence-length study](sequence_length_experiments.md)

## C. Restore and verify the exact frozen models

The Git distribution consists of the manifest's 30 original `best.pt` files at their recorded paths, plus the 4,494-byte frozen preprocessing metadata file. The checkpoints total **3,128,190 bytes (2.98 MiB)**. Each row below gives the exact size of each individual seed file. Weights-only inspection verified model tensors and the expected experiment configuration, target transform, epoch, and validation MAE fields. The serialized checkpoint contains no optimizer resume state.

| Frozen configuration | Seed 42 bytes | Seed 123 bytes | Seed 2026 bytes |
| --- | ---: | ---: | ---: |
| RNN FULL direct H64 | 39,601 | 39,601 | 39,601 |
| LSTM FULL direct H64 | 141,745 | 141,745 | 141,745 |
| GRU FULL direct H64 | 107,697 | 107,697 | 107,697 |
| RNN FULL residual H64 | 39,601 | 39,601 | 39,601 |
| LSTM FULL residual H64 | 141,745 | 141,745 | 141,745 |
| GRU FULL residual H64 | 107,697 | 107,697 | 107,697 |
| RNN LAPONLY H64 | 23,473 | 23,473 | 23,473 |
| LSTM LAPONLY H64 | 74,929 | 74,929 | 74,929 |
| GRU LAPONLY H64 | 57,777 | 57,777 | 57,777 |
| GRU FULL residual H128 | 308,465 | 308,465 | 308,465 |

Verify the exact published bytes from the repository root. This operation loads model state on CPU and reads the pinned metadata. It requires no sequence arrays.

~~~powershell
.\.venv\Scripts\python.exe -m src.evaluate_final --verify-manifest
~~~

~~~bash
.venv/bin/python -m src.evaluate_final --verify-manifest
~~~

### Re-evaluate frozen models in an isolated workspace

The published workspace already has `results/final_test/` and `figures/final_test/`. The evaluator rejects an authorized run when either exists. For a separate reproduction, create a scratch directory using this PowerShell setup from a published checkout. The archive contains source and runners, so the original results never enter the scratch directory.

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

Install the reference environment in the scratch directory and rebuild the five-lap arrays using workflow B. Copy the frozen manifest and checkpoint files from the published checkout. Confirm the rebuilt metadata has identical values before restoring the exact published metadata bytes. The evaluator also checks the regenerated train-array fingerprint.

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

If you choose to score the held-out season in this isolated workspace, authorize the evaluation there. Its outputs are written under the scratch directory. Keep model selection and hyperparameters frozen.

~~~powershell
.\.venv\Scripts\python.exe -u -m src.evaluate_final --confirm-test-evaluation --device cuda:0
~~~

The existing published manifest SHA256 is `1d2d3322b4a24257b003799373274b949696182aa71e5a955a6ebc4abfd6bf23`. Git is configured to preserve the bytes of that file and its referenced preprocessing metadata and checkpoint files across checkouts. [Recorded provenance](../results/final_test/evaluation.json)

## D. Independently reproduce training

Begin in a fresh scratch workspace using the source-export steps under workflow C. Use workflow B to rebuild the data. Initialize the experiment ledger with the published header so the scratch workspace records only its own runs.

~~~powershell
Get-Content -LiteralPath (Join-Path $boxLapPublished 'experiments/experiment_log.csv') -TotalCount 1 |
    Set-Content -Encoding ascii experiments/experiment_log.csv
.\.venv\Scripts\python.exe src/baseline.py --sequence-length 5
~~~

On macOS or Linux, run `.venv/bin/python src/baseline.py --sequence-length 5` after preparing the scratch ledger. The full controlled training workflow uses CUDA. Matching hardware, versions, dataset inputs, and seeds helps reproducibility. Independently trained weights may differ and can have different checkpoint hashes even when the seeds match.

### Original six configurations

The bounded smoke run uses isolated smoke outputs and at most two epochs.

~~~powershell
.\.venv\Scripts\python.exe -u -m src.train --experiment-id DL01 --architecture rnn --prediction-mode direct --device cuda --epochs 2 --smoke
~~~

Run the six full configurations in the scratch workspace with `.\experiments\run_recurrent.ps1`, or individually with these commands.

~~~powershell
.\.venv\Scripts\python.exe -u -m src.train --experiment-id DL01 --architecture rnn --prediction-mode direct --device cuda
.\.venv\Scripts\python.exe -u -m src.train --experiment-id DL02 --architecture lstm --prediction-mode direct --device cuda
.\.venv\Scripts\python.exe -u -m src.train --experiment-id DL03 --architecture gru --prediction-mode direct --device cuda
.\.venv\Scripts\python.exe -u -m src.train --experiment-id DL04 --architecture rnn --prediction-mode residual --device cuda
.\.venv\Scripts\python.exe -u -m src.train --experiment-id DL05 --architecture lstm --prediction-mode residual --device cuda
.\.venv\Scripts\python.exe -u -m src.train --experiment-id DL06 --architecture gru --prediction-mode residual --device cuda
.\.venv\Scripts\python.exe -m src.compare_recurrent
~~~

Repeat an interrupted training command with `--resume`. The later runners also skip verified complete runs and resume incomplete runs.

### Seed, length, capacity, and ablation studies

Run these commands in order in the independent training workspace. The linked phase guides contain individual commands and parameter details.

~~~powershell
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
~~~

[Individual seed runs](reproducibility.md#individual-training-commands) · [Individual length runs](sequence_length_experiments.md#individual-training) · [Individual capacity runs](hidden_size_experiments.md#individual-training) · [Individual ablation runs](feature_ablation.md#reproduction)

After all 90 runs complete in the independent workspace, run `.\.venv\Scripts\python.exe -m src.audit_validation` to verify them. Its `--freeze` option can create a separate manifest for those independently generated weights in that workspace. The published 30-checkpoint manifest and final outputs remain the reference for the submitted evaluation.

## Submission verification

Run the offline tests and frozen artifact verifier from the published repository root before staging. The complete 90-run validation audit additionally needs the unselected local checkpoints and validation sequence arrays from the original workspace.

~~~powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m src.evaluate_final --verify-manifest
git diff --exit-code -- experiments/final_evaluation_manifest.json results/final_test figures/final_test
git diff --check
git status --short --untracked-files=all
~~~

To stage the frozen artifacts manually, select exactly the manifest paths and the pinned preprocessing metadata. Stage the documentation and housekeeping edits after reviewing them separately.

~~~powershell
$boxLapManifest = Get-Content experiments/final_evaluation_manifest.json -Raw | ConvertFrom-Json
$boxLapFrozenPaths = @($boxLapManifest.models | ForEach-Object { $_.checkpoint_path }) + @($boxLapManifest.preprocessing.path)
git add -- @boxLapFrozenPaths
~~~
