# Box N' Lap: A Comparative Study of Recurrent Neural Networks for Formula 1 Race Pace Forecasting

Box N' Lap is an instructor-approved self-defined project for CMPE 401 at UBC. It will compare recurrent architectures for forecasting the next Formula 1 race lap using the 2022-2025 Mendeley event-level lap dataset.

## Motivation

Recent lap times and race context can help predict a driver's next lap. Comparing recurrent architectures on the same laps tests whether gated models improve forecasts over a vanilla recurrent network and simple baselines.

## Objectives

- **Primary objective.** Compare vanilla recurrent neural networks (RNNs), long short-term memory (LSTM), and gated recurrent unit (GRU) models for next-lap forecasting. Use persistence, moving average, and linear regression as reference baselines.
- Compare direct lap-time prediction with residual prediction relative to the last completed lap.
- Investigate the effects of sequence length and model complexity.
- Evaluate the contribution of tyre and race-context features.
- Investigate a simplified pit-stop simulation as an extended application if multi-lap forecasts and pit-loss assumptions support a defensible comparison.

## Planned methodology

Use 2022-2023 for training, 2024 for validation, and 2025 for testing. The four seasons span the technical regulation era that began with the 2022 aerodynamic rules. Keeping the splits within this era limits the shift in lap-pace conditions associated with major rule changes, including the 2026 redesign of the chassis, aerodynamics, and power unit. [FIA overview of the regulation changes](https://www.fia.com/news/f1s-new-era-everything-you-need-know-about-how-fia-making-formula-1-more-competitive-more)

Build consecutive lap histories within each driver and race. Predict lap `t+1` using completed-lap information through lap `t`. The clean-pace benchmark conditions evaluation on the target lap meeting eligibility criteria. Fit scalers and encoders on training data, tune models and run ablations on the same 2024 targets, then freeze configurations before evaluating 2025 using MAE, RMSE, and R².

## Repository structure

| Path | Purpose |
| --- | --- |
| `data/raw/` | Local Mendeley release |
| `data/processed/` | Local canonical laps, chronological splits, and prepared sequence arrays |
| `src/` | Data preparation, training, evaluation, and simulation code |
| `models/` | Model definitions |
| `notebooks/` | Exploratory analysis |
| `experiments/` | Experiment configurations and run log |
| `figures/eda/` | Training-only exploratory figures |
| `figures/baseline/` | Validation figures for the three baselines |
| `results/` | Data preparation summaries and baseline validation outputs |
| `checkpoints/` | Local model weights |
| `tests/` | Tests for model inputs, data splits, and pipeline behavior |
| `docs/` | Project proposal and roadmap |

## Installation

From the repository root, create a Python virtual environment and install the initial dependencies.

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### macOS or Linux

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Install the CUDA build of PyTorch separately for the recurrent workflow and the full offline test suite. If the environment already passes the CUDA check, reuse it. [Verified setup](docs/deep_learning_methodology.md#environment)

## Dataset

The event-level Parquets from version 1 of Tanvinur Rahman Siam's *Multi-Season Formula 1 Lap Dataset with Race-Control-Based Safety Car Labels (2022-2025)* are the project's sole data source. Siam derived the dataset from FastF1. The release is licensed CC BY 4.0 and its DOI is `10.17632/djr8rnjtjp.1`. Use **Download All** and save the ZIP as `mendeley-f1-v1.zip` in your Downloads folder. [Mendeley Data download](https://data.mendeley.com/datasets/djr8rnjtjp/1)

From the repository root, extract the archive so the nested `datasets/year=*/event=*_session=R.parquet` paths are preserved. If the download contains a nested release archive, extract that archive too. For Windows, use PowerShell.

```powershell
New-Item -ItemType Directory -Force .\data\raw\mendeley | Out-Null
tar -xf "$env:USERPROFILE\Downloads\mendeley-f1-v1.zip" -C .\data\raw\mendeley
```

On macOS or Linux, run the equivalent commands.

```bash
mkdir -p data/raw/mendeley
unzip ~/Downloads/mendeley-f1-v1.zip -d data/raw/mendeley
```

The release includes five pre-season events tagged `R`. Preprocessing excludes them. The Grand Prix files cover 90 races and omit Miami 2023 and Spain 2025. Weather is already joined to laps and the original weather observation timestamps are unavailable, so initial forecasting inputs omit weather. See the [dataset audit](docs/dataset_audit.md) for coverage and provenance.

## Preprocessing and EDA

Run from the repository root with the environment's Python. On PowerShell, use the following commands.

```powershell
.\.venv\Scripts\python.exe src/preprocess.py --dataset-root .\data\raw\mendeley
.\.venv\Scripts\python.exe src/eda.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

On macOS or Linux, use the following commands.

```bash
.venv/bin/python src/preprocess.py --dataset-root data/raw/mendeley
.venv/bin/python src/eda.py
.venv/bin/python -m unittest discover -s tests -v
```

If Windows extraction hits a path limit, extract under a shorter path such as `C:\f1-data` and pass `--dataset-root 'C:\f1-data'` to preprocessing. The pipeline looks recursively for the event Parquets. It writes a canonical Grand Prix table and full-row season splits under `data/processed/`, with eligibility flags and continuous history lengths. EDA reads `train.parquet` and writes six 300 DPI PNGs under `figures/eda/`. Both commands write JSON summaries under `results/`. See the [preprocessing guide](docs/preprocessing.md) and [data dictionary](docs/data_dictionary.md).

## Sequence preparation and baselines

After generating the Phase 3 Parquets, run these commands from the repository root in PowerShell.

```powershell
.\.venv\Scripts\python.exe src/dataset.py --sequence-length 5
.\.venv\Scripts\python.exe src/baseline.py --sequence-length 5
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

On macOS or Linux, run the equivalent commands.

```bash
.venv/bin/python src/dataset.py --sequence-length 5
.venv/bin/python src/baseline.py --sequence-length 5
.venv/bin/python -m unittest discover -s tests -v
```

Five historical laps is the default. The sequence command fits imputation, scaling, and encoding on training histories and saves NumPy arrays and feature metadata under `data/processed/sequences_5/`. The baseline command reads the training and validation arrays, fits linear regression on 2022 and 2023, and evaluates all three models on the same 2024 targets. The 2025 arrays are reserved for final evaluation.

Both commands accept `--sequence-length 3`, `5`, or `10`. To compare lengths on common targets, pass `--target-history-length 10` to both commands for each length. This requires each target to have ten eligible preceding laps. Output CSVs and figures reflect the latest run. The experiment log keeps one entry per model, sequence length, and target-history requirement. See the [baseline methodology](docs/baseline_methodology.md) for features, scores, and output definitions.

## Phase 5A verification

From the repository root, run the offline suite and a bounded GPU smoke check with the existing sequence arrays.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -u -m src.train --experiment-id DL01 --architecture rnn --prediction-mode direct --device cuda --epochs 2 --smoke
```

Add `--smoke --epochs 2` to any of the six commands below to check its configuration. Smoke runs use at most 2,048 training and 1,024 validation examples and write to `results/deep_learning_smoke/`. Each experiment ID has its own directory. Use a distinct ID for a new smoke run, or append `--resume` to the original command to recover an interrupted one.

## Full training commands for Phase 5B

These commands produced the six archived seed 42 runs. They use the same prepared training and validation arrays and a maximum of 100 epochs. Their progress and epoch summaries stream to the terminal.

```powershell
.\.venv\Scripts\python.exe -u -m src.train --experiment-id DL01 --architecture rnn  --prediction-mode direct   --device cuda
.\.venv\Scripts\python.exe -u -m src.train --experiment-id DL02 --architecture lstm --prediction-mode direct   --device cuda
.\.venv\Scripts\python.exe -u -m src.train --experiment-id DL03 --architecture gru  --prediction-mode direct   --device cuda
.\.venv\Scripts\python.exe -u -m src.train --experiment-id DL04 --architecture rnn  --prediction-mode residual --device cuda
.\.venv\Scripts\python.exe -u -m src.train --experiment-id DL05 --architecture lstm --prediction-mode residual --device cuda
.\.venv\Scripts\python.exe -u -m src.train --experiment-id DL06 --architecture gru  --prediction-mode residual --device cuda
```

To resume, repeat the interrupted command with `--resume`. To run all six sequentially in a fresh results directory, use `.\experiments\run_recurrent.ps1`. It stops at the first failed or interrupted experiment.

After all six full runs finish, create the comparison tables and 300 DPI figures.

```powershell
.\.venv\Scripts\python.exe -m src.compare_recurrent
```

The comparison checks that all nine models share the same validation targets. It writes tables under `results/deep_learning/` and figures under `figures/deep_learning/`. [Training and evaluation methodology](docs/deep_learning_methodology.md)

## Phase 6A reproducibility and model stability

Verify the archived seed 42 outputs and preview the twelve-run plan from the repository root in PowerShell.

```powershell
.\.venv\Scripts\python.exe -m src.compare_seeds --verify-seed42
.\.venv\Scripts\python.exe -m src.compare_seeds --plan
```

To start the additional training manually, run `.\experiments\run_seeds.ps1`. It skips verified completed runs and resumes runs with a latest checkpoint. For an individual run, for example DL01 with seed 123, use the corresponding command below. [All twelve individual commands](docs/reproducibility.md#individual-training-commands)

```powershell
.\.venv\Scripts\python.exe -u -m src.train --experiment-id DL01_s123 --architecture rnn --prediction-mode direct --seed 123 --device cuda:0
```

After all 18 runs are complete, generate the seed summaries, paired race bootstrap intervals, and six 300 DPI figures.

```powershell
.\.venv\Scripts\python.exe -m src.compare_seeds
```

Outputs go to `results/reproducibility/` and `figures/reproducibility/`. [Statistical methodology and outputs](docs/reproducibility.md)

## Phase 6B sequence length

The length study uses residual prediction with 3, 5, and 10 input laps, three architectures, and three seeds. All 27 runs use the same targets, selected by the ten-lap eligibility requirement. The recalculated persistence MAE is 0.440691 s on this 2024 cohort. [Sequence-length design and baseline results](docs/sequence_length_experiments.md)

From the repository root in PowerShell, prepare the train and validation arrays and reference baselines, preview the run plan, and start training manually when ready.

```powershell
.\.venv\Scripts\python.exe -m src.sequence_length_data
.\.venv\Scripts\python.exe -m src.compare_sequence_lengths --plan
.\experiments\run_sequence_lengths.ps1
```

The runner skips verified completed runs and resumes interrupted runs. After all 27 finish, generate the comparison tables and 300 DPI figures.

```powershell
.\.venv\Scripts\python.exe -m src.compare_sequence_lengths
```

For individual training commands, use the sequence-length guide. [Individual runs and resuming](docs/sequence_length_experiments.md#individual-training)

## Phase 6C model capacity

Compare residual RNN, LSTM, and GRU models at hidden sizes 32, 64, and 128 on the original five-lap cohort. The study reuses nine Phase 6A width-64 runs and schedules eighteen new runs. From the repository root in PowerShell, verify the archives and preview the plan.

```powershell
.\.venv\Scripts\python.exe -m src.compare_hidden_sizes --verify-reuse
.\.venv\Scripts\python.exe -m src.compare_hidden_sizes --plan
```

Start new runs manually with `.\experiments\run_hidden_sizes.ps1`. The runner skips verified completed runs and resumes interruptions. Once all eighteen new runs finish, generate the capacity comparison, paired bootstrap intervals, and Pareto frontier.

```powershell
.\.venv\Scripts\python.exe -m src.compare_hidden_sizes
```

Results and 300 DPI figures go to `results/hidden_size/` and `figures/hidden_size/`. [Design, parameter counts, and individual training commands](docs/hidden_size_experiments.md)

## Phase 7 feature ablation

Compare residual RNN, LSTM, and GRU with four input sets on the original five-lap cohort. The study reuses nine full-feature runs and schedules 27 new ablations. Preview the plan and inspect the archived residual diagnostics from the repository root.

```powershell
.\.venv\Scripts\python.exe -m src.compare_feature_ablation --plan
.\.venv\Scripts\python.exe -m src.compare_feature_ablation --diagnose-archives
```

Start training manually with `.\experiments\run_feature_ablation.ps1`. The runner resumes interrupted runs and skips verified completed runs. After all 27 new runs finish, generate the comparison tables, diagnostics, and seven 300 DPI figures.

```powershell
.\.venv\Scripts\python.exe -m src.compare_feature_ablation
```

Results and figures go to `results/feature_ablation/` and `figures/feature_ablation/`. [Feature definitions, diagnostics, and individual training commands](docs/feature_ablation.md)

## Phase 8A frozen evaluation

The validation audit verified 90 completed neural runs. The final manifest freezes 30 best checkpoints across ten configurations and all three seeds. LSTM LAPONLY H64 is the primary validation-selected configuration, with persistence as its primary reference. [Frozen manifest](experiments/final_evaluation_manifest.json) · [Evaluation protocol](docs/final_evaluation_protocol.md)

Run the audit and verify the frozen artifacts from the repository root in PowerShell. These commands read training and validation artifacts and verify checkpoints.

```powershell
.\.venv\Scripts\python.exe -m src.audit_validation
.\.venv\Scripts\python.exe -m src.evaluate_final --verify-manifest
```

After explicit authorization of Phase 8B, this command opens the held-out 2025 sequences and produces the final tables and figures.

```powershell
.\.venv\Scripts\python.exe -u -m src.evaluate_final --confirm-test-evaluation --device cuda:0
```

The output directories are `results/final_test/` and `figures/final_test/`. Model selection and hyperparameters are frozen before the 2025 results are observed.

## Project status

The instructor approved the project. The data pipeline and all major 2024 validation studies through feature ablation are complete. Phase 8A froze the final comparison. The 2025 evaluation awaits explicit authorization, and pit-stop simulation is an optional extension.

- [Research proposal](docs/proposal.md)
- [Development roadmap](docs/roadmap.md)
- [Experiment log](experiments/experiment_log.csv)
