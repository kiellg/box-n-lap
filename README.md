# Box N' Lap

**Box earlier. Lap faster.**

Box N' Lap is a proposed self-defined deep learning project for CMPE 401 at UBC. It will forecast Formula 1 race lap times from the Mendeley event-level lap dataset and use the best-performing model in a simplified pit stop strategy simulator. The project deadline is December 13, 2026.

## Motivation

A pit stop costs time immediately, while fresher tires can recover some of that time over later laps. Forecasting how lap times change over a stint can help estimate when that trade-off favors an earlier or later stop.

## Objectives

- Predict a driver's next race lap time from information available at the end of the current lap.
- Compare long short-term memory (LSTM) and gated recurrent unit (GRU) models against persistence and linear regression baselines.
- Use the best-performing model to compare candidate pit stop laps by projected remaining race time.

## Planned methodology

Use Formula 1 race sessions from 2022 to 2025, with 2022 and 2023 for training, 2024 for validation, and 2025 for testing. Build consecutive lap histories within each driver and race. Predict lap `t+1` using completed-lap information through lap `t`. The clean-pace benchmark conditions evaluation on the target lap meeting eligibility criteria. Fit any future scalers or encoders on training data. Tune models and run ablations on 2024, then evaluate the finalized configurations on 2025 using MAE, RMSE, and R².

The simulator will compare candidate stops from a common race state using forecast lap times and an assumed pit lane time loss. A Streamlit dashboard is an optional extension.

## Repository structure

| Path | Purpose |
| --- | --- |
| `data/raw/` | Local Mendeley release and optional FastF1 exports |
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

Install PyTorch separately when the modeling phase begins.

## Primary dataset

Download version 1 of Tanvinur Rahman Siam's *Multi-Season Formula 1 Lap Dataset with Race-Control-Based Safety Car Labels (2022-2025)* using **Download All**. Save the ZIP as `mendeley-f1-v1.zip` in your Downloads folder. The release is licensed CC BY 4.0 and its DOI is `10.17632/djr8rnjtjp.1`. [Mendeley Data download](https://data.mendeley.com/datasets/djr8rnjtjp/1)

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

## Optional FastF1 collection

Run these commands from the repository root with the environment's Python. FastF1 3.10.0 requires an F1 TV Access, Pro, or Premium account to download historical lap timing and weather from Formula 1. Sign in through the FastF1 CLI if you need to establish or renew authentication. [FastF1 account documentation](https://github.com/theOehrly/Fast-F1/blob/main/docs/api_reference/accounts_auth.rst)

```bash
python -m fastf1 auth f1tv --authenticate
```

Start with Bahrain 2024, round 1. After checking its exports, run the four-season collection.

```bash
python src/collect_data.py --years 2024 --rounds 1
python src/collect_data.py --years 2022 2023 2024 2025
```

`--rounds` selects the listed Grand Prix round numbers in each requested year. The collector loads the full race session and writes separate lap and timestamped weather CSVs under `data/raw/<year>/`. It keeps a per-race record in `data/raw/collection_summary.csv` and reuses the `.fastf1_cache/` cache on subsequent runs.

Rerun the same command to retry failures and resume after interruptions. The collector skips completed races with both exports present. Add `--force` to rebuild selected exports using FastF1's cache. Individual race failures are logged and collection continues. If FastF1 reaches a hard rate limit, rerun the command later to resume. The preprocessing pipeline reads the Mendeley Parquets independently of these optional exports.

## Project status

The Mendeley audit, preprocessing, training-only EDA, and validation baselines are complete. Recurrent models, final test evaluation, and pit-stop simulation are planned.

- [Research proposal](docs/proposal.md)
- [Development roadmap](docs/roadmap.md)
- [Experiment log](experiments/experiment_log.csv)
