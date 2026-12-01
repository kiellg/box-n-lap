# Box N' Lap

**Box earlier. Lap faster.**

Box N' Lap is a proposed self-defined deep learning project for CMPE 401 at UBC. It will forecast Formula 1 race lap times from historical FastF1 data and use the best-performing model in a simplified pit stop strategy simulator. The project deadline is December 13, 2026.

## Motivation

A pit stop costs time immediately, while fresher tires can recover some of that time over later laps. Forecasting how lap times change over a stint can help estimate when that trade-off favors an earlier or later stop.

## Objectives

- Predict a driver's next race lap time from information available at the end of the current lap.
- Compare long short-term memory (LSTM) and gated recurrent unit (GRU) models against persistence and linear regression baselines.
- Use the best-performing model to compare candidate pit stop laps by projected remaining race time.

## Planned methodology

Use Formula 1 race sessions from 2022 to 2025, with 2022 and 2023 for training, 2024 for validation, and 2025 for testing. Build chronological lap sequences for each driver in each race. Fit preprocessing on training data and use only features available at the forecast cutoff. Tune the PyTorch models and run feature ablations on the validation season. Compare models using mean absolute error (MAE), root mean squared error (RMSE), and R², then evaluate the finalized configurations on 2025.

The simulator will compare candidate stops from a common race state using forecast lap times and an assumed pit lane time loss. A Streamlit dashboard is an optional extension.

## Repository structure

| Path | Purpose |
| --- | --- |
| `data/raw/` | Local FastF1 race data exports |
| `data/processed/` | Local cleaned data and model inputs |
| `src/` | Data preparation, training, evaluation, and simulation code |
| `models/` | Model definitions |
| `notebooks/` | Exploratory analysis |
| `experiments/` | Experiment configurations and run log |
| `figures/` | Plots for analysis and the report |
| `results/` | Evaluation tables and simulator outputs |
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

## Data collection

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

Rerun the same command to retry failures and resume after interruptions. The collector skips completed races with both exports present. Add `--force` to rebuild selected exports using FastF1's cache. Individual race failures are logged and collection continues. If FastF1 reaches a hard rate limit, rerun the command later to resume. Read the [data dictionary](docs/data_dictionary.md) for column definitions, timing units, and missing-data behavior.

Run the collector's offline tests with the project dependencies installed.

```bash
python -m unittest discover -s tests -v
```

## Project status

The repository scaffold and FastF1 collector are implemented. Data preparation, model training, evaluation, and simulation are planned.

- [Research proposal](docs/proposal.md)
- [Development roadmap](docs/roadmap.md)
- [Experiment log](experiments/experiment_log.csv)
