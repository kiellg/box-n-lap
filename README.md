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

Install PyTorch separately when the modeling phase begins. Use `.fastf1_cache/` for the project's local FastF1 cache when data collection begins.

## Project status

Repository scaffold initialized. Data collection, model training, evaluation, and simulation are planned.

- [Research proposal](docs/proposal.md)
- [Development roadmap](docs/roadmap.md)
- [Experiment log](experiments/experiment_log.csv)
