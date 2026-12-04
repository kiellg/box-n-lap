# Box N' Lap

**A comparative study of recurrent neural networks for Formula 1 race pace forecasting.** This CMPE 401 project at UBC predicts the next lap time from a driver's completed laps. It compares vanilla RNN, LSTM, and GRU with simple baselines and tests how the prediction target, input history, model capacity, and feature groups affect accuracy.

## Main result

On **14,162 held-out 2025 targets across 22 Grands Prix**, the frozen primary **lap-only residual LSTM** improved on persistence by **5.15%**. The MAE difference was **−0.017639 s** with a 95% paired race-bootstrap interval of **[−0.022547, −0.012541] s**. Neural MAEs average the three individual seed scores.

| Held-out configuration | MAE (s) |
| --- | ---: |
| Persistence | 0.342287 |
| Lap-only residual RNN | 0.326579 |
| **Lap-only residual LSTM (primary)** | **0.324648** |
| Lap-only residual GRU | 0.324415 |

The GRU had the lowest numerical test MAE. The primary interval compares LSTM with persistence and does not establish an ordering between LSTM and GRU. [Complete test results](results/final_test/configuration_summary.csv) · [Paired intervals](results/final_test/paired_race_bootstrap.csv)

![Held-out MAE for the frozen configurations and baselines](figures/final_test/test_model_comparison.png)

## Data and design

The source is Tanvinur Rahman Siam's *Multi-Season Formula 1 Lap Dataset with Race-Control-Based Safety Car Labels (2022-2025)*, version 1, DOI **10.17632/djr8rnjtjp.1**, licensed CC BY 4.0. The project uses the FastF1-derived event-level Parquets. [Mendeley Data](https://data.mendeley.com/datasets/djr8rnjtjp/1)

The original five-lap cohort uses 2022–2023 for training, 2024 for validation, and 2025 for held-out evaluation. It conditions on accurate, consecutive clean-pace laps and excludes pit transitions. The study completed 90 neural training runs and froze 30 checkpoints plus three reference baselines. The lap-only residual LSTM was selected on 2024, where its MAE was 0.393687 s. [Dataset and eligibility](docs/preprocessing.md) · [Methods and frozen protocol](docs/final_evaluation_protocol.md) · [Research summary and limitations](docs/research_summary.md)

## Reproduce or inspect

Use Python 3.11 and install the dependencies and PyTorch build described in the [reproduction guide](docs/reproduction.md#installation). From the repository root, verify the frozen artifacts and run the offline suite with:

```powershell
.\.venv\Scripts\python.exe -m src.evaluate_final --verify-manifest
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Git tracks all project documentation and all 54 figures, along with training histories, metrics, run configurations, aggregate results, summary CSVs, and all 30 frozen best checkpoints. The 93 per-lap prediction CSVs for validation and held-out evaluation, including baseline predictions, remain available locally and in the supplementary archive. The frozen verifier works without dataset arrays. Full validation audits use the restored predictions, additional archived best checkpoints, and prepared training and validation data. [Frozen manifest](experiments/final_evaluation_manifest.json) · [Archive verification and restoration](docs/reproduction.md#supplementary-archive)
