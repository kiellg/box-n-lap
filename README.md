# Box n' Lap

**A Comparative Study of Recurrent Neural Networks for Formula 1 Race Pace Forecasting**

## Overview

This UBC CMPE 401 project compares vanilla RNN, LSTM, and GRU models for one-step lap-time forecasting. It studies the effects of prediction target, sequence length, hidden size, and input features on forecast error.

## Dataset

The source is Tanvinur Rahman Siam's FastF1-derived event-level Parquet dataset, licensed CC BY 4.0. The study uses the 2022-2025 technical regulation era and splits the seasons chronologically. The counts below refer to next-lap targets with five eligible preceding laps. [Mendeley Data, DOI 10.17632/djr8rnjtjp.1](https://data.mendeley.com/datasets/djr8rnjtjp/1) · [Eligibility and preprocessing](docs/preprocessing.md)

| Split | Seasons | Targets |
| --- | --- | ---: |
| Training | 2022-2023 | 22,790 |
| Validation | 2024 | 15,031 |
| Held-out test | 2025 | 14,162 |

## Methodology

The benchmark uses consecutive, accurately timed laps under clear track conditions on dry tyres, excluding pit transitions. Direct models forecast next-lap time. Residual models forecast its change from the last completed lap. Reference baselines are persistence (the last completed lap), a moving average, and linear regression.

Models were selected on 2024 validation data, then frozen for final evaluation. Neural MAE averages the scores for three training seeds. Seed standard deviation measures variation across training runs on the same targets. Race-bootstrap intervals measure uncertainty across races conditional on the fitted models. [Baseline methodology](docs/baseline_methodology.md) · [Training methodology](docs/deep_learning_methodology.md) · [Frozen evaluation protocol](docs/final_evaluation_protocol.md)

## Experimental Results

On 2024 validation, lap time alone gave each architecture its lowest mean MAE among the four input sets. The lap-only LSTM achieved **0.393687 s**, compared with **0.415417 s** for persistence. [Feature ablation methodology](docs/feature_ablation.md) · [Ablation results](results/feature_ablation/configuration_summary.csv) · [Sequence length and capacity results](docs/research_summary.md)

![2024 validation MAE by architecture and feature set, with seed variability and a persistence line](figures/feature_ablation/mean_mae_by_feature_set.png)

*2024 validation on 15,031 targets. Error bars show ±1 sample standard deviation across three seeds. FULL, NOTYRE, NOIDENTITY, and LAPONLY use 67, 63, 8, and 1 inputs, respectively.*

## Held-out Evaluation

The primary lap-only residual LSTM reduced MAE by **5.15%** versus persistence, from **0.342287 s** to **0.324648 s**. The lap-only GRU had the lowest numerical MAE (**0.324415 s**). The primary contrast compares LSTM with persistence. [Configuration results](results/final_test/configuration_summary.csv) · [Seed-level results](results/final_test/seed_metrics.csv)

![2025 MAE for all frozen configurations and baselines, with the primary LSTM labeled](figures/readme/held_out_model_comparison.png)

*All ten neural configurations and three baselines share 14,162 targets across 22 Grands Prix.*

![Held-out MAE for direct and residual RNN, LSTM, and GRU with the full feature set](figures/final_test/direct_vs_residual.png)

*With matched features and hidden size 64, residual forecasting lowered mean MAE for all three architectures.*

![Relative MAE improvement over persistence in 2024 and 2025 for residual models](figures/readme/relative_mae_improvement.png)

*Improvement is measured against persistence in each season. The three lap-only models reduced held-out MAE by 4.59% to 5.22%.*

The primary LSTM's MAE difference versus persistence was **−0.017639 s**, with a **95% paired race-bootstrap interval of [−0.022547, −0.012541] s**. All four full-feature residual intervals included zero. [Saved bootstrap results](results/final_test/paired_race_bootstrap.csv)

![Paired race-bootstrap intervals for model MAE minus persistence MAE, with zero reference lines](figures/readme/paired_race_bootstrap.png)

*The bootstrap resampled whole Grands Prix 10,000 times. Negative differences favor the model. Open markers identify intervals that include zero. The two panels use different horizontal scales.*

Other held-out figures include the [accuracy versus trainable parameter count comparison](figures/final_test/accuracy_vs_complexity.png) and an [actual-versus-predicted lap-time example from the 2025 Hungarian Grand Prix](figures/final_test/example_lap_progression.png). The same evaluation cohort is used for all models in the parameter-count comparison.

## Limitations

- The benchmark conditions on realized clean-pace eligibility. It supports conclusions about one-step forecasting on eligible laps.
- Overlapping windows and shared race conditions create dependence. The bootstrap has 22 test races, and secondary intervals are pointwise and unadjusted for multiple comparisons.
- The same validation season guided model selection and exploratory comparisons. Changes in circuits or regulations can affect performance in other seasons. [Research summary and limitations](docs/research_summary.md#limitations)

## Installation and Reproduction

Use Python 3.11 and the documented dependencies. The three README plots in `figures/readme/` regenerate from aggregate CSV and JSON files with pandas and Matplotlib. The original figures linked above are included in the repository. [Installation and full reproduction guide](docs/reproduction.md)

```powershell
.\.venv\Scripts\python.exe -m src.readme_visuals
.\.venv\Scripts\python.exe -m src.evaluate_final --verify-manifest
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The supplementary ZIP contains the per-lap predictions and additional checkpoints for the full validation audit. [Archive verification and restoration](docs/reproduction.md#supplementary-archive)

## Repository Structure

| Path | Contents |
| --- | --- |
| [`src/`](src/) and [`models/`](models/) | Data preparation, forecasting models, evaluation, and plotting |
| [`experiments/`](experiments/) | Experiment runners, study ledger, and frozen manifest |
| [`results/`](results/) and [`figures/`](figures/) | Aggregate results, saved run records, and figures |
| [`docs/`](docs/) and [`tests/`](tests/) | Research documentation and offline tests |
