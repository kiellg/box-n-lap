# Box n' Lap

**A Comparative Study of Recurrent Neural Networks for Formula 1 Race Pace Forecasting**

## Overview

This UBC CMPE 401 project compares vanilla RNN, LSTM, and GRU models for one-step lap-time forecasting. It studies the effects of prediction target, sequence length, hidden size, and input features on forecast error.

## Technical Paper

**Box n' Lap: A Comparative Study of Recurrent Neural Networks for Formula 1 Race Pace Forecasting**

Yehezkiel Geanluna P Lbn Gaol  
The University of British Columbia, 2026

This six-page technical paper documents the methodology,
90 neural training runs, controlled experiments, held-out
evaluation, and statistical analysis conducted in this project.

Prepared as an undergraduate research project for CMPE 401
using the IEEE conference paper format.

[Read the technical paper (PDF)](paper/Yehezkiel_boxnlap_v3.pdf)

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

## Training Dynamics and Fitting Analysis

The three full-feature residual runs share seed 42, hidden size 64, and a five-lap history. Training Huber loss fell in all three runs. RNN validation Huber loss was lowest at its stopping epoch, 17, so the observed run does not establish convergence on that objective. Its best validation MAE was at epoch 7. For GRU, validation Huber loss was lowest at epoch 14 and MAE at epoch 10. GRU training loss kept falling as validation loss rebounded late in the run. Ten epochs without a new lowest validation MAE ended each run, and evaluation used the selected checkpoint. [Original loss curves](figures/deep_learning/training_validation_loss.png) · [Original validation MAE curves](figures/deep_learning/validation_mae_by_epoch.png)

![Training and validation Huber loss for seed 42 full-feature residual RNN, LSTM, and GRU](figures/readme/residual_training_validation_loss.png)

*The open circle marks the validation-MAE-selected checkpoint on the validation loss curve. The square marks the final recorded epoch. Each panel ends where its run stopped.*

The full-feature LSTM's training loss fell, but neither validation Huber loss nor validation MAE improved on epoch 1. This is consistent with overfitting after the first checkpoint on this split. The lap-only LSTM reached its lowest validation loss and MAE at epoch 29, with **0.393020 s** MAE. Both validation measures rebounded by epoch 39 while training loss fell further. The ablation kept the seed, hidden size, history length, and residual target fixed. It changed both the available inputs and the trainable parameter count, from 34,113 to 17,217. [FULL history](results/deep_learning/DL05/history.csv) · [LAPONLY history](results/feature_ablation/runs/ABL_LSTM_LAPONLY_S42/history.csv)

![Training and validation loss and validation MAE for the full-feature and lap-only LSTM, with their selected checkpoints and the persistence reference](figures/readme/lstm_feature_ablation_fitting.png)

*FULL selected epoch 1 and stopped at 11. LAPONLY selected epoch 29 and stopped at 39. The persistence line is the 2024 five-lap cohort MAE of 0.415417 s.*

Increasing capacity from 32 to 64 to 128 hidden units did not consistently improve 2024 validation MAE. RNN had its lowest mean at 64, GRU at 128, and LSTM changed little. All six paired race-bootstrap intervals against the corresponding width-64 model included zero. Equal hidden widths also yield different parameter counts across architectures. The later held-out gains for the frozen lap-only models provide a separate check on generalization. [Validation MAE versus trainable parameters](figures/hidden_size/mae_vs_parameters.png) · [Capacity intervals](results/hidden_size/paired_race_bootstrap.csv)

![2024 validation MAE by architecture at hidden sizes 32, 64, and 128](figures/hidden_size/mae_vs_hidden_size.png)

*Points are mean MAE over three seeds. Error bars show one sample standard deviation across runs on the same validation cohort.*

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

The primary LSTM's held-out RMSE was **0.593263 s** and its pooled R² was **0.996520**. The per-race MAE figure shows how forecast errors vary across Grands Prix. A signed prediction error is the forecast minus the actual next-lap time. A predicted correction is the forecast minus the last completed lap time. [Held-out MAE by Grand Prix](figures/final_test/mae_by_grand_prix.png) · [2024 signed prediction errors](figures/deep_learning/residual_distributions.png) · [Predicted correction distributions](figures/feature_ablation/predicted_and_actual_change_distributions.png)

## Limitations

- The benchmark conditions on realized clean-pace eligibility. It supports conclusions about one-step forecasting on eligible laps.
- Overlapping windows and shared race conditions create dependence. The bootstrap has 22 test races, and secondary intervals are pointwise and unadjusted for multiple comparisons.
- The same validation season guided model selection and exploratory comparisons. Changes in circuits or regulations can affect performance in other seasons. [Research summary and limitations](docs/research_summary.md#limitations)

## Installation and Reproduction

Use Python 3.11 and the documented dependencies. The held-out summary figures use saved aggregate CSV and JSON files. The learning curves use the archived histories, run metrics, and validation baseline table. Both commands read the tracked outputs and save figures under `figures/readme/`. [Installation and full reproduction guide](docs/reproduction.md)

```powershell
.\.venv\Scripts\python.exe -m src.readme_visuals
.\.venv\Scripts\python.exe -m src.readme_visuals --learning-curves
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
