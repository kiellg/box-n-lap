# Sequence-length experiments

## Controlled design

Test whether extending the input history changes next-lap forecast accuracy for vanilla RNN, LSTM, and GRU. The design crosses 3 architectures, 3 input lengths (3, 5, and 10 laps), and 3 seeds (42, 123, and 2026) for 27 new runs. Every run predicts a residual from the last completed lap. The Phase 5 settings are hidden size 64, one layer, dropout 0, batch size 128, Adam with learning rate 0.001, Huber delta 1 in standardized units, and up to 100 epochs with validation-MAE patience of 10. [Original training methodology](deep_learning_methodology.md)

Phase 6A mean residual MAEs were 0.408593 s for RNN, 0.415292 s for LSTM, and 0.410847 s for GRU, compared with persistence at 0.415417 s. All three seeds of each residual architecture scored below persistence. All three paired race bootstrap intervals included zero. Those results motivate the history-length study. [Phase 6A configuration summary](../results/reproducibility/configuration_summary.csv) · [Phase 6A paired intervals](../results/reproducibility/paired_race_bootstrap.csv)

## Common target cohort and transformation

Every target and its preceding ten laps meet the existing clean-pace eligibility rules. The prepared cohort has 13,399 targets from 2022-2023 and 10,127 targets across 22 Grands Prix in 2024. The pipeline fits the existing feature transformation once on the unique rows belonging to eligible ten-lap training histories. It transforms both ten-lap splits, then takes the final 3 or 5 rows of each encoded history for the shorter inputs. The ordered 67 feature columns, ordered target keys, target times, and last completed lap times are identical across lengths. Each length fits the same training residual mean of 0.033084 s and scale of 0.693678 s.

The original five-lap analysis used five eligible preceding laps, yielding 22,790 training targets and 15,031 validation targets. Phase 6B requires ten eligible preceding laps even for a five-lap input. This changes the training and validation populations, changes which historical rows fit preprocessing, and changes the persistence MAE from 0.415417 s to 0.440691 s. Compare lengths and architectures using the Phase 6B runs and baselines, which share the same cohort.

The preparation command opens only the existing `train.parquet` and `validation.parquet`. It saves three train/validation pairs with preprocessing metadata and fingerprints under `data/processed/sequence_length/`. Use this command to reproduce the shared transformation. The general sequence builder fits preprocessing for its selected input length.

## Verified reference baselines

Persistence predicts the last observed lap time and produces identical predictions at all three lengths. Moving average takes the mean over the selected history, while linear regression fits separate models to the flattened transformed training histories. The reference tables include per-target predictions, aggregate metrics, and per-race MAE. [Common-cohort baseline metrics](../results/sequence_length/baselines/metrics.csv)

| Input history | Persistence MAE (s) | Moving average MAE (s) | Linear regression MAE (s) |
| ---: | ---: | ---: | ---: |
| 3 | 0.440691 | 0.444385 | 0.444491 |
| 5 | 0.440691 | 0.459928 | 0.445245 |
| 10 | 0.440691 | 0.499804 | 0.444970 |

## Comparative analysis

The analysis checks experiment settings, fitted-feature order, train and validation data fingerprints, completed histories, and saved predictions. It aligns predictions by season, Grand Prix, driver, and lap and verifies actual lap times. Report mean validation MAE and its sample standard deviation across the three seeds, mean RMSE, mean R², trainable parameters, mean training duration, and mean per-seed time per epoch. Percentage improvement is 100 times the persistence MAE minus the model's mean MAE, divided by the persistence MAE. Positive improvement favors the model.

For the paired bootstrap, average each configuration's absolute errors across seeds for every target lap. Compare each configuration with persistence and compare the 3- and 10-lap settings with their architecture's 5-lap setting. The difference is **model MAE minus reference MAE in seconds**. Negative differences favor the model. Draw complete Grands Prix with replacement 10,000 times using seed 401 and common draws for all 15 contrasts. Sum the paired lap errors and divide by the number of laps in the sampled races, including repeated races. Use the 2.5th and 97.5th percentiles of the draws for a 95% percentile interval. [Phase 6A race bootstrap methodology](reproducibility.md#paired-race-bootstrap)

The race intervals hold the trained models fixed. The seed standard deviation describes variation across training runs on the fixed validation cohort. The 15 intervals are pointwise and unadjusted for multiple comparisons. Treat the findings as exploratory. The number of races, dependence across observations, and model selection on 2024 limit inference. A validation improvement alone does not establish that a longer history will improve future forecasts.

## Reproduction

From the repository root in PowerShell, prepare and validate the common inputs, then preview the plan.

```powershell
.\.venv\Scripts\python.exe -m src.sequence_length_data
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m src.compare_sequence_lengths --plan
```

Start the sequential runner manually. It streams per-epoch progress, verifies completed runs before skipping them, and resumes interrupted runs from their latest checkpoint. It stops on a failed experiment.

```powershell
.\experiments\run_sequence_lengths.ps1
```

### Individual training

Choose the architecture, length, and seed. Match them in the ID and arguments. Always use `--target-history-length 10`.

```powershell
.\.venv\Scripts\python.exe -u -m src.train --experiment-id SEQ_RNN_L3_S42 --architecture rnn --prediction-mode residual --sequence-length 3 --target-history-length 10 --seed 42 --device cuda:0
.\.venv\Scripts\python.exe -u -m src.train --experiment-id SEQ_LSTM_L5_S123 --architecture lstm --prediction-mode residual --sequence-length 5 --target-history-length 10 --seed 123 --device cuda:0
.\.venv\Scripts\python.exe -u -m src.train --experiment-id SEQ_GRU_L10_S2026 --architecture gru --prediction-mode residual --sequence-length 10 --target-history-length 10 --seed 2026 --device cuda:0
```

For any of the 27 combinations, set the values in this PowerShell command. Repeat the training command with `--resume` to continue an interrupted run.

```powershell
$architecture = 'gru'
$length = 3
$seed = 123
$experimentId = "SEQ_$($architecture.ToUpperInvariant())_L${length}_S${seed}"
.\.venv\Scripts\python.exe -u -m src.train --experiment-id $experimentId --architecture $architecture --prediction-mode residual --sequence-length $length --target-history-length 10 --seed $seed --device cuda:0
```

Each run saves its results under `results/sequence_length/runs/<experiment-id>/`.

### Analysis after training

```powershell
.\.venv\Scripts\python.exe -m src.compare_sequence_lengths
```

The command requires all 27 valid, completed runs. It writes `seed_metrics.csv`, `configuration_summary.csv`, `paired_race_bootstrap.csv`, and `mae_by_grand_prix.csv` under `results/sequence_length/`. The six figures under `figures/sequence_length/` cover mean MAE and seed variability, architecture comparisons, individual seeds, persistence improvement, training efficiency, and paired bootstrap intervals. Each figure is saved at 300 DPI. Baseline outputs are stored under `results/sequence_length/baselines/`.
