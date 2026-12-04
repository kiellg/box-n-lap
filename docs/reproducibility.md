# Model stability across random seeds

## Study design

Evaluate the six Phase 5 configurations at seeds 42, 123, and 2026. Reuse DL01 through DL06 at seed 42. The twelve additional experiment IDs append `_s123` or `_s2026`. The 2022-2023 training set has 22,790 eligible targets. The 2024 validation set has 15,031 targets across 23 Grands Prix. The 2025 season stays held out.

Each additional run uses its seed 42 configuration, including the five-lap histories, feature order, preprocessing, Huber loss, Adam settings, 100-epoch budget, and patience of 10. The CLI verifies that the configuration and data fingerprints match the archived run, with changes only to the experiment ID and seed. Seeded runs also use the same recorded Python, NumPy, PyTorch, CUDA version, and GPU configuration.

Direct and residual modes fit their target means and standard deviations separately using the same training cohort. A standardized Huber delta of 1 is one target standard deviation in seconds. The transition is 10.995594 s for direct forecasts and 0.665325 s for residual forecasts. Comparisons between modes therefore reflect both prediction parameterization and the effective loss threshold. [Training methodology](deep_learning_methodology.md#forecast-targets-and-optimization)

## Seed 42 reference

| Run | Configuration | 2024 validation MAE (s) |
| --- | --- | ---: |
| DL01 | RNN direct | 0.532142 |
| DL02 | LSTM direct | 0.726060 |
| DL03 | GRU direct | 0.597833 |
| DL04 | RNN residual | 0.410698 |
| DL05 | LSTM residual | 0.415167 |
| DL06 | GRU residual | 0.411703 |
| Persistence | Last completed lap time | 0.415417 |

All three residual runs scored below persistence at seed 42, with advantages from about 0.00025 s to 0.00472 s. These are single-seed observations. The multi-seed study will quantify seed variability, and the race bootstrap will estimate uncertainty conditional on the fitted runs and validation cohort.

## Seed variability

The analysis pairs every prediction with the prepared validation data by season, event, driver, and lap number and checks the actual lap time. It also checks that persistence forecasts reproduce each driver's last completed lap time. It recomputes scores from the aligned predictions.

Calculate each configuration's mean, sample standard deviation, minimum and maximum validation MAE from the three seed scores. Report mean and sample standard deviation of validation RMSE and mean validation R². Sample standard deviations use a denominator of two. Report how many seed MAEs are strictly below persistence, and calculate percentage improvement as `100 × (persistence MAE − mean model MAE) / persistence MAE`. Report mean training time and mean time per epoch, averaging each seed's recorded training time divided by its completed epoch count. Seed spread describes sensitivity to training randomness for these three runs on the fixed validation set.

## Paired race bootstrap

For each residual configuration, average the **absolute errors** of its three seeds for each target lap. Subtract persistence's absolute error on the same lap. The reported difference is **model MAE minus persistence MAE**, so a negative difference favors the model.

Use 10,000 replicates with NumPy's default generator seeded at 401. Each replicate draws 23 Grands Prix with replacement and keeps every eligible lap in each selected race. Use the same draws for each residual configuration. The replicate statistic is the sum of paired differences divided by the number of selected laps, including repeated races. The original point estimate pools all observed laps. This keeps the comparison on the same lap-weighted scale as the primary MAE benchmark. The 95% percentile interval uses the 2.5th and 97.5th percentiles of the replicate differences. [Field and Welsh, *Bootstrapping Clustered Data*](https://doi.org/10.1111/j.1467-9868.2007.00593.x)

The bootstrap holds the three fitted models per configuration fixed. Whole-race draws preserve dependence among the overlapping windows within a Grand Prix. The analysis has 23 race clusters, potential dependence across races, and model selection and early stopping on the same validation season. The intervals are descriptive, per-architecture intervals without a multiple-comparison adjustment. A lower MAE alone provides no basis for a significance claim, and the intervals do not establish performance on an unseen season.

## Reproduction

Use PowerShell from the repository root with the existing `.venv` and the prepared five-lap training and validation arrays. The first three commands below verify the offline suite, the original results, and the twelve-run plan.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m src.compare_seeds --verify-seed42
.\.venv\Scripts\python.exe -m src.compare_seeds --plan
```

To start the twelve additional runs manually, use the sequential runner. It streams training progress, skips completed runs after validating their outputs, resumes interrupted runs from `latest.pt`, and stops at the first failure. An incomplete directory without a checkpoint needs review before that ID can be used.

```powershell
.\experiments\run_seeds.ps1
```

### Individual training commands

```powershell
.\.venv\Scripts\python.exe -u -m src.train --experiment-id DL01_s123 --architecture rnn  --prediction-mode direct   --seed 123 --device cuda:0
.\.venv\Scripts\python.exe -u -m src.train --experiment-id DL02_s123 --architecture lstm --prediction-mode direct   --seed 123 --device cuda:0
.\.venv\Scripts\python.exe -u -m src.train --experiment-id DL03_s123 --architecture gru  --prediction-mode direct   --seed 123 --device cuda:0
.\.venv\Scripts\python.exe -u -m src.train --experiment-id DL04_s123 --architecture rnn  --prediction-mode residual --seed 123 --device cuda:0
.\.venv\Scripts\python.exe -u -m src.train --experiment-id DL05_s123 --architecture lstm --prediction-mode residual --seed 123 --device cuda:0
.\.venv\Scripts\python.exe -u -m src.train --experiment-id DL06_s123 --architecture gru  --prediction-mode residual --seed 123 --device cuda:0
.\.venv\Scripts\python.exe -u -m src.train --experiment-id DL01_s2026 --architecture rnn  --prediction-mode direct   --seed 2026 --device cuda:0
.\.venv\Scripts\python.exe -u -m src.train --experiment-id DL02_s2026 --architecture lstm --prediction-mode direct   --seed 2026 --device cuda:0
.\.venv\Scripts\python.exe -u -m src.train --experiment-id DL03_s2026 --architecture gru  --prediction-mode direct   --seed 2026 --device cuda:0
.\.venv\Scripts\python.exe -u -m src.train --experiment-id DL04_s2026 --architecture rnn  --prediction-mode residual --seed 2026 --device cuda:0
.\.venv\Scripts\python.exe -u -m src.train --experiment-id DL05_s2026 --architecture lstm --prediction-mode residual --seed 2026 --device cuda:0
.\.venv\Scripts\python.exe -u -m src.train --experiment-id DL06_s2026 --architecture gru  --prediction-mode residual --seed 2026 --device cuda:0
```

Repeat the original command with `--resume` to continue an interrupted individual training run. Each run writes to its experiment ID directory under `results/deep_learning/` and adds its own row to the experiment log.

### Analysis after all 18 runs finish

```powershell
.\.venv\Scripts\python.exe -m src.compare_seeds
```

The command requires all valid, completed runs before writing outputs. It writes `seed_metrics.csv`, `configuration_summary.csv`, `paired_race_bootstrap.csv`, and `mae_by_grand_prix.csv` under `results/reproducibility/`. The six 300 DPI figures in `figures/reproducibility/` cover mean MAE and seed standard deviation, individual seed results, paired direct and residual results, paired race bootstrap intervals, comparisons by Grand Prix, and MAE versus trainable parameter count.
