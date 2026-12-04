# Box n' Lap

![Box n' Lap. Box earlier. Lap faster. Formula 1 race pace forecasting with RNN, LSTM, and GRU, 2022-2025.](figures/readme/banner.svg)

Box n' Lap is a UBC CMPE 401 research project comparing recurrent neural networks for next-lap time forecasting. It predicts clean race pace from completed laps. The benchmark excludes pit transitions and covers one-step forecasts.

## Key results

- The **frozen primary lap-only residual LSTM** reduced held-out mean absolute error (MAE) by **5.15%** versus persistence, from **0.342287 s** to **0.324648 s**. Persistence uses the last completed lap as the next-lap prediction.
- The lap-only residual GRU had the lowest numerical held-out MAE (**0.324415 s**). The primary comparison was LSTM versus persistence. [Full test results](results/final_test/configuration_summary.csv)

## Dataset

The original cohort uses five consecutive clean-pace laps to forecast the next eligible lap. Tanvinur Rahman Siam's FastF1-derived event Parquets cover the 2022-2025 technical regulation era and are licensed CC BY 4.0. [Mendeley Data, DOI 10.17632/djr8rnjtjp.1](https://data.mendeley.com/datasets/djr8rnjtjp/1) · [Eligibility and preprocessing](docs/preprocessing.md)

![Five-lap target counts. Training 2022-2023: 22,790; validation 2024: 15,031; held-out test 2025: 14,162.](figures/readme/dataset_timeline.svg)

## Held-out model comparison

All ten frozen neural configurations and three reference baselines share 14,162 targets across 22 Grands Prix. Neural MAEs average three seed scores. With matched full inputs and hidden size 64, predicting the change from the last lap lowered held-out MAE for each architecture. [Frozen evaluation protocol](docs/final_evaluation_protocol.md) · [Seed-level test metrics](results/final_test/seed_metrics.csv)

![Held-out MAE leaderboard for all configurations and baselines. Shading highlights lap-only residual models, and the primary LSTM is labeled.](figures/readme/test_leaderboard.svg)

![Held-out MAE for direct and residual RNN, LSTM, and GRU with matched full features and hidden size 64. Error bars show one standard deviation across seeds.](figures/readme/direct_vs_residual.svg)

## Feature ablation and generalization

Lap time alone gave each architecture its lowest mean MAE among the four feature sets on 2024 validation. All three frozen lap-only models retained a **4.59% to 5.22%** advantage over 2025 persistence. The full-feature residual configurations gained at most **1.16%** on the held-out season. [Feature ablation methodology](docs/feature_ablation.md) · [Validation ablation results](results/feature_ablation/configuration_summary.csv)

![2024 validation MAE and seed variability for FULL, NOTYRE, NOIDENTITY, and LAPONLY, with the persistence reference.](figures/readme/feature_ablation.svg)

![Relative MAE improvement over each season's persistence baseline. The lap-only models improved on persistence in both seasons.](figures/readme/validation_vs_test.svg)

## Statistical evidence

The primary LSTM's MAE difference versus persistence was **−0.017639 s**, with a **95% paired race-bootstrap interval of [−0.022547, −0.012541] s**. The bootstrap resampled whole Grands Prix. All full-feature residual intervals included zero. Secondary comparisons are exploratory. [Bootstrap table](results/final_test/paired_race_bootstrap.csv) · [Research summary and limitations](docs/research_summary.md)

![95% paired race-bootstrap intervals against persistence. Negative values favor the model. Open markers indicate intervals that include zero.](figures/readme/paired_bootstrap.svg)

## Reproduce or inspect

Use Python 3.11 and the documented dependencies. From the repository root, regenerate the graphics from the saved aggregate results, verify the 30 frozen checkpoints, or run the offline tests. [Installation and reproduction](docs/reproduction.md)

```powershell
.\.venv\Scripts\python.exe -m src.readme_visuals
.\.venv\Scripts\python.exe -m src.evaluate_final --verify-manifest
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The supplementary ZIP contains the 93 per-lap prediction CSVs and the additional checkpoints needed for the full validation audit. Verify its checksum and use the restoration script to recover files at their original paths. [Supplementary archive instructions](docs/reproduction.md#supplementary-archive) · [Frozen manifest](experiments/final_evaluation_manifest.json)
