# Box n' Lap research summary

Box n' Lap compares one-step Formula 1 lap-time forecasts on a clean-pace cohort. All model development used 2022–2023 for training and 2024 for validation. The 2025 test season was scored after model selection was frozen. The experiment ledger contains 90 unique neural training runs across the architecture, seed, sequence-length, capacity, and feature studies. The final evaluation used 30 frozen checkpoints and three reference baselines. [Experiment ledger](../experiments/experiment_log.csv) · [Frozen evaluation protocol](final_evaluation_protocol.md)

## Architecture and seed stability on 2024 validation

The first comparison used seed 42, full features, and five completed laps. The three-seed study added seeds 123 and 2026 on the same 15,031 validation targets. Persistence, moving average, and linear regression achieved 0.415417, 0.449215, and 0.432181 s MAE, respectively. [Initial validation comparison](../results/deep_learning/comparison_metrics.csv) · [Three-seed summary](../results/reproducibility/configuration_summary.csv)

| Architecture | Seed 42 direct MAE (s) | Seed 42 residual MAE (s) | Direct mean ± seed SD (s) | Residual mean ± seed SD (s) |
| --- | ---: | ---: | ---: | ---: |
| Vanilla RNN | 0.532142 | 0.410698 | 0.533784 ± 0.012190 | 0.408593 ± 0.002518 |
| LSTM | 0.726060 | 0.415167 | 0.724215 ± 0.023580 | 0.415292 ± 0.000114 |
| GRU | 0.597833 | 0.411703 | 0.615345 ± 0.017032 | 0.410847 ± 0.002172 |

All nine full-feature residual seed runs scored below persistence. Each of the three pointwise paired race-bootstrap intervals against persistence included zero. The seed SDs describe variation among training runs on the same cohort. The race intervals describe uncertainty over races with the fitted models held fixed. [Three-seed paired intervals](../results/reproducibility/paired_race_bootstrap.csv)

## Sequence length on a common 2024 cohort

The 3-, 5-, and 10-lap inputs all required ten eligible preceding laps, giving **13,399 training and 10,127 validation targets**. The shared transform used unique rows from eligible ten-lap training histories. Shorter inputs used the last 3 or 5 encoded laps. The five-lap results in this study use a smaller cohort and a different feature fit than the original five-lap benchmark. Persistence was 0.440691 s on the length-study cohort. [Experimental design](final_evaluation_protocol.md#models-and-training) · [Saved metrics](../results/sequence_length/configuration_summary.csv)

| Architecture | 3 laps mean MAE (s) | 5 laps mean MAE (s) | 10 laps mean MAE (s) |
| --- | ---: | ---: | ---: |
| Vanilla RNN | 0.431473 | **0.429714** | 0.433243 |
| LSTM | 0.440442 | 0.440610 | 0.440651 |
| GRU | 0.436315 | 0.435241 | 0.430798 |

Five-lap RNN had the lowest mean MAE. GRU improved numerically as history length increased. Its ten-lap versus five-lap paired interval included zero, so the point estimates give limited evidence about the effect of longer histories. [Paired length contrasts](../results/sequence_length/paired_race_bootstrap.csv)

## Hidden size on the original 2024 cohort

The capacity study held five-lap inputs, full features, and residual forecasting fixed. It reused the nine width-64 runs. [Capacity results](../results/hidden_size/configuration_summary.csv)

| Architecture | H32 mean MAE (s) | H64 mean MAE (s) | H128 mean MAE (s) |
| --- | ---: | ---: | ---: |
| Vanilla RNN | 0.409151 | 0.408593 | 0.409327 |
| LSTM | 0.415198 | 0.415292 | 0.415296 |
| GRU | 0.411031 | 0.410847 | **0.406833** |

RNN H32 (3,265 parameters), RNN H64 (8,577), and GRU H128 (75,777) formed the validation MAE and parameter-count Pareto frontier. All six paired intervals versus the architecture's H64 reference included zero. The GRU H128 result justifies including it as the strongest observed full-feature capacity configuration in the frozen test comparison. [Pareto frontier](../results/hidden_size/pareto_frontier.csv) · [Capacity paired intervals](../results/hidden_size/paired_race_bootstrap.csv)

## Feature ablation and residual diagnostics on 2024 validation

The ablation used width 64, residual forecasting, and the original five-lap cohort. The encoded feature sets were FULL (67), NOTYRE (63), NOIDENTITY (8), and LAPONLY (1). NOTYRE removed explicit tyre age and compound inputs while keeping stint and lap number as possible proxies. [Experimental design](final_evaluation_protocol.md#models-and-training) · [Saved metrics](../results/feature_ablation/configuration_summary.csv)

| Architecture | FULL mean MAE (s) | NOTYRE | NOIDENTITY | LAPONLY |
| --- | ---: | ---: | ---: | ---: |
| Vanilla RNN | 0.408593 | 0.408353 | 0.401206 | 0.398214 |
| LSTM | 0.415292 | 0.415319 | 0.398361 | **0.393687** |
| GRU | 0.410847 | 0.409680 | 0.398357 | 0.393941 |

LAPONLY and NOIDENTITY had lower MAE for all three architectures than both persistence and the corresponding full-feature model. The pointwise intervals for those contrasts were below zero, while the NOTYRE intervals included zero. These exploratory validation comparisons do not identify a causal effect of a feature group. [Ablation paired intervals](../results/feature_ablation/paired_race_bootstrap.csv)

| Architecture | FULL mean absolute correction (s) | LAPONLY mean absolute correction (s) | FULL correlation with actual changes | LAPONLY correlation |
| --- | ---: | ---: | ---: | ---: |
| Vanilla RNN | 0.098007 | 0.106681 | 0.234 | 0.311 |
| LSTM | 0.027653 | 0.156665 | 0.003 | 0.345 |
| GRU | 0.096328 | 0.147653 | 0.213 | 0.345 |

Full-feature LSTM had small corrections and weak alignment with actual changes. All three full-feature LSTM seeds selected epoch 1, while the median for lap-only LSTM was 37. The saved curves describe optimization and validation behavior. They provide no direct measurement of gradient magnitudes. [Residual diagnostics](../results/feature_ablation/residual_diagnostics_summary.csv) · [Seed 42 full-feature LSTM curve](../results/deep_learning/DL05/history.csv) · [Seed 42 lap-only LSTM curve](../results/feature_ablation/runs/ABL_LSTM_LAPONLY_S42/history.csv)

## Frozen held-out evaluation on 2025

The 14,162 targets across 22 eligible Grands Prix are common to every final model. Metrics average individual seed scores. The three baselines each produce a single score. [Configuration summary](../results/final_test/configuration_summary.csv) · [Individual seed metrics](../results/final_test/seed_metrics.csv)

| Configuration | 2024 mean MAE (s) | 2025 mean MAE (s) | 2025 MAE seed SD (s) | 2025 mean RMSE (s) | 2025 mean R² |
| --- | ---: | ---: | ---: | ---: | ---: |
| Persistence | 0.415417 | 0.342287 | | 0.635217 | 0.996010 |
| Moving average | 0.449215 | 0.373708 | | 0.630269 | 0.996072 |
| Linear regression | 0.432181 | 0.372820 | | 0.624659 | 0.996142 |
| RNN FULL direct H64 | 0.533784 | 0.543050 | 0.011350 | 0.789258 | 0.993839 |
| LSTM FULL direct H64 | 0.724215 | 0.794960 | 0.045672 | 1.091014 | 0.988215 |
| GRU FULL direct H64 | 0.615345 | 0.636714 | 0.010377 | 0.886367 | 0.992231 |
| RNN FULL residual H64 | 0.408593 | 0.338948 | 0.001910 | 0.612095 | 0.996295 |
| LSTM FULL residual H64 | 0.415292 | 0.342427 | 0.000293 | 0.635099 | 0.996012 |
| GRU FULL residual H64 | 0.410847 | 0.340707 | 0.001877 | 0.616486 | 0.996242 |
| RNN LAPONLY H64 | 0.398214 | 0.326579 | 0.000092 | 0.595336 | 0.996496 |
| **LSTM LAPONLY H64 (primary)** | **0.393687** | **0.324648** | **0.000673** | **0.593263** | **0.996520** |
| GRU LAPONLY H64 | 0.393941 | 0.324415 | 0.001644 | 0.590677 | 0.996550 |
| GRU FULL residual H128 | 0.406833 | 0.338304 | 0.003833 | 0.605058 | 0.996380 |

The **frozen primary contrast** is LSTM LAPONLY versus persistence. It improved MAE by **5.15323%**. Model minus persistence MAE was **−0.0176388223 s**, with a pointwise 95% paired race-bootstrap interval of **[−0.0225472542, −0.0125408000] s**. The bootstrap uses 10,000 whole-race draws, with absolute errors averaged over seeds for each lap before pairing. The interval is below zero for this held-out cohort. The primary LSTM had all three seeds below persistence. [Final paired race bootstrap](../results/final_test/paired_race_bootstrap.csv)

Lap-only GRU had the lowest numerical held-out MAE, 0.000233 s lower than the LSTM. The two reported intervals compare each model with persistence, so they do not establish a head-to-head architecture ranking. The full-feature direct models were worse than persistence in both seasons. The four full-feature residual secondary test intervals against persistence included zero. The two other lap-only models' secondary intervals against persistence were below zero. Secondary contrasts are pointwise and unadjusted for multiplicity. [Per-race test results](../results/final_test/mae_by_grand_prix.csv) · [Per-driver test results](../results/final_test/mae_by_driver.csv)

## Figure guide

| Topic | Retained figures |
| --- | --- |
| Validation experiments | [Seed comparison](../figures/reproducibility/mean_mae_seed_sd.png) · [Sequence length](../figures/sequence_length/mae_vs_sequence_length.png) · [Hidden size](../figures/hidden_size/mae_vs_hidden_size.png) · [Parameter-count frontier](../figures/hidden_size/mae_vs_parameters.png) |
| Feature ablations and diagnostics | [Ablation MAE](../figures/feature_ablation/mean_mae_by_feature_set.png) · [Residual distributions](../figures/feature_ablation/predicted_and_actual_change_distributions.png) · [Correction magnitudes](../figures/feature_ablation/correction_magnitude.png) |
| Held-out comparisons | [Test MAE](../figures/final_test/test_model_comparison.png) · [Primary and secondary paired intervals](../figures/final_test/paired_race_bootstrap.png) · [Validation versus test](../figures/final_test/validation_vs_test.png) · [Direct versus residual](../figures/final_test/direct_vs_residual.png) · [Full versus lap-only](../figures/final_test/full_vs_laponly.png) |
| Held-out examples and complexity | [Accuracy versus parameter count](../figures/final_test/accuracy_vs_complexity.png) · [Example lap progression](../figures/final_test/example_lap_progression.png) |

## Limitations

- **Conditional clean-pace forecasting.** The outcome must satisfy accurate timing, clear track, and dry-tyre conditions. The scope excludes pit transitions, race starts, and interrupted windows, limiting claims about live race forecasts or pit strategy.
- **Dependence and effective sample size.** Consecutive targets share laps, and drivers share race conditions. Whole-race resampling keeps those clusters intact, but there are only 22 eligible test races and races may still be dependent.
- **Coverage and shift.** Miami 2023 and Spain 2025 are absent from the source. Season changes, circuits, and regulation shifts can change lap-time difficulty. The lower test persistence MAE illustrates that validation and test scores reflect different cohorts.
- **Validation and multiplicity.** The same 2024 season guided early stopping and exploratory comparisons. Seed SD reflects training variability at fixed laps. The bootstrap estimates race uncertainty conditional on the fitted runs. Neither establishes performance on future regulation eras.
- **Objective scale and capacity.** Standardized Huber delta 1 corresponds to about 10.996 s in the original direct target and 0.665 s in the residual target. Direct and residual runs differ in parameterization and effective loss threshold. Feature ablation also changes parameter counts and leaves possible indirect proxies. These are predictive comparisons rather than causal estimates.
- **Interpreting R².** Typical lap times vary across circuits and contribute substantially to total target variation. High pooled R² can coexist with material within-race errors. MAE in seconds and paired comparisons with persistence are the main decision measures.
