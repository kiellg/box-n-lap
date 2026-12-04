# Frozen final evaluation protocol

## Validation audit and findings

The audit verified 90 distinct completed neural runs. These comprise 18 original architecture and seed runs, 27 common-cohort sequence-length runs, 18 additional capacity runs, and 27 additional feature ablations. It checked each run's configuration, cohort, saved history, validation prediction keys and observed values, scores, best checkpoint, and experiment-log entry. The record is consistent with training on 2022-2023 and scoring and selection on 2024. This is an audit of the repository and saved artifacts.

Earlier preprocessing prepared the original 2025 split and its sequence arrays using transformations fitted on training histories. The preprocessing metadata records the reserved shape of `(14162, 5, 67)`. Preparing those arrays is distinct from using them to fit models, select configurations, or calculate performance. Phase 8A read the metadata and the training and validation arrays. It left the 2025 arrays unopened. [Existing sequence preparation methodology](baseline_methodology.md)

| Selected configuration or reference | Mean validation MAE (s) |
| --- | ---: |
| LSTM LAPONLY H64 | 0.393687 |
| GRU LAPONLY H64 | 0.393941 |
| RNN LAPONLY H64 | 0.398214 |
| GRU FULL residual H128 | 0.406833 |
| Persistence | 0.415417 |

All three lap-only architectures beat persistence across all three seeds on 2024. For LSTM LAPONLY, the paired validation MAE difference against persistence was -0.021730 s with a 95% race bootstrap interval of [-0.030050, -0.010691] s. The LAPONLY and NOIDENTITY intervals were below zero against persistence and their corresponding full-feature configurations. All NOTYRE intervals against both references included zero. These are exploratory, pointwise validation intervals after repeated use of the same season. The 0.000254 s point-estimate gap between lap-only LSTM and GRU does not establish an architecture ordering. [Phase 7 bootstrap results](../results/feature_ablation/paired_race_bootstrap.csv)

In Phase 7, LSTM's mean absolute correction rose from 0.02765 s with full features to 0.15666 s with lap times only. Mean correlation with actual lap changes rose from 0.003 to 0.345. Its median best epoch moved from 1 to 37. These are differences in observed predictions and learning curves. Removing features also changes parameter counts. The validation observations provide no causal attribution or direct evidence about gradient magnitudes. [Phase 7 residual diagnostics](../results/feature_ablation/residual_diagnostics_summary.csv)

## Frozen selection

The manifest contains 30 existing best checkpoints across ten configurations, with seeds 42, 123, and 2026 for every configuration. Checkpoint selection within each run used its existing best validation epoch. The protocol retains all three seeds.

| Group | Configurations | Checkpoints |
| --- | --- | ---: |
| Full-feature direct, H64 | RNN, LSTM, GRU | 9 |
| Full-feature residual, H64 | RNN, LSTM, GRU | 9 |
| Lap-only residual, H64 | RNN, LSTM, GRU | 9 |
| Full-feature residual, H128 | GRU | 3 |

Persistence, moving average, and linear regression are the three reference baselines. Every neural checkpoint uses the original five-lap cohort with 22,790 training and 15,031 validation targets. The ten-lap common target cohort belongs to the sequence-length study and has different eligible targets. The primary configuration is LSTM LAPONLY H64 because it had the lowest mean MAE in the original validation cohort. Its primary contrast is against persistence. Lap-only GRU and RNN are secondary architecture comparisons. GRU FULL H128 represents the best observed full-feature capacity configuration. [Frozen manifest](../experiments/final_evaluation_manifest.json)

## Held-out evaluation

The script checks the locked design, preprocessing metadata hash, checkpoint SHA256 hashes, and checkpoint configurations before opening test arrays. It validates the training sequence fingerprint and uses the already transformed 2025 data in the original feature order. LAPONLY selects encoded `LapTime` by name. Target transforms come from the checkpoints. Residual models add their decoded corrections to raw last-completed-lap times. The baselines use the same target keys and observed lap times. The linear reference is refitted once using only the original 2022-2023 arrays, since the baseline workflow saved predictions and metrics rather than a fitted estimator.

Report MAE, RMSE, and R² per seed, configuration means and sample standard deviations for those metrics, validation versus test MAE, percentage improvement over test persistence, and the number of seeds beating test persistence. The neural summaries average individual seed metrics. Per-race and per-driver MAE average the individual seed absolute errors at each lap. Baselines have a single deterministic score. Neural inference timing measures synchronized batched forward passes on the selected device and excludes feature preparation and conversion to seconds. Baseline prediction calls are timed on CPU. Comparisons of timing reflect hardware and implementation differences.

The bootstrap uses 10,000 paired whole-race draws with seed 401. Compute each model's mean absolute error across seeds at each target, subtract persistence's error on that lap, and calculate lap-weighted differences on resampled races. Negative differences favor the model. Report a pointwise 95% interval for the primary contrast. The remaining contrasts against persistence are secondary and unadjusted for multiplicity. The small number of race clusters, possible dependence across races, and conditioning on clean-pace eligibility limit inference. The bootstrap holds the trained checkpoints fixed. Variation across seeds is reported separately.

**No hyperparameter tuning or changes to the frozen primary comparison will occur after observing 2025 results.** This evaluation assesses the fixed configurations on the reserved season.

## Reproduction

From the repository root in PowerShell, audit and verify the frozen artifacts without loading 2025 sequences.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m src.audit_validation
.\.venv\Scripts\python.exe -m src.evaluate_final --verify-manifest
```

The audit's `--freeze` option creates a manifest when absent in an independent training workspace. The supplied frozen manifest is the evaluation input. The selected checkpoints and exact preprocessing metadata are prepared for Git distribution at their frozen paths. Sequence arrays and other checkpoints remain local. [Reproduction guide](reproduction.md#c-restore-and-verify-the-exact-frozen-models)

Phase 8B completed the held-out evaluation. Use this command only in a separate reproduction workspace for a new evaluation of the same frozen artifacts. [Saved test results](../results/final_test/configuration_summary.csv)

```powershell
.\.venv\Scripts\python.exe -u -m src.evaluate_final --confirm-test-evaluation --device cuda:0
```

The command publishes six tables and provenance under `results/final_test/` and nine 300 DPI PNGs under `figures/final_test/`. Existing final output directories prevent another evaluation from starting. The example lap progression uses the driver-race with the most eligible test targets, with ties broken by event name and driver, and seed 42 provides the illustrative lap-only forecasts.
