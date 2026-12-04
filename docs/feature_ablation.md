# Feature ablation experiments

## Controlled design

Compare four encoded feature sets for vanilla RNN, LSTM, and GRU with residual prediction, hidden size 64, five input laps, and five eligible preceding laps. Use seeds 42, 123, and 2026. The 36-run design reuses nine width-64 full-feature residual runs from Phase 6A and adds 27 ablation runs. Phase 6C's GRU H128 achieved a mean validation MAE of 0.406833 s. Phase 7 holds width fixed to study changes in feature information at a common hidden size. [Phase 6C metrics](../results/hidden_size/configuration_summary.csv)

Read the original 22,790 training windows and 15,031 validation windows from the five-lap arrays. Use the ordered feature names from training-fitted metadata to select columns of the already transformed arrays. Preserve row order, target keys and values, raw historical lap times, and the residual normalizer. Training still uses a one-layer model, Adam with learning rate 0.001, batch size 128, zero dropout, Huber delta 1 in standardized units, a 100-epoch budget, and early-stopping patience of 10. [Training methodology](deep_learning_methodology.md)

| Feature set | Inputs | Selection |
| --- | ---: | --- |
| FULL | 67 | All original encoded columns |
| NOTYRE | 63 | Exclude `TyreLife` and all `Compound_` indicators |
| NOIDENTITY | 8 | Exclude all `Driver_`, `Team_`, and `EventName_` indicators |
| LAPONLY | 1 | Keep only encoded historical `LapTime` |

NOTYRE removes explicit tyre age and compound information and retains `Stint` and `LapNumber`, which can serve as indirect proxies. LAPONLY still uses the raw last completed lap time to reconstruct the forecast in seconds, as do all residual configurations. The verifier records the ordered selected and removed columns and group definitions. It checks source and selected-array fingerprints and verifies trainable parameter counts from the instantiated models.

## Comparisons and limits

Report mean, sample standard deviation, minimum, and maximum MAE across seeds, as well as mean RMSE, mean R², mean training duration, mean epoch duration, feature and parameter counts, and seeds below the original persistence MAE of 0.415417 s. Percentage improvement over persistence is positive when the model has lower MAE. A paired MAE difference is **model MAE minus reference MAE in seconds**. Negative differences favor the model.

For the bootstrap, average absolute errors over seeds at each validation target, pair errors by lap, and draw whole Grands Prix 10,000 times with replacement using seed 401. Use common draws for nine ablated versus full-feature contrasts and twelve comparisons against persistence. Compute lap-weighted differences and pointwise 95% percentile intervals. The intervals hold the fitted models fixed and summarize race uncertainty separately from variability across seeds. They are unadjusted for multiple comparisons. [Bootstrap methodology](reproducibility.md#paired-race-bootstrap)

Removing input columns also removes recurrent input weights. These experiments measure predictive changes after retraining each architecture with a smaller input layer. Correlated features, proxy variables, differences in parameter count, and model selection on 2024 limit interpretation. The comparisons are exploratory and provide no causal feature effects or definitive importance ranking.

## Residual diagnostics

Subtract the raw last completed lap time, the persistence prediction, from both the forecast and actual target. Positive corrections predict a slower lap. Report each seed's mean correction, mean absolute correction, sample standard deviation, Pearson correlation with actual changes, and fraction with absolute magnitude strictly below 0.01 s. A constant series has undefined correlation. The summary averages the per-seed statistics. The actual distribution uses the 15,031 distinct validation targets and reports its moments, range, and quantiles. The distribution figure displays the central 98% range of actual changes and reports predicted mass outside that range. The tables use all targets.

Record best and stopping epochs for every seed and their ranges and medians by architecture and feature set. Preserve per-epoch histories for inspection. Corrections, errors, and validation MAE are reported in seconds. The archived training curves retain their original standardized Huber-loss units.

### Archived full-feature findings

| Architecture | Mean absolute correction (s) | Mean correlation with actual changes | Share below 0.01 s | Best epochs | Stopping epochs |
| --- | ---: | ---: | ---: | --- | --- |
| RNN | 0.09801 | 0.234 | 7.8% | 7, 13, 9 | 17, 23, 19 |
| LSTM | 0.02765 | 0.003 | 20.9% | 1, 1, 1 | 11, 11, 11 |
| GRU | 0.09633 | 0.213 | 7.5% | 10, 11, 10 | 20, 21, 20 |

Epoch lists follow seed order 42, 123, 2026. Actual changes averaged 0.0260 s with a sample SD of 0.7917 s. LSTM corrections were smaller than RNN and GRU corrections and barely correlated with actual changes. The three LSTM histories show training loss dropping from about 0.283 to 0.269-0.271 while validation MAE was lowest at epoch 1 and higher at the end, around 0.419-0.422 s. The selected forecasts made small, nonzero corrections with little observed alignment to lap-time changes. The saved histories contain loss and error measurements, so they provide no direct evidence about gradient magnitudes.

The six archived Phase 6C LSTM runs at widths 32 and 128 show the same epoch pattern on the original cohort. Their mean absolute corrections ranged from 0.0246 to 0.0320 s, and their correlations ranged from -0.0003 to 0.0084. Width-128 training loss fell to about 0.255-0.257, and every run still selected epoch 1 by validation MAE.

## Reproduction

Run from the repository root in PowerShell with the existing virtual environment and the original five-lap arrays.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m src.compare_feature_ablation --diagnose-archives
.\.venv\Scripts\python.exe -m src.compare_feature_ablation --plan
```

Start all pending runs manually. The runner streams progress, verifies completed runs before skipping them, and resumes from the last completed epoch. It stops at the first failure.

```powershell
.\experiments\run_feature_ablation.ps1
```

For an individual run, use the archived device `cuda:0` and match the architecture, feature set, and seed encoded in the ID. Repeat an interrupted command with `--resume`.

```powershell
.\.venv\Scripts\python.exe -u -m src.train --experiment-id ABL_RNN_NOTYRE_S42 --architecture rnn --prediction-mode residual --sequence-length 5 --target-history-length 5 --hidden-size 64 --seed 42 --device cuda:0

$architecture = 'lstm'
$featureSet = 'NOIDENTITY'
$seed = 123
$experimentId = "ABL_$($architecture.ToUpperInvariant())_${featureSet}_S${seed}"
.\.venv\Scripts\python.exe -u -m src.train --experiment-id $experimentId --architecture $architecture --prediction-mode residual --sequence-length 5 --target-history-length 5 --hidden-size 64 --seed $seed --device cuda:0
```

After all 27 new runs finish, generate the results.

```powershell
.\.venv\Scripts\python.exe -m src.compare_feature_ablation
```

The analysis writes feature selections, seed metrics, configuration summaries, paired bootstrap intervals, residual diagnostics, actual-change statistics, and epoch histories to `results/feature_ablation/`. New run files use its `runs/` directory. The seven 300 DPI figures under `figures/feature_ablation/` show MAE, individual seeds, changes from full features, paired intervals, input and parameter counts, residual distributions, and correction magnitude.
