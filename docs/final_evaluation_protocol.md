# Methods and frozen evaluation

## Models and training

The vanilla RNN uses a tanh state update, the LSTM uses gated cell memory, and the GRU uses reset and update gates. Each model reads a batch-first sequence and predicts from its last recurrent output through a scalar linear head. Full-feature input uses 67 columns after fitting the feature transform on training histories and dropping constants. Persistence uses the last completed lap, moving average uses the mean of the history, and linear regression uses the flattened encoded history. [Dataset and cutoff rules](preprocessing.md)

Direct prediction targets lap time. Residual prediction targets the difference from the last completed lap. Each target is standardized with its training mean and population standard deviation. Decoding reverses that transform, and residual decoding adds back the raw last-lap time. The standardized Huber delta of 1 corresponds to about 10.996 s for the original direct target and 0.665 s for the original residual target.

The controlled runs used one recurrent layer, width 64 unless varied, no dropout, batch size 128, Adam with learning rate 0.001, a 100-epoch budget, and patience of 10 on validation MAE. Tied best scores keep the earlier epoch. Input windows are shuffled during training. The seeds are 42, 123, and 2026. The validation run ledger ties predictions, histories, and metrics to their experiment IDs. [Ledger](../experiments/experiment_log.csv)

| Study | Controlled change | New runs |
| --- | --- | ---: |
| Architecture and seeds | Three architectures × direct/residual × three seeds on the original five-lap cohort | 18 |
| Sequence length | Three architectures × 3, 5, or 10 inputs × three seeds, with ten eligible prior laps for all targets | 27 |
| Capacity | Three architectures × widths 32 or 128 × three seeds, compared with the existing width-64 runs | 18 |
| Features | Three architectures × NOTYRE, NOIDENTITY, or LAPONLY × three seeds, compared with the existing FULL runs | 27 |

The length study fits a common transform on eligible ten-lap training histories, then slices the last 3 or 5 encoded laps for the shorter inputs. The feature study slices the original encoded arrays without refitting. NOTYRE drops `TyreLife` and compound indicators, NOIDENTITY drops driver, team, and event indicators, and LAPONLY keeps the encoded lap time. Those sets have 63, 8, and 1 inputs, respectively. Stint and lap number remain possible tyre proxies in NOTYRE. [Validation results and limitations](research_summary.md)

## Frozen selection

The 2025 comparison uses the original five-lap cohort. LSTM LAPONLY H64 was selected on 2024 and is the primary contrast against persistence. The 30 model files preserve each configuration's three seeds and each seed's best validation epoch. [Frozen manifest](../experiments/final_evaluation_manifest.json)

| Group | Configurations | Checkpoints |
| --- | --- | ---: |
| Full-feature direct H64 | RNN, LSTM, GRU | 9 |
| Full-feature residual H64 | RNN, LSTM, GRU | 9 |
| Lap-only residual H64 | RNN, LSTM, GRU | 9 |
| Full-feature residual H128 | GRU | 3 |

## Held-out evaluation and uncertainty

The evaluator checks checkpoint and preprocessing hashes and training fingerprints. It opens 2025 data only with explicit authorization. All models score the same target keys and observed times. The evaluator fits the linear reference once using only the original 2022–2023 arrays. The finished evaluation records the manifest hash, test sequence fingerprint, inference environment, and primary comparison. [Evaluation provenance](../results/final_test/evaluation.json)

MAE, RMSE, and R² are computed per seed, and neural summaries average the seed metrics. Per-race and per-driver MAE average absolute errors over seeds at each target. Inference timing excludes feature preparation and target decoding. Neural batches are synchronized around the timed work, and baselines run on CPU.

The paired bootstrap draws whole Grands Prix with replacement, using 10,000 replicates and seed 401. At each lap, the comparison subtracts the reference absolute error from the model's mean absolute error over seeds. Replicates pool laps in the sampled races, including repeated races. Negative differences favor the model. The 95% percentile intervals hold the fitted models fixed. Seed SD instead measures variability across training runs on the same laps. The validation analyses and secondary held-out contrasts are exploratory and unadjusted for multiple comparisons.

The selected configurations and hyperparameters stay frozen after observing 2025. [Reproduction and verification](reproduction.md) · [Held-out results](../results/final_test/configuration_summary.csv)
