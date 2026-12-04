# Box n' Lap sequence dataset and baselines

## Sequence construction

`src/dataset.py` reads the chronological Parquets produced by [Phase 3 preprocessing](preprocessing.md). It sorts by `Year`, `EventName`, `Driver`, and `LapNumber`. For each target, it uses Phase 3's `CleanHistoryLaps` to locate the history and checks the underlying rows for a single driver-race, consecutive lap numbers, and clean-pace eligibility. The last input is completed lap `t`. The target is `LapTime` on lap `t+1`, in seconds.

The default uses five historical laps. Supported lengths are 3, 5, and 10. The target key is `(Year, EventName, Driver, LapNumber)`. Run different input lengths with the same `--target-history-length` to preserve identical target keys. For example, setting it to 10 keeps the ten-lap cohort while a three-lap model sees only the last three completed laps.

| Split | Seasons | Default `X` shape | Default `y` shape |
| --- | --- | --- | --- |
| Training | 2022 and 2023 | `(22790, 5, 67)` | `(22790,)` |
| Validation | 2024 | `(15031, 5, 67)` | `(15031,)` |
| Reserved test | 2025 | `(14162, 5, 67)` | `(14162,)` |

The three sample counts match Phase 3. Each local `.npz` file stores `X`, `y`, the four target identifier arrays, and `lap_time_history` in seconds. `load_sequence_split()` returns a `SequenceSplit` with those values, including an ordered target-identifier DataFrame. `preprocessing.json` records the ordered feature names, fitted values, category levels, and array dimensions. The default artifacts are under `data/processed/sequences_5/`.

## Features and train-only fitting

The pipeline fits on unique historical rows used by the 2022 and 2023 training windows. The same fitted transformation is applied to train, validation, and reserved test histories. Target values and target identifiers are outside the transform. A lap can be a target for one forecast and a completed history lap for a later forecast.

| Inputs | Encoding and default feature count |
| --- | --- |
| `LapTime`, `LapNumber`, `TyreLife`, `Stint`, `Position` | Five numerical inputs. Impute missing values with the training median, then center and scale with training means and standard deviations. |
| `Driver`, `Team`, `EventName`, `Compound` | One-hot encode 25 drivers, 10 teams, 24 events, and 3 compounds. Missing categorical values map to `__missing__`. A category absent at fit time maps to zeros in that feature block. |
| `TrackStatus` | Removed because all eligible completed laps have track status `1`. Training-only constant detection also applies to other feature choices. |

The 67 default columns appear in output order in `preprocessing.json`. Historical `LapTime` is scaled in `X` and is also saved separately in seconds for the two rule-based models. The target remains in seconds. The allowlist excludes weather, published race progress, safety-car labels and risk scores, and all fields from the target lap as inputs. [Scikit-learn OneHotEncoder](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OneHotEncoder.html)

## Model definitions

- **Persistence** predicts the last completed lap time.
- **Moving average** predicts the arithmetic mean of the completed lap times in the selected input history.
- **Linear regression** fits scikit-learn's ordinary least squares model with an intercept to flattened encoded histories from 2022 and 2023. Flattening preserves chronological order, giving 335 inputs per default five-lap window. [Scikit-learn LinearRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html)

## Validation and outputs

`src/baseline.py` loads only the train and validation artifacts and checks their seasons. Every model is evaluated on the same 15,031 targets across 23 Grands Prix for the default configuration. The São Paulo Grand Prix contributes zero targets because it has no consecutive five-lap clean history followed by an eligible lap. MAE and RMSE use seconds. R² compares squared error with the variation around the validation target mean. Residuals are predicted minus actual lap time. Race-level MAE gives each eligible lap in that race equal weight.

| Model | 2024 MAE (s) | 2024 RMSE (s) | 2024 R² |
| --- | ---: | ---: | ---: |
| Persistence | 0.415417 | 0.792118 | 0.993899 |
| Moving average | 0.449215 | 0.818668 | 0.993484 |
| Linear regression | 0.432181 | 0.779974 | 0.994085 |

Fit timing covers the linear estimator's `fit` call. Inference timing covers a single prediction call on the validation batch for each model, excluding loading, encoding, and plotting. Times are wall-clock measurements and vary across runs. Rule-based models have blank training times.

- `results/baseline_metrics.csv` contains aggregate metrics, sample counts, configuration, and times.
- `results/baseline_predictions_validation.csv` contains target keys, actual times, predictions, residuals, and absolute errors.
- `results/baseline_metrics_by_race.csv` contains per-race MAE and sample counts for each model.
- `experiments/experiment_log.csv` stores validation results by deterministic configuration ID. A rerun replaces the matching entries.
- `figures/baseline/` contains five 300 DPI PNGs. The lap progression example is `VER` at the 2024 Bahrain Grand Prix, with 30 default targets. Gaps indicate laps outside the common cohort. The actual-versus-predicted and residual plots report observations outside their displayed ranges. The CSVs retain those observations.

## Limitations

The clean-pace evaluation conditions on the target's realized status, timing accuracy, pit activity, and tyre information. It describes one-step forecasts within eligible runs. Overlapping windows and targets in the same race are correlated. Aggregate R² includes differences in typical lap times across circuits, so interpret it alongside MAE, RMSE, and per-race errors. One-hot encoding supplies limited context for unseen categories, and ordinary least squares can have correlated lagged predictors. These validation comparisons do not establish multi-lap rollout or pit-stop simulation accuracy. The 2025 split remains reserved for final evaluation.
