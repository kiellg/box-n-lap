# Box n' Lap: A Comparative Study of Recurrent Neural Networks for Formula 1 Race Pace Forecasting

Instructor-approved self-defined project for CMPE 401 at UBC, due December 13, 2026.

## Research question

How do vanilla RNN, LSTM, and GRU architectures compare on next-lap forecasting within the 2022-2025 Formula 1 technical regulation era? How do direct and residual targets, history length, model complexity, and tyre and race-context features affect forecast accuracy? Persistence, moving average, and linear regression are reference baselines.

## Dataset

The sole data source is the event-level Parquet release of Tanvinur Rahman Siam's *Multi-Season Formula 1 Lap Dataset with Race-Control-Based Safety Car Labels (2022-2025)*, version 1, DOI `10.17632/djr8rnjtjp.1`, licensed CC BY 4.0. This FastF1-derived release provides 98,956 Grand Prix lap records from 90 races after five pre-season events are excluded. It omits Miami 2023 and Spain 2025. [Mendeley Data release](https://data.mendeley.com/datasets/djr8rnjtjp/1)

The study covers the ground-effect aerodynamic era that began with the 2022 rules and ended before the 2026 changes to chassis, aerodynamics, and power units. Keeping all splits within one technical era limits a source of distribution shift in lap pace while retaining real year-to-year changes in cars, teams, and circuits. The held-out season measures generalization within this era. [FIA overview of the regulation changes](https://www.fia.com/news/f1s-new-era-everything-you-need-know-about-how-fia-making-formula-1-more-competitive-more)

| Split | Seasons | Purpose |
| --- | --- | --- |
| Training | 2022 and 2023 | Fit preprocessing and models |
| Validation | 2024 | Tune models, compare feature sets, and select configurations |
| Test | 2025 | Evaluate finalized configurations |

## Methodology

1. Forecast the immediate next lap's time in seconds at the end of the driver's current lap. The benchmark requires a consecutive history and target of positive, accurate, green-flag laps after lap 1, free of recorded pit entry or exit, with dry compounds and valid tyre age and stint. Evaluating only targets that meet those realized conditions gives a conditional estimate of clean-race forecasting performance. The canonical table preserves all Grand Prix records for pit-stop analysis.
2. Split by season and keep histories within one driver and race, ending at the cutoff. Candidate inputs are historical lap time, lap number, driver, team, event, compound, tyre age, stint, position, and track status. Exclude weather and rainfall because observation times are unavailable, along with published safety-car labels, risk scores, post-race progress, and all fields from the target lap. Fit any later scaling, imputation, and categorical encodings on 2022 and 2023. [Preprocessing methodology](preprocessing.md)
3. Use the existing persistence, moving average, and linear regression baselines. Train vanilla RNN, LSTM, and GRU regressors in PyTorch with the same feature inputs, eligible targets, and model-selection protocol. Report trainable parameter counts alongside hidden size and layer count to make differences in model capacity visible. [Baseline methodology](baseline_methodology.md)
4. For direct prediction, train on `LapTime[t+1]` in seconds. For residual prediction, train on `LapTime[t+1] - LapTime[t]` and add the predicted difference to `LapTime[t]` before scoring. Compare both formulations in lap-time seconds on the same targets.

## Experiments

- Compare the three recurrent architectures and three reference baselines on a shared validation cohort. Compare direct and residual training targets within each recurrent architecture.
- Use 2024 validation scores to study sequence lengths of 3, 5, and 10 laps on the same targets requiring ten eligible preceding laps. Study model complexity by varying hidden size and layer count. Record configurations, seeds, validation scores, parameter counts, and training times in the experiment log.
- Compare the full feature set with variants that omit tyre features (`Compound`, `TyreLife`, `Stint`) and race context (`LapNumber`, `Driver`, `Team`, `EventName`, `Position`). Compare with a historical lap-time-only variant. Keep target laps and model settings fixed. `TrackStatus` is constant within the benchmark.
- Select model configurations by validation MAE. Freeze preprocessing, configurations, and model selection before evaluating the 2025 season.

## Optional pit-stop simulation

Assess multi-lap rollout error on observed 2024 stints before using the forecasts to compare hypothetical stops. Proceed if the rollout errors and assumptions support interpreting differences between candidate stop laps. Start each scenario from the same observed race state. Specify the future race conditions and the post-stop tyre compound and starting age. Sum projected lap times over the same horizon and add the net race-time cost of the stop once. Vary the assumed pit loss to check whether rankings are sensitive to it. Historical data provide the outcome for the stop that occurred. Interpret comparisons with alternative stop laps as scenario projections.

## Evaluation metrics

| Metric | Interpretation |
| --- | --- |
| Mean absolute error (MAE) | Average magnitude of the lap-time error in seconds and the primary model selection metric |
| Root mean squared error (RMSE) | Lap-time error in seconds, with greater weight on large misses |
| Coefficient of determination (R²) | Fit relative to the mean of the observed lap times in the evaluated split |

Report lap-level metrics on the same held-out targets for all models and summarize variation across races. If the simulation proceeds, report projected remaining race time and differences in seconds between candidate stops.

## Limitations

- Missing or unreliable lap timing breaks some histories. Filtering reduces coverage of unusual race conditions. The training and test seasons also each lack one Grand Prix.
- The source joins weather to laps without providing the original weather timestamps, so its availability at a forecast cutoff cannot be verified from the supplied tables.
- Fuel load, traffic, and driver decisions may be incompletely observed. Changes between seasons may also affect forecast accuracy.
- Forecast errors can compound over multiple laps. Simulator rankings depend on the assumed pit loss, tire behavior, and future race conditions. The simulator omits dynamic competitor responses.
