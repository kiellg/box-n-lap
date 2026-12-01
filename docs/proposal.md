# Box N' Lap research proposal

Proposed self-defined project for CMPE 401 at UBC, due December 13, 2026.

## Research question

How accurately can LSTM and GRU models forecast a Formula 1 driver's next race lap time from recent laps and race context, and how do they compare with persistence and linear regression on a held-out season? How can the best-performing model help compare the projected race time of different pit stop laps under simplified assumptions?

## Dataset

The primary source is the event-level Parquet release of Tanvinur Rahman Siam's *Multi-Season Formula 1 Lap Dataset with Race-Control-Based Safety Car Labels (2022-2025)*, version 1, DOI `10.17632/djr8rnjtjp.1`, licensed CC BY 4.0. This FastF1-derived release provides 98,956 Grand Prix lap records from 90 races after five pre-season events are excluded. It omits Miami 2023 and Spain 2025. [Mendeley Data release](https://data.mendeley.com/datasets/djr8rnjtjp/1)

| Split | Seasons | Purpose |
| --- | --- | --- |
| Training | 2022 and 2023 | Fit preprocessing and models |
| Validation | 2024 | Tune models, compare feature sets, and select configurations |
| Test | 2025 | Evaluate finalized configurations |

## Methodology

1. Forecast the immediate next lap's time in seconds at the end of the driver's current lap. The benchmark requires a consecutive history and target of positive, accurate, green-flag laps after lap 1, free of recorded pit entry or exit, with dry compounds and valid tyre age and stint. Evaluating only targets that meet those realized conditions gives a conditional estimate of clean-race forecasting performance. The canonical table preserves all Grand Prix records for pit-stop analysis.
2. Split by season and keep histories within one driver and race, ending at the cutoff. Candidate inputs are historical lap time, lap number, driver, team, event, compound, tyre age, stint, position, and track status. Exclude weather and rainfall because observation times are unavailable, along with published safety-car labels, risk scores, post-race progress, and all fields from the target lap. Fit any later scaling, imputation, and categorical encodings on 2022 and 2023. [Preprocessing methodology](preprocessing.md)
3. Implement persistence, which predicts the most recent lap time, and linear regression on lagged lap times and available race context. Train LSTM and GRU regressors in PyTorch. Compare each model on the same eligible target laps, including when sequence lengths differ.
4. Starting from the same observed race state, roll forecasts forward for candidate pit stop laps and sum the projected remaining lap times. Use the assumed post-stop tire compound and age, apply an explicit pit lane time loss once per stop, and state how future race conditions are held fixed or estimated. Compare earlier and later stops by projected total time.

## Experiments

- Compare persistence, linear regression, LSTM, and GRU using the chronological split.
- Vary sequence length, hidden size, learning rate, batch size, and training epochs using 2024 validation scores. Record the configuration, random seed, validation scores, and training time in seconds in the experiment log.
- Compare the full candidate feature set with a variant that removes tyre features and a variant that uses only lap history. Keep evaluation laps and model settings fixed. `TrackStatus` is constant within the clean-pace benchmark, so its effect would require an evaluation cohort with varying track states.
- Select model configurations by validation MAE. Freeze preprocessing, configurations, and model selection before evaluating the 2025 season.
- Compare a small set of pit stop scenarios and check how the rankings change under different pit lane time-loss assumptions.

## Evaluation metrics

| Metric | Interpretation |
| --- | --- |
| Mean absolute error (MAE) | Average magnitude of the lap-time error in seconds and the primary model selection metric |
| Root mean squared error (RMSE) | Lap-time error in seconds, with greater weight on large misses |
| Coefficient of determination (R²) | Fit relative to the mean of the observed lap times in the evaluated split |

Report lap-level metrics on the same held-out targets for all models and summarize variation across races. For simulator scenarios, report projected remaining race time and differences in seconds between candidate stops.

## Limitations

- Missing or unreliable lap timing breaks some histories. Filtering reduces coverage of unusual race conditions. The training and test seasons also each lack one Grand Prix.
- The source joins weather to laps without providing the original weather timestamps, so its availability at a forecast cutoff cannot be verified from the supplied tables.
- Fuel load, traffic, and driver decisions may be incompletely observed. Changes between seasons may also affect forecast accuracy.
- Forecast errors can compound over multiple laps. Simulator rankings depend on the assumed pit loss, tire behavior, and future race conditions. The simulator omits dynamic competitor responses.
