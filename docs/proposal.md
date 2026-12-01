# Box N' Lap research proposal

Proposed self-defined project for CMPE 401 at UBC, due December 13, 2026.

## Research question

How accurately can LSTM and GRU models forecast a Formula 1 driver's next race lap time from recent laps and race context, and how do they compare with persistence and linear regression on a held-out season? How can the best-performing model help compare the projected race time of different pit stop laps under simplified assumptions?

## Dataset

The project will use FastF1 lap timing and race-session data for the 2022 through 2025 seasons. The unit of analysis is one timed lap per driver per race. Candidate inputs include previous lap times, lap number, tire compound, tire age, and track status observed through the most recent completed lap. [FastF1 timing data and lap fields](https://github.com/theOehrly/Fast-F1/blob/main/fastf1/core.py)

| Split | Seasons | Purpose |
| --- | --- | --- |
| Training | 2022 and 2023 | Fit preprocessing and models |
| Validation | 2024 | Tune models, compare feature sets, and select configurations |
| Test | 2025 | Evaluate finalized configurations |

## Methodology

1. Define the forecast cutoff as the end of the driver's current lap and the target as the immediately following lap time in seconds. Define rules for missing or unreliable timing and for pit laps, opening laps, and safety car or virtual safety car laps before training. Report the filtering criteria and the resulting coverage by split.
2. Assign each race to its season split before preprocessing. Sort laps within each driver and race, build windows from consecutive completed laps, and keep each window and its target within that driver's race and split. Use point-in-time features and joins. Fit scaling, imputation, and categorical encodings on 2022 and 2023 only.
3. Implement persistence, which predicts the most recent lap time, and linear regression on lagged lap times and available race context. Train LSTM and GRU regressors in PyTorch. Compare each model on the same eligible target laps, including when sequence lengths differ.
4. Starting from the same observed race state, roll forecasts forward for candidate pit stop laps and sum the projected remaining lap times. Use the assumed post-stop tire compound and age, apply an explicit pit lane time loss once per stop, and state how future race conditions are held fixed or estimated. Compare earlier and later stops by projected total time.

## Experiments

- Compare persistence, linear regression, LSTM, and GRU using the chronological split.
- Vary sequence length, hidden size, learning rate, batch size, and training epochs using 2024 validation scores. Record the configuration, random seed, validation scores, and training time in seconds in the experiment log.
- Use the full feature set as the reference for ablations. Remove tire features and track-status features one group at a time, and run a variant with only lap history. Keep the evaluation laps and model configuration fixed across ablations.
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

- Missing or unreliable lap timing and filtering can reduce coverage of unusual race conditions.
- Fuel load, traffic, and driver decisions may be incompletely observed. Changes between seasons may also affect forecast accuracy.
- Forecast errors can compound over multiple laps. Simulator rankings depend on the assumed pit loss, tire behavior, and future race conditions. The simulator omits dynamic competitor responses.
