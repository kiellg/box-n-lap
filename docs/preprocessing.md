# Box N' Lap preprocessing and EDA

## Inputs and validation

The sole input is the FastF1-derived event-level Parquet dataset by Tanvinur Rahman Siam, DOI `10.17632/djr8rnjtjp.1`, licensed CC BY 4.0. The reproduction guide has download and extraction commands. The dataset audit records release coverage and provenance. [Reproduction guide](reproduction.md#b-download-the-dataset-and-reproduce-preprocessing) · [Dataset audit](dataset_audit.md) · [Mendeley version 1](https://data.mendeley.com/datasets/djr8rnjtjp/1)

`src/preprocess.py` searches the configured root recursively for `datasets/year=*/event=*_session=R.parquet`. It checks required column types, filename and row event identity, the season folder and session, and one event file per season and event. It excludes the known pre-season labels and checks the remaining Grand Prix counts by season against the audited release. That snapshot omits Miami 2023 and Spain 2025. The loader only opens matching event Parquets.

The pipeline rejects missing or duplicate lap keys, nonpositive or fractional lap numbers, and non-increasing driver session clocks. Timing is in decimal seconds. Per event, it checks that the median accurate lap lies between 30 and 300 seconds, available sectors sum to the accurate lap duration within 0.05 seconds, typical adjacent session-clock offsets are consistent with lap durations, and pit timestamps are within the event clock range. These are scale and integrity checks. Long individual laps and missing or nonpositive durations remain in the canonical table, with eligibility recorded separately.

## Canonical table and eligibility

The pipeline sorts by `(Year, EventName, Driver, LapNumber)`. It maps empty strings and the case-insensitive placeholders `nan`, `none`, `null`, and `<na>` in `Compound` to missing values. Other source values are retained. Available tyre information requires a compound and finite, positive whole numbers for `TyreLife` and `Stint`. The [data dictionary](data_dictionary.md) defines the per-lap flags.

The clean-pace benchmark requires every lap in a history and its target to meet these conditions.

- `LapTime` is finite and strictly positive and `IsAccurate` is true.
- `TrackStatus` is exactly `1`, the clear-track code.
- Both pit timestamps are absent and the lap number is greater than 1. Opening laps reflect the standing start and race launch.
- `Compound` is `SOFT`, `MEDIUM`, or `HARD`, with valid tyre age and stint. Weather and `Rainfall` play no role in eligibility. A dry compound describes the tyre choice.

The realized target-lap conditions define the evaluation cohort. This is a conditional clean-race-pace benchmark. An unrestricted live forecast would also encounter laps whose pit or track status is still unknown at the cutoff. The canonical table and splits retain those laps for possible pit-stop analysis.

## Forecast cutoff and consecutive windows

Predict `LapTime` on lap `t+1` at the end of lap `t`. Use only these fields from the completed history ending at `t`.

`LapTime`, `LapNumber`, `Driver`, `Team`, `EventName`, `Compound`, `TyreLife`, `Stint`, `Position`, `TrackStatus`.

Weather fields including `Rainfall` are omitted because the weather observation timestamps are unavailable. Omit the published safety-car labels, risk scores, race progress, and data from the target lap, including sectors, final position, actual pit activity, and tyre state. Retained source columns and derived eligibility fields serve auditing and sampling. No model matrices, race-distance estimates, scalers, or encoders are generated in this phase.

`TrackStatus` is constant in this benchmark because all completed histories consist of clear-track laps. An ablation of track-state information would require a cohort that includes variation in the historical track states.

`CleanHistoryLaps` counts eligible laps immediately preceding an eligible target within the same season, event, and driver. A new group, an ineligible lap, or an increase in lap number other than one resets the history. For history length `L`, `target_index()` returns the target key, its cutoff at `target lap - 1`, and the first history lap at `target lap - L`. Retain those keys for common-target comparisons across models and history lengths.

## Outputs and verified coverage

`data/processed/` contains `canonical_laps.parquet`, `train.parquet`, `validation.parquet`, and `test.parquet`. Split files preserve all canonical rows for their seasons. The pipeline found 95 event files with 104,140 source records and excluded five pre-season files with 5,184 records.

| Split | Seasons | Grands Prix | Canonical rows | Clean-pace laps | 3-lap history | 5-lap history | 10-lap history |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Training | 2022 and 2023 | 43 | 46,861 | 36,089 | 27,602 | 22,790 | 13,399 |
| Validation | 2024 | 24 | 26,606 | 21,354 | 17,390 | 15,031 | 10,127 |
| Testing | 2025 | 23 | 25,489 | 20,111 | 16,308 | 14,162 | 9,596 |
| Total | 2022 through 2025 | 90 | 98,956 | 77,554 | 61,300 | 51,983 | 33,122 |

Window counts include one next-lap target after the indicated history. `results/preprocessing_summary.json` records the source inventory, counts, and feature list. Filter-reason counts overlap because one lap can fail several rules. Use 2024 for tuning and keep 2025 for final evaluation.

`src/eda.py` reads only `train.parquet` and checks that it contains the two training seasons. It writes `results/eda_summary.json` and six 300 DPI PNG files under `figures/eda/`.

| Figure | Content |
| --- | --- |
| `lap_records_by_season_event.png` | Record counts by season and event |
| `lap_time_distributions.png` | Positive timed laps and clean-pace laps on the same axes. The figure reports counts outside the displayed central 99% of the unfiltered timing distribution. |
| `tyre_compounds.png` | Compound frequencies, including unknown labels |
| `tyre_age_vs_lap_pace.png` | Median clean lap time by compound and age, separately for Bahrain, the British Grand Prix, and Hungary. Each point uses at least 10 laps. |
| `driver_lap_progression.png` | Max Verstappen's 2023 Bahrain laps with compounds and recorded pit entry and exit laps |
| `missingness_and_filtering.png` | Missing pace fields and overlapping clean-pace exclusions |

The tyre-age plots describe associations within circuits. Fuel load, traffic, strategy, and changing conditions can affect both lap time and observed tyre age. Use the plots for exploration and avoid causal claims about degradation.
