# Box N' Lap data dictionary

## Mendeley source

The pipeline uses only the FastF1-derived event-level Parquets from Tanvinur Rahman Siam's *Multi-Season Formula 1 Lap Dataset with Race-Control-Based Safety Car Labels (2022-2025)*, version 1, DOI `10.17632/djr8rnjtjp.1`, licensed CC BY 4.0. The file pattern is `datasets/year=*/event=*_session=R.parquet` within the release. Five pre-season events carry session value `R` and are excluded by name. Miami 2023 and Spain 2025 are absent. [Mendeley release](https://data.mendeley.com/datasets/djr8rnjtjp/1)

The canonical table `data/processed/canonical_laps.parquet` and the three split Parquets have one row per Grand Prix driver-lap. The unique key is `(Year, EventName, Driver, LapNumber)`. The table retains the 29 source columns plus the 10 flags and history fields below. The pipeline maps literal missing compound strings to nulls. It retains all Grand Prix rows, including missing lap times and pit laps.

| Field | Unit or meaning |
| --- | --- |
| `Year`, `EventName`, `Session`, `Driver`, `Team` | Season, event label, source session label, driver abbreviation, and team |
| `LapNumber` | Positive whole-number lap index within a driver-race |
| `LapTime`, `Sector1Time`, `Sector2Time`, `Sector3Time` | Durations in decimal seconds |
| `Time`, `PitInTime`, `PitOutTime` | Lap-end, pit-entry, and pit-exit offsets in decimal seconds on the session clock. Pit offsets are usually null on ordinary laps. |
| `Compound`, `TyreLife`, `Stint`, `FreshTyre` | Compound name, accumulated tyre age in laps, stint number, and new-set flag |
| `Position`, `TrackStatus`, `IsAccurate` | Lap-end position, track codes observed over the lap, and source timing accuracy flag. `TrackStatus = '1'` indicates clear track throughout the recorded lap. |
| `AirTemp`, `TrackTemp`, `Humidity`, `Pressure` | Celsius, Celsius, percent, and millibars |
| `WindSpeed`, `WindDirection`, `Rainfall` | Metres per second, degrees, and boolean rain flag |
| `IsSafetyCar`, `IsVSC` | Publisher's binary lap labels |

FastF1 documents the timing, tyre, track status, and weather fields inherited by the release. [Timing reference](https://github.com/theOehrly/Fast-F1/blob/main/docs/api_reference/timing_data.rst) · [Lap fields](https://github.com/theOehrly/Fast-F1/blob/main/fastf1/core.py) · [Weather fields](https://github.com/theOehrly/Fast-F1/blob/main/fastf1/_api.py)

Weather is supplied at lap level without the original observation timestamps or a documented join rule. Weather and the publisher's safety-car labels are retained for provenance and excluded from the initial model input list. See the [dataset audit](dataset_audit.md) for source types and missingness and the [preprocessing guide](preprocessing.md) for exact eligibility rules.

| Derived field | Meaning |
| --- | --- |
| `ValidLapTime`, `AccurateLap`, `GreenFlagLap` | Finite positive lap duration, true source accuracy flag, and exact clear-track code `1` |
| `PitInLap`, `PitOutLap`, `OpeningLap` | Recorded pit entry, recorded pit exit, and lap number 1 |
| `DryTyre`, `HasTyreInfo` | Known dry compound, and available compound with positive whole-number age and stint |
| `CleanPaceEligible` | Valid, accurate, green lap after lap 1, with no recorded pit entry or exit and valid dry tyre information |
| `CleanHistoryLaps` | Consecutive eligible laps immediately preceding this eligible lap in its driver-race. Zero at a run start or an ineligible lap. |

## Dataset split

| Purpose | Seasons |
| --- | --- |
| Training | 2022 and 2023 |
| Validation | 2024 |
| Test | 2025 |

The processed Mendeley files use the `Year` and `EventName` identifiers to group races. Fit any learned preprocessing on the training seasons and reserve 2025 for final evaluation.
