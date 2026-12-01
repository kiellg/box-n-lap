# Box N' Lap data dictionary

## Primary Mendeley source

The pipeline uses event-level Parquets from Tanvinur Rahman Siam's *Multi-Season Formula 1 Lap Dataset with Race-Control-Based Safety Car Labels (2022-2025)*, version 1, DOI `10.17632/djr8rnjtjp.1`, licensed CC BY 4.0. The file pattern is `datasets/year=*/event=*_session=R.parquet` within the release. Five pre-season events carry session value `R` and are excluded by name. Miami 2023 and Spain 2025 are absent. [Mendeley release](https://data.mendeley.com/datasets/djr8rnjtjp/1)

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

Weather is supplied at lap level without the original observation timestamps or a documented join rule. Weather and the publisher's safety-car labels are retained for provenance and excluded from the initial model input list. See the [dataset audit](dataset_audit.md) for source types and missingness and the [preprocessing guide](preprocessing.md) for exact eligibility rules.

| Derived field | Meaning |
| --- | --- |
| `ValidLapTime`, `AccurateLap`, `GreenFlagLap` | Finite positive lap duration, true source accuracy flag, and exact clear-track code `1` |
| `PitInLap`, `PitOutLap`, `OpeningLap` | Recorded pit entry, recorded pit exit, and lap number 1 |
| `DryTyre`, `HasTyreInfo` | Known dry compound, and available compound with positive whole-number age and stint |
| `CleanPaceEligible` | Valid, accurate, green lap after lap 1, with no recorded pit entry or exit and valid dry tyre information |
| `CleanHistoryLaps` | Consecutive eligible laps immediately preceding this eligible lap in its driver-race. Zero at a run start or an ineligible lap. |

## Optional FastF1 exports

The collector uses FastF1 3.10.0 event metadata and the full Grand Prix `Race` session for each selected round from 2022 through 2025. It requests lap timing, track and session status, weather, and race-control messages. Race-control messages provide lap deletion flags. The collector disables high-frequency car and position telemetry. [FastF1 session loading](https://github.com/theOehrly/Fast-F1/blob/main/docs/getting_started/basics.rst)

| File | Contents |
| --- | --- |
| `data/raw/<year>/<round>_laps.csv` | One row per FastF1 lap record, including pit, inaccurate, deleted, and generated laps |
| `data/raw/<year>/<round>_weather.csv` | One row per weather observation, in FastF1's original order with its session timestamp |
| `data/raw/collection_summary.csv` | One row per attempted year and round, with the current export status and any issue |

The collector writes UTF-8 CSVs. Local exports and the persistent `.fastf1_cache/` directory are ignored by Git.

### Lap CSV columns

All duration and timestamp columns are decimal seconds. Session timestamps are offsets on FastF1's session clock. [FastF1 lap data reference](https://github.com/theOehrly/Fast-F1/blob/main/docs/api_reference/timing_data.rst)

| Column | Definition | Unit or type |
| --- | --- | --- |
| `Year` | Championship season | Year |
| `RoundNumber` | Grand Prix round within the season | Integer |
| `EventName` | Name from the FastF1 event schedule | Text |
| `Location` | Event location from the schedule | Text |
| `Driver` | Driver abbreviation | Text |
| `DriverNumber` | Driver's racing number | Text identifier |
| `Team` | Driver's team for the event | Text |
| `LapNumber` | Driver's lap number | Lap count |
| `LapTime` | Elapsed time to complete the lap | Seconds |
| `Time` | Session time when the lap ended | Seconds |
| `LapStartTime` | Session time when the lap began | Seconds |
| `Compound` | Tire compound reported by FastF1 | Text |
| `TyreLife` | Laps run on the tire set, including prior use recorded by FastF1 | Lap count |
| `FreshTyre` | Whether the tire set was new at the start of the stint | Boolean |
| `Stint` | Driver's stint number | Count |
| `Position` | Driver's race position at the end of the lap | Rank |
| `TrackStatus` | Concatenated FastF1 codes for track states observed during the lap | Text identifier |
| `PitInTime` | Session timestamp of pit entry when recorded | Seconds |
| `PitOutTime` | Session timestamp of pit exit when recorded | Seconds |
| `IsAccurate` | FastF1 lap timing integrity flag | Boolean |
| `Deleted` | Lap deletion flag derived from race-control messages | Boolean |
| `FastF1Generated` | Whether FastF1 added the lap record itself | Boolean |

### Weather CSV columns

Weather observations retain their original session offsets converted to seconds. FastF1 generally reports weather once per minute. Weather remains in its own CSV. [FastF1 weather field definitions](https://github.com/theOehrly/Fast-F1/blob/main/fastf1/_api.py)

| Column | Definition | Unit or type |
| --- | --- | --- |
| `Time` | Session timestamp of the weather sample | Seconds |
| `AirTemp` | Air temperature | Degrees Celsius |
| `TrackTemp` | Track surface temperature | Degrees Celsius |
| `Humidity` | Relative humidity | Percent |
| `Rainfall` | Whether rainfall was reported | Boolean |
| `WindSpeed` | Wind speed | Metres per second |
| `WindDirection` | Wind direction from 0 through 359 | Degrees |
| `Pressure` | Air pressure | Millibars |

### Collection summary columns

| Column | Definition |
| --- | --- |
| `Year` | Championship season |
| `RoundNumber` | Grand Prix round within the season |
| `EventName` | Event name when available |
| `LapCount` | Number of exported lap records, including records with missing lap times |
| `DriverCount` | Count of distinct available driver numbers, using driver abbreviations if all driver numbers are missing |
| `Status` | `success` for a completed export pair, `failed` for a failed collection, or `in_progress` during replacement of a previous export |
| `ErrorMessage` | Error or warning from the latest attempt, blank on an unqualified success |

A refresh that fails during download or staging retains the previous successful export and records the refresh error. If an interruption leaves a round `in_progress`, the next run retries it. A failed season schedule lookup appears in the console because the schedule may be needed to identify the affected races.

### Missing values and limitations

- Missing source values and unavailable columns export as empty cells. An empty cell in `PitInTime` or `PitOutTime` is normal on laps with no corresponding recorded pit activity. The collector preserves supplied zero and `False` values.
- A race with lap records but unavailable weather has a header-only weather file and a warning in the summary. Use `--force` to try fetching the weather again. Unavailable or empty lap timing is a race failure.
- FastF1 may encode missing or unparseable weather fields as `0` or `False` before the collector sees them. The CSV preserves those upstream values because the parsed data cannot distinguish them from reported observations. [FastF1 weather parsing implementation](https://github.com/theOehrly/Fast-F1/blob/main/fastf1/_api.py)
- Timing quality and source availability vary by race. FastF1 can synthesize records for some retirements, and disabling telemetry can limit its ability to refine timing for those records. [FastF1 lap timing implementation](https://github.com/theOehrly/Fast-F1/blob/main/fastf1/core.py)
- Several fields summarize events through a lap's completion. For next-lap forecasting, use only records and weather observations available by the forecast cutoff. During later preparation, any weather match should use an observation timestamp at or before that cutoff.

## Dataset split

| Purpose | Seasons |
| --- | --- |
| Training | 2022 and 2023 |
| Validation | 2024 |
| Test | 2025 |

The processed Mendeley files use the `Year` and `EventName` identifiers to group races. Fit any learned preprocessing on the training seasons and reserve 2025 for final evaluation.
