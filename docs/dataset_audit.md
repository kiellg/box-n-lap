# Box N' Lap dataset feasibility audit

Use the event-level Parquets as the sole data source for next-lap forecasting. They contain 98,956 lap records from 90 Grands Prix, with usable consecutive sequences in all three planned splits. The pit records support investigating a simplified simulation if multi-lap validation supports the rollout. Outcomes for alternative stop laps are unobserved.

## Source and inventory

Tanvinur Rahman Siam, *Multi-Season Formula 1 Lap Dataset with Race-Control-Based Safety Car Labels (2022-2025)*, version 1, DOI `10.17632/djr8rnjtjp.1`. The release is a FastF1-derived academic dataset licensed under CC BY 4.0. The audit used the extraction under `data/raw/mendeley/F1/` and read Parquet with PyArrow 26.0.1 and CSV with pandas 3.1.2 in the project environment. [Mendeley Data release](https://data.mendeley.com/datasets/djr8rnjtjp/1)

The recursive inventory found 922 files. Paths below are relative to the nested release folder containing `datasets/` and `paper_outputs/`.

| Files | Dimensions and role |
| --- | --- |
| `datasets/year=*/event=*_session=R.parquet` | 95 event files with a common 29-column schema and 104,140 rows in total |
| `datasets/f1_research_dataset_with_risk_safetycar.parquet` | 89,980 rows × 35 columns, filtered lap data with engineered fields and a risk score |
| `paper_outputs/paper_release_risk_safetycar.parquet` | 89,980 rows × 18 columns, same lap keys as the 35-column export, with a calibrated risk score |
| `paper_outputs/event_level_evaluation.csv` and `paper_outputs/repro_pack/event_level_evaluation.csv` | Identical files of 95 rows × 10 columns containing event-level classification metrics |
| `paper_outputs/top_risk_windows_by_event.csv` | 95 rows × 7 columns of per-event peak risk and related summaries |
| `paper_outputs/dataset_card.json` and `paper_outputs/repro_pack/meta.json` | Release documentation with sample counts, classification targets, model features, and split notes |
| Other files | 814 FastF1 `.ff1pkl` cache entries, one SQLite HTTP cache, four PNG figures, and one `.joblib` model artifact |

The audit used the Parquet and CSV data and the JSON documentation. The cache files and serialized model were inventoried by filename and file type.

## Grand Prix coverage and chronological split

All 95 event files carry `Session = R`, including five pre-season events. The local event names identify two pre-season events in 2022 (`Pre-Season Test` and `Pre-Season Track Session`) and one `Pre-Season Testing` event each in 2023, 2024, and 2025. These account for 5,184 event-level rows and 4,526 consolidated rows. Match by season and event against the official results when defining the race cohort. The extraction lacks the 2023 Miami Grand Prix and 2025 Spanish Grand Prix. [2022 results](https://www.formula1.com/en/results/2022/races) · [2023 results](https://www.formula1.com/en/results/2023/races) · [2024 results](https://www.formula1.com/en/results/2024/races) · [2025 results](https://www.formula1.com/en/results/2025/races)

| Season | Split | Grands Prix present / held | Event-level lap records | Timed laps | Consolidated lap records | Drivers |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022 | Training | 22 / 22 | 23,577 | 23,050 | 19,639 | 22 |
| 2023 | Training | 21 / 22 | 23,284 | 22,845 | 20,205 | 22 |
| 2024 | Validation | 24 / 24 | 26,606 | 26,381 | 23,557 | 24 |
| 2025 | Testing | 23 / 24 | 25,489 | 25,135 | 22,053 | 21 |
| Total | | 90 / 92 | 98,956 | 97,411 | 85,454 | 31 distinct |

Counts cover only Grands Prix. A timed lap has a positive, nonmissing `LapTime`. Drivers are distinct `Driver` abbreviations. The fixed split yields 43 training, 24 validation, and 23 test races. Fit any learned preprocessing on 2022 and 2023, use 2024 for feature and model selection, and hold 2025 for final evaluation. The release's classification split is unsuitable for this evaluation because its card describes a fallback to row-level splitting.

## Columns, types, and units

| Dataset | pandas dtype (Arrow type) | Columns |
| --- | --- | --- |
| Event-level and 35-column export | `str` (`string`) | `Driver`, `Team`, `Compound`, `TrackStatus`, `EventName`, `Session` |
| Event-level and 35-column export | `float64` (`double`) | `LapNumber`, `LapTime`, `Sector1Time`, `Sector2Time`, `Sector3Time`, `TyreLife`, `Stint`, `PitInTime`, `PitOutTime`, `Position`, `Time`, `AirTemp`, `TrackTemp`, `Humidity`, `Pressure`, `WindSpeed` |
| Event-level and 35-column export | `bool` (`bool`) | `FreshTyre`, `IsAccurate`, `Rainfall` |
| Event-level and 35-column export | `int64` (`int64`) | `Year`, `WindDirection`, `IsSafetyCar`, `IsVSC` |
| 35-column export additions | `float64`, `int64`, `str`, `float32` | `LapTimeSec`, `RaceProgress` (`float64`), `HasPitIn`, `HasPitOut` (`int64`), `EventKey` (`str`), `Risk_SafetyCar` (`float32`) |
| 18-column paper export | `str`, `int64`, `float64`, `bool`, `float32` | `Year`, `EventName`, `Session`, `Driver`, `Team`, `LapNumber`, `LapTimeSec`, `Compound`, `TyreLife`, `Stint`, `Position`, `AirTemp`, `TrackTemp`, `Humidity`, `Rainfall`, `IsSafetyCar`, `Risk_SafetyCar`, `Risk_SafetyCar_cal`. Shared columns retain the types above. `Risk_SafetyCar_cal` is `float64`. |

- **Lap timing.** `LapTime` and sector durations are decimal seconds. In the consolidated file `LapTimeSec` equals `LapTime` for all 89,980 rows, and the three sectors sum to the lap time within 0.01 seconds. Grand Prix lap times range from 67.012 to 2,526.253 seconds in the event files, with a median of 89.877 seconds. Inspect extreme laps during eligibility design. `Time`, `PitInTime`, and `PitOutTime` are seconds on the session clock. No `LapStartTime`, `RoundNumber`, `DriverNumber`, `Deleted`, or `FastF1Generated` columns are available in these Parquets. [FastF1 timing reference](https://github.com/theOehrly/Fast-F1/blob/main/docs/api_reference/timing_data.rst)
- **Tyres and stints.** Grand Prix compounds include `SOFT`, `MEDIUM`, `HARD`, `INTERMEDIATE`, and `WET`. The literal strings `nan` and `None` account for 446 and 426 records, respectively. Treat them as missing compound labels during later preparation. `TyreLife` records tyre age in laps, including prior use where FastF1 records it, and ranges from 1 to 78. `Stint` ranges from 1 to 8. `FreshTyre` captures new-set status at stint start. [FastF1 lap field definitions](https://github.com/theOehrly/Fast-F1/blob/main/fastf1/core.py)
- **Weather.** `AirTemp` and `TrackTemp` are in degrees Celsius, `Humidity` in percent, `Pressure` in millibars, `WindSpeed` in m/s, `WindDirection` in degrees, and `Rainfall` is boolean. Weather is already associated with laps. The Parquets have no separate weather observation times or documented join rule, so point-in-time availability cannot be verified from these tables. Keep weather out of the initial model or evaluate it as a separately justified ablation. [FastF1 weather field definitions](https://github.com/theOehrly/Fast-F1/blob/main/fastf1/_api.py)
- **Track state.** `TrackStatus` contains concatenated codes for states observed during a lap. `1` is clear, `2` is yellow, `4` is Safety Car, and `6` is Virtual Safety Car. The consolidated export retains only `1`, `2`, `12`, and `21`. The event files retain other states and transitions. [FastF1 timing reference](https://github.com/theOehrly/Fast-F1/blob/main/docs/api_reference/timing_data.rst)

## Missing values and uniqueness

| Column | All event files (104,140 rows) | Grand Prix event files (98,956 rows) | Full 35-column export (89,980 rows) |
| --- | ---: | ---: | ---: |
| `LapTime` | 1,667 | 1,545 | 0 |
| `Sector1Time` | 2,182 | 2,061 | 0 |
| `Sector2Time` | 189 | 175 | 0 |
| `Sector3Time` | 301 | 288 | 0 |
| `TyreLife` | 1,081 | 1,081 | 887 |
| `Stint` | 446 | 446 | 382 |
| `Position` | 148 | 141 | 0 |
| `PitInTime` | 100,586 | 95,562 | 89,980 |
| `PitOutTime` | 100,592 | 95,564 | 89,980 |

Other columns have no nulls in these files. The table counts nulls only, so it excludes the string placeholders in `Compound`. Absent pit timestamps are expected on ordinary laps. The paper export has 887 missing `TyreLife` values and 382 missing `Stint` values, and omits pit timestamps entirely.

There are zero exact duplicate rows in the full event concatenation and 35-column export, and zero duplicate `(Year, EventName, Driver, LapNumber)` keys in all three lap datasets. Each key component is populated in the event and consolidated files. Lap numbers are positive whole numbers stored as `float64`. All 89,980 consolidated lap keys match event-level records flagged `IsAccurate = True`. The filtered export therefore removes the 14,160 event records flagged inaccurate, including all records with pit timestamps.

## Consecutive sequences

Sort by `Year`, `EventName`, `Driver`, and `LapNumber`, then check adjacent differences separately in each driver-race. All 1,794 Grand Prix driver-races in the event files start at lap 1, with no internal missing lap numbers or non-increasing consecutive `Time` values. After requiring valid timing, the 1,545 missing lap times break some runs. The 35-column Grand Prix subset has 3,490 jumps in lap numbering across 1,671 of its 1,737 driver-races. A shift by one row on that export can skip real laps.

Candidate windows below require consecutive positive timed laps for the entire history and immediate next-lap target. The final column also requires accurate laps, `TrackStatus = '1'`, no reported rainfall, a dry compound, and populated tyre age and stint throughout the window. These counts are an audit of coverage before final eligibility rules.

| Season | Event files, 1 history lap | Event files, 5 history laps | Event files, 10 history laps | Event files, 10 history laps with stricter criteria |
| --- | ---: | ---: | ---: | ---: |
| 2022 | 22,349 | 19,897 | 17,039 | 5,459 |
| 2023 | 22,243 | 20,051 | 17,520 | 7,564 |
| 2024 | 25,797 | 23,653 | 21,115 | 9,936 |
| 2025 | 24,556 | 22,617 | 20,231 | 9,596 |

The coverage supports comparing vanilla RNN, LSTM, and GRU models alongside persistence, moving average, and linear regression using the same eligible target laps. Overlapping windows are correlated. Summarize errors by race as well as across laps. A benchmark defined using the target lap's realized track state measures performance conditional on that state.

## Engineered features and leakage

Define the forecast cutoff at the end of lap `t` and predict `LapTime` on lap `t+1`. Use the following constraints when preparing data.

| Field or feature | Evidence and treatment |
| --- | --- |
| `LapTimeSec`, sector times, position, and tyre state | `LapTimeSec` duplicates `LapTime`. The target lap's elapsed time and sectors expose the outcome. Its final position, actual pit activity, and post-stop tyre state are also future observations. Use completed-lap values through `t`. |
| `RaceProgress` | All 89,980 values match `LapNumber / max(LapNumber)` within the corresponding season and event in the consolidated table. That maximum uses the finished race and the publisher's filtering. Use `LapNumber` or a race distance known at the cutoff. |
| `HasPitIn`, `HasPitOut`, `EventKey` | Both pit flags are constant zero in the consolidated file. The event files provide actual pit timestamps for auditing stop activity. Use the season-event identity for grouping and splitting. |
| `IsSafetyCar`, `IsVSC`, `TrackStatus` | In the 104,140 event rows, the two labels exactly match the presence of codes `4` and `6` in `TrackStatus`. In the 35-column export, the labels disagree with those tests on 621 and 243 rows. The release describes alignment to race-control messages, but the local documentation does not explain the disagreement or establish the label's availability at lap end. Use completed-lap track status for observable context and hold the publisher's labels out of model inputs. |
| `Risk_SafetyCar`, `Risk_SafetyCar_cal`, and risk-window CSVs | These are outputs of the publisher's classification workflow. The documentation provides no point-in-time guarantee or fold provenance for these row scores relative to Box N' Lap's seasons. Exclude them from all forecasting inputs. |
| Future SC/VSC targets | The release description discusses forward-looking safety-car targets. No explicit future-horizon SC/VSC column is present in the three Parquet schemas. Any future-window label created later belongs on the outcome side of a risk experiment. [Mendeley Data release](https://data.mendeley.com/datasets/djr8rnjtjp/1) |

## Pit-stop simulation feasibility

The Grand Prix event files contain 3,394 pit-in and 3,392 pit-out timestamps. Pairing a lap's pit-in with a later pit-out timestamp on the immediately following lap for the same driver and race finds 3,285 candidate pairs. Of these, 3,259 coincide with an increase in `Stint`. The median entry-to-exit interval is 23.72 seconds, with a maximum of 7,610.05 seconds. Such intervals may include long interruptions, and entry-to-exit time measures time in pit lane. Estimating net race-time loss also requires an estimate of the on-track time displaced by the stop.

If multi-lap validation supports the optional simulation, use the forecasts for clean lap pace and compare candidate stop laps from a common observed race state. Specify the post-stop compound and starting age, account for pit loss once, and test how rankings change across plausible losses. Use clean event-level stops from training data if calibrating that assumption. Future traffic, fuel load, tyre set availability, warm-up, interruptions, and rival responses remain uncertain. State the assumed race horizon and weather conditions, and interpret rankings as scenario results.
