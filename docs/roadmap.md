# Box N' Lap development roadmap

The instructor approved the self-defined CMPE 401 project, *Box N' Lap: A Comparative Study of Recurrent Neural Networks for Formula 1 Race Pace Forecasting*. The course deadline is December 13, 2026.

## Milestones

| Milestone | Status | Outcome |
| --- | --- | --- |
| 1. Initialize the repository | Complete | Project structure, initial dependencies, approved proposal, and experiment log |
| 2. Define and prepare the data | Complete | Mendeley event-level Parquet workflow, race-session inventory, documented lap eligibility and feature timing, and training-only EDA. The split uses 2022-2023 for training, 2024 for validation, and 2025 for testing within the same technical regulation era. |
| 3. Establish baselines | Complete | Sequence generation and shared 2024 validation for persistence, moving average, and linear regression |
| 4. Compare recurrent architectures | Seed stability runs pending | Phase 5 completed the six controlled 2024 comparisons at seed 42. Phase 6A verified those runs and prepared twelve additional runs at seeds 123 and 2026. Later studies can vary sequence length, model complexity, and tyre and race features. Freeze the selected configurations before evaluating 2025. |
| 5. Investigate pit-stop simulation | Optional | Compare candidate stop laps only if multi-lap validation and the stated assumptions support the comparison. Check sensitivity to the assumed net pit loss. |
| 6. Package the course submission | Planned | Final figures and tables, report, presentation video, and a verified repository workflow |

## Course deliverables

- A 4 to 6 page double-column academic report covering the research question, data, methods, results, and limitations.
- A 3-minute presentation video explaining the forecasting task, recurrent architecture comparison, and main findings.
- A complete and reproducible GitHub repository with setup and run instructions, experiment settings and seeds, and the workflow for regenerating the reported outputs.
