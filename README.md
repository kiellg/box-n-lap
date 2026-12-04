# Box N' Lap: A Comparative Study of Recurrent Neural Networks for Formula 1 Race Pace Forecasting

Box N' Lap forecasts a driver's next Formula 1 race lap time using information available at the end of the current lap. Accurate one-lap forecasts can help quantify changes in race pace during a stint. This instructor-approved CMPE 401 project at UBC asks how **vanilla RNN, LSTM, and GRU** compare with simple forecasts, and how prediction target, history length, model capacity, and feature groups affect accuracy.

## Main findings

- On 2024 validation, residual forecasting reduced mean MAE relative to direct forecasting for all three full-feature architectures. The lap-time-only residual LSTM had the lowest validation MAE, **0.393687 s**, and was frozen as the primary configuration before 2025 scoring.
- On the 2025 holdout, the primary LSTM achieved **0.324648 s MAE**, a **5.15323%** improvement over persistence. All three lap-only architectures improved on persistence at all three seeds.
- The lap-only GRU had the lowest numerical test MAE, **0.324415 s**. The roughly 0.000233 s gap to the LSTM is descriptive. The frozen primary contrast compares the LSTM with persistence.

## Data and methodology

The sole data source is Tanvinur Rahman Siam (2026), *Multi-Season Formula 1 Lap Dataset with Race-Control-Based Safety Car Labels (2022-2025)*, version 1, Mendeley Data, DOI **10.17632/djr8rnjtjp.1**, licensed **CC BY 4.0**. The publisher derived the event-level Parquets from FastF1. The project uses the event files, excludes pre-season sessions, and stays within the 2022–2025 technical regulation era. [Dataset and citation](https://data.mendeley.com/datasets/djr8rnjtjp/1)

| Split | Seasons | Eligible targets on the original five-lap cohort |
| --- | --- | ---: |
| Training | 2022–2023 | 22,790 |
| Validation | 2024 | 15,031 |
| Held-out test | 2025 | 14,162 across 22 eligible Grands Prix |

Each forecast uses consecutive completed laps from one driver and race. The clean-pace cohort requires accurate positive lap times, clear track, valid dry-tyre information, and no recorded pit entry or exit. Feature transforms and target normalization are fitted on training data. The vanilla RNN, LSTM, and GRU use a scalar head on the last recurrent output. Direct models predict the next lap time. Residual models predict its change from the last completed lap, in seconds after decoding. Persistence, moving average, and linear regression provide reference forecasts. [Dataset audit](docs/dataset_audit.md) · [Benchmark rules](docs/preprocessing.md) · [Model training](docs/deep_learning_methodology.md)

## Validation experiments

| Study | Main 2024 result |
| --- | --- |
| Architecture and seed stability | Full-feature residual mean MAEs were 0.408593 s for RNN, 0.415292 s for LSTM, and 0.410847 s for GRU, against 0.415417 s for persistence. Their paired intervals against persistence included zero. |
| Sequence length | Five-lap RNN had the lowest MAE, 0.429714 s, on the separate ten-lap eligibility cohort. Persistence was 0.440691 s on that cohort. |
| Hidden size | Full-feature GRU H128 reached 0.406833 s, the best mean MAE in the capacity study. |
| Feature ablation | Lap-only LSTM reached 0.393687 s. Removing identity columns also reduced mean MAE for every tested architecture relative to its full-feature counterpart. |

In total, the study completed 90 unique neural training runs. The held-out protocol froze 30 checkpoints across 10 configurations, with seeds 42, 123, and 2026 in each, plus three baselines. [Detailed validation results and limitations](docs/research_summary.md) · [Frozen manifest](experiments/final_evaluation_manifest.json) · [Final protocol](docs/final_evaluation_protocol.md)

## Held-out test results

| Configuration | 2025 MAE (s) | Improvement over persistence | Seeds beating persistence |
| --- | ---: | ---: | ---: |
| Persistence | 0.342287 | 0.00% | |
| Moving average | 0.373708 | −9.18% | |
| Linear regression | 0.372820 | −8.92% | |
| RNN LAPONLY H64 | 0.326579 | 4.59% | 3/3 |
| **LSTM LAPONLY H64 (primary)** | **0.324648** | **5.15%** | **3/3** |
| GRU LAPONLY H64 | 0.324415 | 5.22% | 3/3 |

Neural values average the individual seed metrics. The primary paired difference, defined as model MAE minus persistence MAE, was **−0.017639 s**. A 10,000-replicate paired bootstrap over whole Grands Prix gave a pointwise 95% interval of **[−0.022547, −0.012541] s**. This interval measures uncertainty across the sampled races with the fitted models held fixed. The LSTM's test seed SD was **0.000673 s**, a separate measure of run-to-run variability. Other test contrasts are secondary and unadjusted for multiplicity. [Test metrics](results/final_test/configuration_summary.csv) · [Paired intervals](results/final_test/paired_race_bootstrap.csv)

![Held-out 2025 MAE for all frozen configurations and reference baselines](figures/final_test/test_model_comparison.png)

![Paired race-bootstrap intervals against persistence, with the primary LSTM comparison highlighted](figures/final_test/paired_race_bootstrap.png)

<details>
<summary>Additional results figures</summary>

![Held-out comparison of full-feature direct and residual forecasts](figures/final_test/direct_vs_residual.png)

![Phase 7 validation MAE and seed variability by feature set](figures/feature_ablation/mean_mae_by_feature_set.png)

![Validation versus held-out MAE for the frozen configurations](figures/final_test/validation_vs_test.png)

</details>

## Installation and reproduction

Use Python 3.11. The reference environment used Python 3.11.9 and PyTorch 2.11.0+cu128 on a Windows NVIDIA GPU. For an exact Windows dependency snapshot, CPU setup on other platforms, and the GPU-specific PyTorch install, see the [reproduction guide](docs/reproduction.md#installation).

**Windows PowerShell**

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
~~~

**macOS or Linux**

~~~bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
~~~

After installing PyTorch, verify the frozen checkpoints and run the offline suite from the repository root. These commands leave the real test arrays unopened.

~~~powershell
.\.venv\Scripts\python.exe -m src.evaluate_final --verify-manifest
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
~~~

The [reproduction guide](docs/reproduction.md) separates reading saved results, rebuilding the dataset, evaluating the exact published models in a scratch workspace, and independently retraining the experiments. The existing test results remain frozen, and the held-out season is reserved for evaluation of the fixed configurations.

## Repository structure

| Path | Contents |
| --- | --- |
| `src/`, `models/` | Preprocessing, training, recurrent architectures, and evaluation |
| `experiments/` | PowerShell runners, validation ledger, and frozen manifest |
| `data/` | Local dataset paths and the frozen preprocessing metadata |
| `results/`, `figures/` | Saved validation and held-out artifacts and selected best checkpoints |
| `tests/` | Offline regression tests with synthetic fixtures |
| `docs/` | Research summary, methodology, protocol, and reproduction steps |

## Limitations and future work

The evaluation applies to eligible clean-pace laps at the race-lap cutoff. Pit transitions, wet-tyre laps, and disrupted windows fall outside the benchmark. Consecutive windows overlap, the number of race clusters is limited, Miami 2023 and Spain 2025 are missing from the source, and performance may shift across seasons and regulation eras. High R² partly reflects differences in typical lap times across circuits. The validation ablations change the input parameter count as well as feature information and support no causal feature attribution. [Full limitations](docs/research_summary.md#limitations)

Future work could assess generalization in a new regulation era, improve coverage of race interruptions, and validate multi-lap uncertainty before studying pit-stop scenarios.
