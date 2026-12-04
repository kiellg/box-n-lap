# Model capacity experiments

## Controlled design

Phase 6C compares vanilla RNN, LSTM, and GRU at hidden sizes 32, 64, and 128 with seeds 42, 123, and 2026. All models predict the next-lap residual from the last completed lap. The design contains 27 runs. It reuses the nine width-64 residual runs from Phase 6A and schedules eighteen new runs at widths 32 and 128.

The original five-lap cohort contains 22,790 training targets from 2022-2023 and 15,031 validation targets across 23 Grands Prix in 2024. Using that cohort keeps the data, feature transformation, residual normalization, and archived models comparable. Phase 6B required ten eligible preceding laps even for a five-lap input, selected a smaller cohort, and fitted features on different training histories. Its five-lap results therefore estimate accuracy on a different validation population. [Sequence-length methodology](sequence_length_experiments.md#common-target-cohort-and-transformation)

The model uses one recurrent layer, no dropout, batch size 128, Adam with learning rate 0.001, Huber delta 1 in standardized units, and validation-MAE early stopping with patience 10 and a 100-epoch budget. Before training a capacity run, the pipeline compares its saved configuration fields with the corresponding seed and architecture's Phase 6A reference. The allowed configuration differences are the experiment ID, hidden size, and parameter count. The phase reads the original prepared training and validation arrays. The 2025 split stays held out.

## Capacity and parameter counts

With 67 inputs, a width of `H`, and one recurrent layer, the recurrent input and hidden matrices have `67H + H²` weights per gate group and two bias vectors of length `H`. Vanilla RNN has one group, GRU has three, and LSTM has four. All use a scalar linear head with `H + 1` trainable parameters. The analysis instantiates each architecture and verifies the counts against its saved run configuration.

| Hidden size | Vanilla RNN | LSTM | GRU |
| ---: | ---: | ---: | ---: |
| 32 | 3,265 | 12,961 | 9,729 |
| 64 | 8,577 | 34,113 | 25,601 |
| 128 | 25,345 | 100,993 | 75,777 |

Equal hidden widths imply different parameter counts and different recurrent computation because of the gated architectures. Increasing width increases the recurrent matrix size quadratically and increases activation memory. Measured epoch time also depends on device, kernel behavior, and batch size. Total training duration depends on when early stopping triggers. Which widths improve forecasting remains an empirical question.

## Analysis

The verifier checks training and validation fingerprints, feature order, saved epoch history, and model parameter counts. It matches predictions to the original validation targets by year, Grand Prix, driver, and lap number, verifies actual lap times, and recomputes the metrics. The original Phase 6A persistence predictions give a reference MAE of 0.415417 s on this cohort. The width-64 mean residual MAEs were 0.408593 s for RNN, 0.415292 s for LSTM, and 0.410847 s for GRU. [Archived seed results](../results/reproducibility/configuration_summary.csv)

For each configuration report the mean, sample standard deviation, minimum, and maximum MAE across the three seeds, mean RMSE, mean R², number of seeds below persistence, percentage improvement over persistence, mean training duration, and mean per-seed epoch duration. Percentage improvement is 100 times the persistence MAE minus the configuration mean MAE, divided by persistence MAE. Positive values favor the model.

For each architecture compare widths 32 and 128 with width 64. Average absolute errors across the three seeds for each validation lap, then subtract the matched width-64 error. Negative differences favor the candidate width. Draw whole Grands Prix with replacement for 10,000 paired replicates using seed 401, common race draws for all six contrasts, and lap-weighted mean differences. The 95% percentile interval is conditional on the fitted runs. It addresses race uncertainty separately from the sample standard deviation across seeds. [Paired bootstrap methodology](reproducibility.md#paired-race-bootstrap)

The Pareto frontier uses mean validation MAE and trainable parameter count, both minimized across the nine configurations. A configuration is dominated when another has equal or lower values on both objectives and a strictly lower value on at least one. Equal pairs remain on the frontier together if undominated.

The six bootstrap intervals are pointwise and unadjusted for multiple comparisons. The small number of race clusters, dependence across races, and reuse of 2024 for early stopping and configuration selection limit inference. Treat the ordering and frontier as exploratory validation findings. A final generalization estimate requires frozen configuration choices and evaluation on a previously held-out season.

## Reproduction

From the repository root in PowerShell, use the existing `.venv` and original prepared five-lap artifacts. These commands verify the nine archived runs and preview the plan.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m src.compare_hidden_sizes --verify-reuse
.\.venv\Scripts\python.exe -m src.compare_hidden_sizes --plan
```

Start the eighteen new runs manually. The runner streams training progress, skips verified completed runs, resumes from the latest checkpoint, and stops on failure.

```powershell
.\experiments\run_hidden_sizes.ps1
```

### Individual training

Choose an architecture (`rnn`, `lstm`, or `gru`), new width (32 or 128), and seed (42, 123, or 2026). These commands use the corresponding archived device `cuda:0` from this checkout. Repeat an interrupted command with `--resume`.

```powershell
.\.venv\Scripts\python.exe -u -m src.train --experiment-id CAP_RNN_H32_S42 --architecture rnn --prediction-mode residual --sequence-length 5 --target-history-length 5 --hidden-size 32 --seed 42 --device cuda:0
.\.venv\Scripts\python.exe -u -m src.train --experiment-id CAP_LSTM_H128_S123 --architecture lstm --prediction-mode residual --sequence-length 5 --target-history-length 5 --hidden-size 128 --seed 123 --device cuda:0

$architecture = 'gru'
$width = 32
$seed = 2026
$experimentId = "CAP_$($architecture.ToUpperInvariant())_H${width}_S${seed}"
.\.venv\Scripts\python.exe -u -m src.train --experiment-id $experimentId --architecture $architecture --prediction-mode residual --sequence-length 5 --target-history-length 5 --hidden-size $width --seed $seed --device cuda:0
```

### Analysis after training

```powershell
.\.venv\Scripts\python.exe -m src.compare_hidden_sizes
```

Analysis requires all 27 verified runs. It writes `seed_metrics.csv`, `configuration_summary.csv`, `paired_race_bootstrap.csv`, and `pareto_frontier.csv` under `results/hidden_size/`. New training artifacts are in `results/hidden_size/runs/`. The six 300 DPI figures under `figures/hidden_size/` show mean MAE by width, individual seeds, architecture comparisons, MAE by parameter count with the Pareto frontier, training efficiency, and paired bootstrap intervals.
