# Recurrent forecasting methodology

## Environment

Phase 5A verified Python 3.11.9 (64-bit), PyTorch 2.11.0+cu128, CUDA 12.8 in the PyTorch build, and an NVIDIA GeForce RTX 4070 Laptop GPU with 8,188 MiB of memory and NVIDIA driver 616.56. A CUDA tensor operation and all six GPU smoke runs succeeded. The existing installation was reused.

For a fresh Windows PowerShell environment, install Python 3.11 and use the commands below. The dependency versions reproduce those used by preprocessing, model verification, and plotting. [PyTorch CUDA 12.8 wheel index](https://download.pytorch.org/whl/cu128/torch/)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt "pandas==3.1.2" "numpy==2.4.6" "matplotlib==3.11.2" "scikit-learn==1.9.1" "tqdm==4.70.1"
.\.venv\Scripts\python.exe -m pip install "torch==2.11.0+cu128" --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -c "import sys, torch; print(sys.version); print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(torch.cuda.get_device_name(0)); print(torch.ones(1, device='cuda').item())"
```

The training CLI defaults to CUDA and exits with an error if the requested device is unavailable. Use `--device cpu` explicitly for CPU development. The CLI accepts `cuda:<index>` for selecting a specific GPU.

## Architecture and controlled comparison

Each model takes batch-first input shaped `(batch, sequence length, input size)`. The final recurrent output passes through dropout and the same scalar linear head. With more than one recurrent layer, dropout also applies between recurrent layers. Input size comes from the prepared feature metadata.

| Architecture | Recurrent state update | Direct | Residual | Trainable parameters at 67 inputs and width 64 |
| --- | --- | --- | --- | ---: |
| Vanilla RNN | Applies tanh to a learned combination of the current input and previous hidden state | DL01 | DL04 | 8,577 |
| LSTM | Uses input, forget, and output gates with a separate memory cell | DL02 | DL05 | 34,113 |
| GRU | Uses reset and update gates to control a single hidden state | DL03 | DL06 | 25,601 |

Counts include the linear head and both recurrent bias vectors. Equal hidden width gives different parameter counts because each gated architecture learns additional weight matrices and biases.

All six runs use the same 22,790 training targets from 2022-2023 and 15,031 validation targets from 2024, with the same five-lap histories, 67 inputs, feature order, and training budget. The default settings are hidden size 64, one layer, dropout 0, batch size 128, Adam with learning rate 0.001, at most 100 epochs, patience 10, and seed 42. The CLI also accepts `--sequence-length`, `--target-history-length`, `--hidden-size`, `--num-layers`, `--dropout`, `--batch-size`, `--learning-rate`, `--epochs`, `--patience`, and `--seed`. Use a distinct experiment ID for a different configuration and supply sequence artifacts for the selected lengths. The clean-pace eligibility rules and chronological split follow the baseline workflow. [Baseline methodology](baseline_methodology.md)

## Forecast targets and optimization

Direct prediction learns the next lap time. Residual prediction learns the difference between that time and the driver's last completed lap time. Each mode standardizes its target using the population mean and standard deviation of the selected training targets. A constant training target uses scale 1. Predictions are converted back to seconds, and residual predictions are added to the last completed lap time from the original `lap_time_history` array. The forward pass takes completed-lap features only.

The model uses float32 inputs and minimizes Huber loss with delta 1 in standardized target units. Training shuffles examples each epoch. Validation runs in evaluation mode without gradients. The earliest epoch at the lowest validation MAE is selected, and ten consecutive epochs without improvement trigger early stopping under the default settings. Final validation metrics and predictions are recomputed from the best checkpoint. Separate target standardization makes the effective Huber transition in seconds about 10.996 s for direct prediction and 0.665 s for residual prediction. Compare the two modes using seconds-based evaluation metrics. [Reproducibility methodology](reproducibility.md)

The run seeds Python, NumPy, and PyTorch, and disables cuDNN benchmarking. Identical seeds and restored RNG states help reproduce a run on the same setup. Exact results can still vary with hardware, device, library versions, and nondeterministic CUDA operations. [PyTorch reproducibility notes](https://docs.pytorch.org/docs/2.11/notes/randomness.html)

## Checkpoints, logs, and timing

Each completed epoch commits an atomic `latest.pt` with its model, Adam state, epoch, early-stopping counter, history, best model snapshot, and Python, NumPy, CPU PyTorch, and selected CUDA RNG states. The run updates `history.csv` after every epoch and writes `best.pt` on improvement. On Ctrl+C, the current partial epoch is discarded. Repeating the same command with `--resume` restores the saved state and repairs the derived files from it. Both checkpoints carry the configuration and target transform.

Full runs save `config.json`, both checkpoints, `history.csv`, `validation_predictions.csv`, `validation_mae_by_race.csv`, and `metrics.json` under `results/deep_learning/<experiment-id>/`. Completed full runs update their row in the shared experiment log. Its `epochs` column is the maximum allowed, while `epochs_completed`, `best_epoch`, and `stop_reason` capture what actually happened. Smoke runs use `results/deep_learning_smoke/` and bypass the shared log.

CUDA is synchronized around timed work. Training duration sums completed epoch times, including validation and epoch metrics, and excludes setup, checkpoint writes, and final inference. Inference duration covers batched forward execution and output concatenation with tensors already on the selected device. It excludes loading, conversion back to seconds, and scoring. The original baseline timings measure a CPU prediction call and, for linear regression, its fit call. Report times as hardware- and procedure-dependent measurements.

## Validation findings and smoke timing

The existing full-cohort validation MAEs are 0.415417 s for persistence, 0.449215 s for moving average, and 0.432181 s for linear regression. Phase 5B completed the six seed 42 runs. The lowest seed 42 MAE was 0.410698 s for the residual RNN. [Baseline results](baseline_methodology.md#validation-and-outputs) · [Phase 5 metrics](../results/deep_learning/comparison_metrics.csv)

Each Phase 5A smoke run used the same seeded subsets of 2,048 training and 1,024 validation targets for two epochs. The elapsed column sums the two measured epochs. The measured throughput uses epoch 2 training time, after the first epoch initialized the CUDA kernels. The full-epoch estimate scales epoch 2 training and validation time from 16 and 8 batches to 179 and 118 batches, respectively. It excludes startup and I/O and is sensitive to the short measurement window.

| Run | Best smoke epoch | Measured elapsed (s) | Measured training examples/s | Estimated full epoch (s) |
| --- | ---: | ---: | ---: | ---: |
| DL01 | 2 | 0.653 | 86,096 | 0.382 |
| DL02 | 2 | 0.335 | 63,845 | 0.427 |
| DL03 | 2 | 0.329 | 76,618 | 0.385 |
| DL04 | 2 | 0.316 | 79,356 | 0.364 |
| DL05 | 1 | 0.310 | 64,557 | 0.441 |
| DL06 | 1 | 0.305 | 66,496 | 0.410 |

## Comparative outputs and limitations

After all six controlled runs complete, `python -m src.compare_recurrent` matches the predictions of all nine models by season, event, driver, and lap number, and verifies the observed lap times. It reports MAE, RMSE, R², improvement over persistence, parameters, timing, and MAE by Grand Prix. Improvement is 100 times the persistence MAE minus the model MAE, divided by the persistence MAE. Positive percentages indicate lower MAE. The command requires six full runs and saves nine 300 DPI figures. [Reproduction commands](../README.md#full-training-commands-for-phase-5b)

The clean-pace cohort conditions on realized target eligibility. Overlapping windows and laps from the same race are correlated. Per-race summaries help expose variation hidden by aggregate metrics. A single seed and equal hidden width leave differences in initialization and model capacity as potential explanations for a performance gap. The smoke runs verify mechanics on small subsets. An architectural ranking requires the full validation runs. The 2025 split remains held out.
