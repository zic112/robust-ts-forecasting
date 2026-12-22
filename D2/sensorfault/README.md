# ETTh1 benchmark replay

Use the project environment, data/ETTh1.csv and SensorFault-Bench revision f8f99f57d98e0f4780003a3c5512370e185b2aa6. From the project root run

```sh
SensorFault-Bench/.venv/bin/python -u D2/sensorfault_eval.py
SensorFault-Bench/.venv/bin/python D2/sensorfault_table.py
```

The default paper tables are full_results.csv and scenario_summary.csv in SensorFault-Bench/paper_artifact/tables/default_configuration. The comparison includes all 41 ETTh1 rows. The seven baseline models are the primary reference. D2 checkpoints use our training protocol and have no paper counterparts trained under identical conditions. These are point estimates for one evaluation draw, without a new hyperparameter search or bootstrap.

The 10,000 ordered indices come from the original GAT ETTh1 benchmark clean_test_samples.csv (source_sample_idx, seed 341970080). They index window starts in the held-out test split. The 96-step input and next 96 targets cover all seven series, standardized with training means and sample standard deviations. Duplicate draws are retained. The stock benchmark scenario builder applies the published scenario ordering, uniform severity and maximum eligible channel fraction 0.5. Targets remain clean. MissingData forward fills an internal contiguous gap across all channels. The models only see the resulting tensor. In particular the adaptive estimator treats the supplied values as observed because benchmark inference supplies no missingness mask. D2 outage training instead simulates trailing gaps on a subset of channels.

The control replay uses the 24-step SeasonalNaive template. replay.txt contains scenario, season length, replay MSE and published MSE. CPU inference uses 64 examples per forward. Scores average per-window MSE over all draws. Each model's worst MSE is its maximum scenario mean, not a mean of per-window maxima. Ratio is worst divided by clean. A small ratio can coexist with large absolute errors.

scores.csv contains the seven paper baselines and 12 D2 results. all_53.csv and comparison.html also include paper robustness variants. The other D2 datasets have no direct paper row. Traffic is a separate 862-channel dataset. No cross-dataset substitutions were made.

## Cost measurements

Run D2/compute_cost.py with the same environment from project root. compute.csv joins accuracy with PyTorch 2.6.0 arm64 macOS float32 inference, one CPU thread, 10 warmups and 51 timed forward passes per batch size. ms_b1 and ms_b16 are medians per batch, p90 columns are 90th percentiles. Inputs and masks are already resident. D2 uses trained weights and paper models use initialized seed-42 winner architectures. SeasonalNaive excludes one bookkeeping parameter. Chronos-2 uses the approximate 120M size from https://huggingface.co/amazon/chronos-2 and has no local timing. Weight KiB excludes activations and runtime state.

paper_train_s and paper_eval_s are selected run ledger durations, including validation or bookkeeping for zero-shot and seasonal methods, from compute_accounting/compute_ledger_official_runs.csv. fit_s is local MPS training including validation. These columns have different hardware and accounting and exclude full search cost.
