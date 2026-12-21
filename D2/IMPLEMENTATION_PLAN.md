# D2 baseline implementation plan

**Planning date** December 4, 2026  
**Phase deliverable** Eight clean-trained model–dataset baselines and three controlled robustness studies, with the first verified results available for today's mid-report.

Use the four model families named in the D2 brief on ETTh1 and ETTh2. Fit on clean training data, select checkpoints on clean validation MSE, and freeze them for all shift evaluations. The settings below are operational defaults for this phase. Record and justify any deviations before comparing results. [D2 brief, p. 9](../AI651_Project_Ideas.pdf#page=9)

## 1. Data and forecasting contract

| Item | Implementation |
| --- | --- |
| Data | Official hourly ETTh1 and ETTh2 files. Use the seven recorded channels `HUFL, HULL, MUFL, MULL, LUFL, LULL, OT` as inputs and forecast targets. Validate column order, increasing unique hourly timestamps, finite readings, and sufficient rows per split. Save source revision, file SHA-256, row counts, and time ranges. The timestamp indexes the split and forecast origins. The existing model interfaces receive sensor histories. |
| Split | Match the existing benchmark's chronological 60/20/20 split. With `n` valid rows, boundaries are `floor(0.6*n)` and `floor(0.8*n)`. Keep each 96-step history and 96-step target wholly inside its assigned partition. Fit independent per-channel global means and standard deviations on each dataset's training partition. Store the fitted values with the checkpoint. |
| Training | Start with the existing clean baseline recipe. Use batch size 16, 10,000 sampled training windows, 3,000 sampled validation windows, MSE, Adam at 0.0005, dropout 0.1, and base seed 42. Use up to 200 epochs, early-stopping patience 10, and the checkpoint with minimum clean validation MSE. ETTh2 receives the same declared configuration and its own fitted statistics. |
| Test origins | Let `o` index the first forecast row, history `[o-96,o)` and target `[o,o+96)`. For clean, gradual drift, and outages, take every fourth legal test origin starting at the first legal origin. Persist the list. The regime study uses its event-relative list and a clean control on the same origins. |

The D2 data loader implements the same chronology and train-only sample standard deviations, with its own deterministic sampled origins. Both dataset files are present locally. The loader verifies each raw SHA-256 against the manifest. ETTh2 is pinned to the recorded upstream revision. The independent D2 runner accepts both datasets directly. [Data provenance](data_sources.json) · [Official ETT archive](https://github.com/zhouhaoyi/ETDataset/tree/main/ETT-small) · [Existing ETTh1 specification](../SensorFault-Bench/data/datasets/specs.py#L115) · [Temporal split code](../SensorFault-Bench/data/data_module.py#L899)

## 2. Four comparable models

| Model | Trainable parameters | Existing configuration to reuse |
| --- | ---: | --- |
| Informer | 52,615 | Width 32, feed-forward width 160, four heads, two encoder blocks and one decoder block, label length 48, factor 3 |
| Autoformer | 53,642 | Width 32, feed-forward width 180, four heads, two encoder blocks and one decoder block, label length 48, factor 3, moving average 25 |
| iTransformer | 53,584 | Width 48, feed-forward width 128, four heads, two encoder blocks |
| GAT | 54,560 | Width 64, feed-forward width 128, four heads, two graph-attention blocks, fully connected sensor graph with self-loops |

Reuse the existing per-window centering, scaling, and inverse output transformation for all four. Verify model parameter counts at startup. Keep the original Informer as the primary comparison on both datasets, with its validation-selected residual variant available as an ablation. The trainable parameter counts span 3.7% from smallest to largest. Attention axes and computational costs differ, so record elapsed time and device as well. [Model implementations](../d2_forecasters.py) · [Fixed configurations](../d2_benchmark.py)

Train all eight model–dataset pairs from fresh initialization as requested. A rerun can resume only from a checkpoint inside its D2 output directory with a matching data, model, software, and device contract. Test every model on clean inputs and all three studies using the same frozen best-validation checkpoint. The 3,000 validation draws yield 2,992 scored windows after dropping the final incomplete batch, consistently across models.

## 3. Three controlled experiments

Use per-channel train-standardized coordinates in the definitions below. All conditions include a severity-zero identity check. Fix perturbation settings and random seeds before computing test results.

### A. Gradual drift in mean and variance

Apply a continuous ramp across the test segment to a reproducible panel of three sensor channels chosen from the seven. Keep the same panel across severities and models for each dataset. Let `r(t)` increase linearly from 0 at the first test row to 1 at the last test row. For selected channels, use `x'(t) = (1 + 0.5*s*r(t)) * x(t) + s*r(t)`. Other channels and clean targets stay fixed. Evaluate `s = 0, 0.25, 0.5, 0.75, 1`.

The offset changes the mean and the gain changes variance. Report MAE and RMSE versus severity and report matched clean deltas for early, middle, and late forecast origins. This shows how errors change as bias and gain accumulate while controlling for baseline difficulty across the test period.

### B. Sudden system regime change

Construct a synthetic counterfactual test series with a change point `t0`. Use the observed standardized trajectory `x` as the base signal and define `z(t)=x(t)` for `t<t0`. At `t0`, abruptly switch all channels to `z(t) = (1-a)*(x(t)+b) + a*z(t-1)`, with `a=0.65*s` and `b=0.75*s`. The new regime changes the level and introduces persistence in the underlying trajectory. Use `z` to create both histories and targets. Run `s = 0, 0.25, 0.5, 0.75, 1`. The sweep jointly varies new-regime memory and offset.

Use the 25%, 50%, and 75% points of the test segment as three separately generated counterfactuals on the same base series. At each, evaluate legal origins at four-hour intervals from 192 hours before to 192 hours after the event. Compare each event and severity with its clean counterpart at the exact same origins. Report pre-change windows with `o+96 <= t0`, transition windows with `o+96 > t0` and `o-96 < t0`, and post-change windows with `o-96 >= t0`. Within transition, identify forecasts made before the model has seen a new-regime reading (`o <= t0`). Plot forecast error by hours from the change point to show the frozen model's response as new observations arrive. These are controlled synthetic shifts, with three event placements on each original dataset.

### C. Contiguous sensor outages

Mask the last `k` hours of the observed history for the same three-channel panel used in A, with `k = 0, 6, 12, 24, 48` and original clean targets. Store the binary observation mask and forward-fill from the most recent earlier observed value within the input window. Use the frozen training mean if no earlier observed reading is available. The baseline backbones receive the filled history through their existing interface. The stored mask will support a later explicit comparison of uncertainty-aware methods.

Report MAE and RMSE versus outage duration and error by forecast lead. Use the same origins and channels at each duration so degradation measures the effect of extending the outage.

## 4. Scoring and reproducibility

- Compute MAE as the mean absolute error and RMSE as the square root of the mean squared error across all eligible origins, leads, and channels. Report standardized aggregate metrics for cross-channel comparison and per-channel metrics, including OT back in original units. Compute clean and shifted errors on paired observations and publish the absolute degradation, with relative change as a secondary summary.
- Save one row per dataset, model, scenario, severity, and event/time stratum with checkpoint ID, origin count, MAE, RMSE, and matched clean metrics. Save per-lead results and enough per-origin statistics to reproduce aggregates. Keep model selection records separate from test output.
- Produce a two-dataset clean baseline table, a severity curve for each of the three experiments on each dataset, a regime transition view, and a small run ledger. Include seed, device, package versions, data and code hashes, elapsed time, checkpoint path, split bounds, and paths to output tables. Compare matched deltas, and account for overlapping windows if reporting uncertainty intervals later.
- Before a full sweep, verify split disjointness, tensor shape, label alignment, identity at severity zero, target invariance for A and C, coherent transformed targets for B, no later-value access in filling, and identical origin IDs and perturbations across models. Inspect a small trace from each test before reporting numbers.

## 5. Mac implementation and run order

The [baseline notebook](notebooks/01_baselines.ipynb) validates both CSVs and trains or resumes fresh D2 runs. The [robustness notebook](notebooks/02_robustness.ipynb) loads their frozen D2 checkpoints and exports all three studies. Full training and evaluation require opting in in the notebooks. The notebooks delegate to the [runner](run.py), which uses the [scenario generators](protocol.py), [scoring](evaluate.py), and [report builder](report.py).

Use the existing SensorFault-Bench virtual environment, Python 3.12, MPS, float32, and batch size 16. The runner works in the main process with zero data-loader workers. Autoformer performs its complex FFT on CPU under MPS. Smoke outputs are isolated from the production run directory.

From the project root, run checks on the local Mac before launching the full serial pipeline:

```bash
SensorFault-Bench/.venv/bin/python D2/run.py preflight --device mps
SensorFault-Bench/.venv/bin/python D2/run.py smoke --device mps --run-dir D2/runs/smoke-mps
```

After reviewing the checks, run the following to train and evaluate one pair at a time. The order is ETTh1 then ETTh2, with iTransformer, GAT, Autoformer, and Informer on each dataset.

```bash
SensorFault-Bench/.venv/bin/python -u D2/run.py run --device mps
```

Use `train` and `evaluate` separately to finish all training before evaluation. Repeat `--dataset` or `--model` to limit a run. Use `--device cpu` consistently for a CPU run and a separate `--run-dir` when a different device has already written checkpoints. Use `report` to summarize whichever full pairs have finished. The run ledger marks pending pairs. For the mid-report, cite earlier ETTh1 evidence as historical and report completed new D2 pairs separately. [Verified results and status](HANDOFF.md)

## Learning-rate follow-up

Use [tune.py](tune.py) for the separate tuned comparison. For every model and dataset, train two five-epoch pilots from the same initialization and with the same data draws. Compare their best clean validation MSE at rates 0.0001 and 0.0005. Break exact ties by selecting the lower rate. Continue the winning pilot from its saved model and optimizer state. The five pilot epochs count toward the usual 200-epoch cap and its validation history counts toward patience 10. Run the unchanged D2 clean and shifted evaluations only on the winning full checkpoint.

From the project root, use the MPS preflight and then start the serial run:

```bash
SensorFault-Bench/.venv/bin/python D2/tune.py preflight --device mps --run-dir D2/runs/lr-preflight-mps
SensorFault-Bench/.venv/bin/python -u D2/tune.py run --device mps
```

The tuned run defaults to `D2/runs/lr-tuned/`. The `lr_selection.csv` file records both trials per pair. Repeating the command resumes the same run. The smoke stage uses its own run directory and a one-epoch pilot, then carries the winner to two epochs with a reduced data budget.

## Electricity and METR-LA extension

| Dataset | Source series | Forecast task | Drift/outage panel |
| --- | --- | --- | --- |
| Electricity | 26,304 hourly rows from 321 clients | 96 hours of history → 96 hours of load | 138 clients |
| METR-LA | 34,272 five-minute rows from 207 sensors | 8 hours of history → 8 hours of traffic speeds | 89 sensors |

Use all channels and follow the original chronological 60/20/20 split, training window budget, batch size, fixed Adam learning rate, and checkpoint selection. The drift and outage panels preserve the original fraction of affected channels (3/7, rounded). The outage sweep withholds 6, 12, 24, or 48 samples, equivalent to 30 minutes, 1 hour, 2 hours, or 4 hours for METR-LA. The regime test retains the original 96-step horizon, event locations, and origin offsets in samples. Report plots convert outage duration and event offsets to hours.

METR-LA zero and non-finite readings are treated as missing. Fit means and scales on observed training readings only. Fill missing inputs with the last reading within the same split, using the fitted mean before the first observation. Inject synthetic perturbations into the filled trajectories and exclude naturally missing targets from clean and shifted scores and from MSE training. The METR-LA graph baseline uses the same fully connected graph rule as on ETTh. These are D2 comparisons using its split and 96-step task. [Monash electricity release](https://zenodo.org/records/4656140) · [DCRNN release](https://github.com/liyaguang/DCRNN) · [METR-LA CSV mirror](https://zenodo.org/records/5146275)

| Model | Electricity parameters | METR-LA parameters |
| --- | ---: | ---: |
| Informer | 54,245 | 54,075 |
| Autoformer | 53,934 | 54,150 |
| iTransformer | 53,584 | 53,584 |
| GAT | 54,560 | 54,560 |

Widths for Informer and Autoformer are fixed before training to keep the four models within 1.9% in trainable parameter count. Attention across all channels still costs more compute for GAT and iTransformer. Both raw files are in the project `data/` folder. For another checkout, download the exact files from [the data manifest](data_sources.json) or use the commands below.

```bash
curl -fLsS 'https://zenodo.org/records/4656140/files/electricity_hourly_dataset.zip?download=1' -o data/electricity_hourly_dataset.zip
curl -fLsS 'https://zenodo.org/records/5146275/files/METR-LA.csv?download=1' -o data/METR-LA.csv
```

From the project root, run the device checks and then train and evaluate sequentially.

```bash
SensorFault-Bench/.venv/bin/python -u D2/run.py preflight --device mps --dataset Electricity --dataset METR-LA
SensorFault-Bench/.venv/bin/python -u D2/run.py smoke --device mps --dataset Electricity --dataset METR-LA
SensorFault-Bench/.venv/bin/python -u D2/run.py run --device mps --dataset Electricity --dataset METR-LA
```

The full run writes to `D2/runs/baseline-extended/`. Repeat the command to resume an interrupted run. The first full epoch logs actual training and validation time for each model.

## 6. Frozen-backbone intervention experiment

Use the existing clean-selected checkpoints for GAT, iTransformer, Autoformer, and Informer on ETTh1, ETTh2, Electricity, and METR-LA. Within each pair, all variants share the same backbone weights and capacity. Run the original forecasting path, adaptive normalization, hard binary masking, uncertainty weighting, and the combined normalizer and uncertainty weighting. [Methods](interventions.py) · [Runner](run_interventions.py)

- **Adaptive normalization.** Compute the first two moments of the observed readings in the most recent 48 steps. Add 12 pseudo-observations with mean zero and second moment one, corresponding to the training-standardized prior. The observed sample count controls shrinkage. Transform the inputs and invert the same transformation on the forecasts.
- **Uncertainty-aware masking.** Fit the expected squared error of forward filling on the training split. For each sensor and age, hold out the interval following an observed anchor and compare the carried anchor with the observed value at the requested age. Shrink sparse per-sensor estimates toward the pooled training estimate with 12 pseudo-observations. Use the training second moment when there is no earlier observation. At inference, multiply the normalized imputed reading by `1 / (1 + expected squared error)`. Direct observations retain weight one. The binary-mask control instead gives imputed readings weight zero in normalized space.
- **Validation and test.** The model receives natural and injected availability masks for the history only. Score clean and shifted validation origins using the existing severity grids, then evaluate all five ablations on the original test origins. Compare the estimated forward-fill errors with validation errors by age bin. On validation, a method is eligible if clean RMSE increases by at most 2% against the frozen baseline. Rank eligible variants by the mean of relative shifted RMSE across the three scenarios, with each scenario and its nonzero severities weighted equally and regime scores pooled over transition windows. Record the chosen variant before test scoring. Test outputs include observed-target MAE/RMSE, paired clean deltas, per-origin sums, and severity curves. The test also checks that the frozen baseline reproduces the original MPS exports.

From the project root, use the same device and run directory across stages. `run` performs validation and test for each model–dataset pair. Use `--dataset` and `--model` to run one pair at a time, or omit them to process all 16 sequentially. For separate stages, replace `run` with `validate` and then `test` using the same selectors. The default full run writes to `D2/runs/interventions-all-mps/<dataset>/<model>/` on MPS and `D2/runs/interventions-all-cpu/<dataset>/<model>/` on CPU. Repeat a command to continue after interruption. Completed splits are reused.

```bash
SensorFault-Bench/.venv/bin/python -u D2/run_interventions.py smoke --device mps
SensorFault-Bench/.venv/bin/python -u D2/run_interventions.py run --device mps --dataset ETTh1 --model GAT
```
