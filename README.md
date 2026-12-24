# Robust time series forecasting under sensor failures and distribution shifts

**AI651 · Deep Learning for Time, Space, and Graphs · Project D2 · LUMS**

Amna Fiaz · Muhammad Zaid Iftikhar · Itrat Fatima

What happens when a sensor freezes halfway through a forecast window? We tested eight forecasting architectures on four datasets to find out when recent observations, information from other sensors, and simulated outages improve predictions.

**The clearest result was that training with missing readings helped.** Across 31 matched model–dataset pairs, simulated outages reduced outage RMSE by **5.71%** on average and improved 29 pairs. Adaptive normalization helped with gradual drift, but a long outage could leave it with no recent readings.

[Original experiments](D2/RESULTS.md) · [All 32 baselines](D2/final_report/combined_baselines.csv) · [Benchmark protocol](D2/sensorfault/README.md) · [Quick start](#quick-start)

![Outage results across the original and compact forecasting architectures](D2/final_report/figures/matched_all_outage.png)

## Study design

Each model uses **96 past steps to predict the next 96** for every channel. We split each series chronologically into 60% training, 20% validation and 20% testing. Windows stay inside their split. We estimate channel statistics on training data only.

| Dataset | Signal | Rows | Channels | Sampling interval |
|---|---|---:|---:|---|
| ETTh1 | Transformer measurements | 17,420 | 7 | 1 hour |
| ETTh2 | Transformer measurements | 17,420 | 7 | 1 hour |
| Electricity | Customer power demand | 26,304 | 321 | 1 hour |
| METR-LA | Traffic speed | 34,272 | 207 | 5 minutes |

For METR-LA, we forward-fill missing inputs within each split and exclude missing targets from scoring. [Dataset sources and SHA-256 checksums](D2/data_sources.json) document the exact files.

| Controlled test | What changes | What we measure |
|---|---|---|
| Slow drift | Gradually shift the level and spread of selected input channels | Error against the original future |
| Sudden regime change | Shift and smooth the underlying series, including future values | Error around the transition |
| Sensor outage | Repeat the last available reading for 6, 12, 24 or 48 steps | Error as the gap grows |

We report MAE and RMSE on standardized values. Each intervention uses the same forecast times and fault settings as its baseline. We average percentage changes over nonzero severities within a pair, then give each pair equal weight. Electricity has only a baseline for Patch-Linear, leaving 31 complete comparisons.

## Models and interventions

The models have roughly **52,600–54,600 parameters** each. Similar parameter counts still allow large differences in inference time.

| Model family | How it uses the history |
|---|---|
| Informer and Autoformer | Model timestamps with sparse attention or decomposition and lag correlation |
| iTransformer and GAT | Represent each sensor as a token or graph node and exchange information across sensors |
| Factorized Linear and Trend-Graph | Separate trend and residual, then add a low-rank or graph correction |
| Patch-Linear and Patch-Graph | Learn from overlapping 16-step patches and add a linear or graph correction |

We trained with Adam, learning rate 0.0005, batch size 16, dropout 0.1 and MSE loss. We selected the checkpoint with the lowest clean validation loss, with patience 10 and a 200-epoch cap.

- **Baseline** uses all 96 readings for reversible window normalization, including forward fills.
- **Adaptive normalization** uses observed readings in the latest 48 steps. With *n* valid readings, the recent estimate receives weight *n / (n + 12)*. The remaining weight goes to training statistics.
- **Outage training** simulates a trailing gap on about 43% of sensors in half the training windows on average. Targets stay clean. The forecaster receives no extra mask channel.
- **Masking experiments** compare ignoring filled readings with weighting them by estimated fill error. Both require knowing which readings are missing.

### Why the window length mattered

A 48-step outage can empty the entire adaptive window. In a separate [16-pair test](fallback-study-mps/pairs.csv), adaptive RMSE averaged **31.0% above baseline** at that gap length. Using older observed readings when the recent window was empty reduced the excess to **9.5%**. The fallback helped 11 pairs relative to adaptive alone, but beat the baseline in only six.

## SensorFault-Bench comparison

We replayed 10,000 sampled ETTh1 windows under eight faults using [Windmann et al., *Benchmarking Sensor-Fault Robustness in Forecasting* (2026)](https://arxiv.org/abs/2605.10822). Models received corrupted inputs without fault flags. The benchmark uses **MSE**. Mean and worst refer to the average and maximum of the eight fault-specific MSEs. Lower is better.

| Selected configuration | Clean | Mean fault | Worst fault |
|---|---:|---:|---:|
| PatchTST, published | 0.4313 | 0.5014 | 0.5659 |
| DLinear, published | 0.4379 | 0.4900 | 0.5477 |
| Patch-Graph, baseline | 0.4364 | 0.5050 | 0.5670 |
| Patch-Graph, outage training | 0.4305 | 0.4960 | 0.5557 |
| Patch-Graph, adaptive | 0.4229 | 0.4827 | **0.5406** |
| Patch-Graph, adaptive + outage training¹ | **0.4221** | **0.4822** | 0.5421 |

Base Patch-Graph beat PatchTST on three faults. Combined training raised that to eight, with **3.8% lower mean fault MSE** than published PatchTST. Adaptive alone retained a small advantage on the worst fault, a stuck sensor.

¹ The combined run and trained-mask comparisons are follow-up experiments. Their scripts and outputs are still local. The repository includes the [published and original model scores](D2/sensorfault/scores.csv) and [compact model scores](matched-m4-mps/scores.csv) for the earlier runs.

The follow-up covered 13 complete model–dataset pairs. Combined training reduced controlled outage RMSE by 7.68% on average. Training with a binary mask reduced it by 7.74% and uncertainty weighting by 7.57%. These are single-seed results on simulated faults. Small differences need repeated trials, and the published models used their own training procedures.

## Quick start

Use macOS or Linux with Git, curl and [uv](https://docs.astral.sh/uv/). Run the following commands from a fresh checkout. The benchmark code and raw datasets are separate downloads.

```bash
git clone https://github.com/zic112/robust-ts-forecasting.git
cd robust-ts-forecasting
git clone https://github.com/awindmann/SensorFault-Bench.git
git -C SensorFault-Bench checkout f8f99f57d98e0f4780003a3c5512370e185b2aa6
(cd SensorFault-Bench && uv sync --locked --python 3.12)
source SensorFault-Bench/.venv/bin/activate
uv pip install matplotlib

mkdir -p data
curl -fL https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv -o data/ETTh1.csv
python D2/run.py smoke --device cpu --dataset ETTh1 --model GAT --run-dir local-runs/smoke
```

The smoke test checks the forward pass, gradients and optimizer, runs a short training and evaluation cycle, and writes a report. A single selected pair is expected. Smoke scores are only for checking the setup.

### Run the full baseline study

Download the remaining files. Keep the Electricity archive zipped. The runner checks file hashes before training.

```bash
curl -fL https://raw.githubusercontent.com/zhouhaoyi/ETDataset/1d16c8f4f943005d613b5bc962e9eeb06058cf07/ETT-small/ETTh2.csv -o data/ETTh2.csv
curl -fL 'https://zenodo.org/records/4656140/files/electricity_hourly_dataset.zip?download=1' -o data/electricity_hourly_dataset.zip
curl -fL 'https://zenodo.org/records/5146275/files/METR-LA.csv?download=1' -o data/METR-LA.csv

datasets=(--dataset ETTh1 --dataset ETTh2 --dataset Electricity --dataset METR-LA)
python D2/run.py preflight --device auto "${datasets[@]}" --run-dir local-runs/preflight
python -u D2/run.py run --device auto "${datasets[@]}" --run-dir local-runs/baseline
```

These Bash or Zsh commands run the four original architectures. Use `--device mps` for Apple Silicon or `--device cpu` to select CPU explicitly. The separate [compact model runner](D2/matched.py) groups Factorized Linear and Patch-Graph under `m4`, and Trend-Graph and Patch-Linear under `m5`. Those names select model groups. Check output paths before rerunning archived experiments.

## Where to look next

| File or directory | Purpose |
|---|---|
| [D2/protocol.py](D2/protocol.py) and [D2/evaluate.py](D2/evaluate.py) | Data splits, faults and paired evaluation |
| [d2_forecasters.py](d2_forecasters.py) and [D2/matched.py](D2/matched.py) | Model implementations |
| [D2/training_arms.py](D2/training_arms.py) and [D2/interventions.py](D2/interventions.py) | Augmentation, normalization and masking |
| [D2/final_report/figures](D2/final_report/figures) | Plots, comparison data and timing measurements |
| [D2/sensorfault](D2/sensorfault) | Replay instructions, sample indices and reference scores |
| [D2/RESULTS.md](D2/RESULTS.md) | Detailed results for the original four models |
