# AI651 D2 handoff

**Last updated** 2026-12-04  
**State** Full fresh D2 baseline training and evaluation are complete for all eight model–dataset pairs on MPS. The saved outputs passed the post-run audit. The full MPS learning-rate rerun is also complete and verified for all eight pairs.

Start with [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) for the course scope and [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) for data contracts, experiment definitions, Mac execution order, and mid-report evidence.

## Mid-project report

- Prepared [report.md](report.md) on 2026-12-04 with the eight clean and maximum-severity baseline comparisons, the separate learning-rate study, and the planned architecture and robustness ablations. Checked the table against the [baseline exports](runs/baseline), pooling regime results across 141 transition windows per model and dataset. A single-spaced A4 proof with 12-point body text occupied four pages.
- Next, use the report for submission and continue with the planned validation ablations against the frozen baselines.

## D2 implementation and checks

- [Runner](run.py), [data and scenarios](protocol.py), [scoring](evaluate.py), and [reports](report.py) are under D2. The [training notebook](notebooks/01_baselines.ipynb) and [evaluation notebook](notebooks/02_robustness.ipynb) wrap the same commands.
- [Data sources](data_sources.json) pins ETTh2 and records both raw checksums. Both CSVs have 17,420 hourly rows. [ETTh1 manifest](runs/preflight/ETTh1-data.json) · [ETTh2 manifest](runs/preflight/ETTh2-data.json)
- All eight model–dataset pairs passed the data, scenario, forward, backward, and optimizer checks. One-epoch CPU smoke runs also verified best-checkpoint reload, the three experiments, and CSV/PNG report generation. [CPU smoke ledger](runs/smoke/run_ledger.csv)
- The user ran the MPS preflight and one-epoch smoke run from the Mac Terminal. Verified all eight completed ledger entries, four scenario types per pair, and four exported figures. [MPS preflight results](runs/preflight/checks.json) · [MPS smoke ledger](runs/smoke-mps/run_ledger.csv)

## Full MPS baseline results and audit

- All eight fresh runs used the full budget, selected the minimum clean validation MSE checkpoint, and stopped after 11–16 epochs under patience 10. Total recorded fit and evaluation time was 25.22 minutes. [Run ledger](runs/baseline/run_ledger.csv) · [Clean baselines](runs/baseline/clean_baselines.csv)
- Verified checkpoint and source hashes, finite training and evaluation metrics, matched scenario inputs and forecast origins across all four models per dataset, and all three studies at every prescribed severity. Audited 10,519 per-origin rows per pair, with 824 clean origins. Recomputed the aggregate, per-lead, per-channel, and regime-response consistency checks from the exported sufficient statistics.
- Reloaded all eight selected checkpoints on CPU and replayed nine clean origins per pair. The largest absolute difference from the saved MPS per-origin MAE was about 1.2e-7. Inspected the four report figures. [ETTh1 severity](runs/baseline/ETTh1-severity.png) · [ETTh2 severity](runs/baseline/ETTh2-severity.png) · [ETTh1 regime](runs/baseline/ETTh1-regime.png) · [ETTh2 regime](runs/baseline/ETTh2-regime.png)
- Regime-response error can rise before the event because a forecast made before the event can still have shifted targets within its 96-hour horizon. Post-change negative RMSE deltas compare error against the smoothed counterfactual targets with error on the original series. Interpret them as lower error in the tested regime.

## Historical ETTh1 benchmark evidence

The four original ETTh1 runs below share the benchmark data configuration signature, evaluation seed 341970080, and 10,000 test windows. The clean MSE values are standardized SensorFault-Bench results. They are preliminary evidence for the mid-report. The planned D2 evaluator will produce paired MAE and RMSE on its own origin list.

| Model | Trainable parameters | Best validation MSE | Clean test MSE | Evidence |
| --- | ---: | ---: | ---: | --- |
| Informer | 52,615 | 0.6312 | 0.9286 | [Run table](../runs/informer-etth1-full-mps-v1-f8f99f5/export-1796041547000/tables/full_results.csv) |
| Autoformer | 53,642 | 0.4072 | 0.5183 | [Run table](../runs/autoformer-etth1-full-mps-v1-f8f99f5/export-1796042201047/tables/full_results.csv) |
| iTransformer | 53,584 | 0.3649 | 0.4572 | [Run table](../runs/itransformer-etth1-full-mps-v1-f8f99f5/export-1796041149304/tables/full_results.csv) |
| GAT | 54,560 | 0.3622 | 0.4600 | [Run table](../runs/gat-etth1-full-mps-v1-f8f99f5/export-1796041733134/tables/full_results.csv) |

Informer diagnostics also finished on MPS. The level-residual variant was selected on clean validation MSE, scored 0.4488 on validation and 0.5678 clean test MSE, and stopped after 76 recorded epochs. The plan uses the original fixed Informer as the primary baseline for both datasets and records this trial as a supplementary ablation. [Validation trials](../runs/informer-diagnosis-etth1-full-mps-v1-f8f99f5/validation_trials.csv) · [Selected run](../runs/informer-diagnosis-etth1-full-mps-v1-f8f99f5/export-1796059090676/tables/full_results.csv)

## Baseline validation and paper comparison

- In the full D2 run, all eight training MSEs fell. Four pairs reached minimum validation MSE at the end of epoch 1 and four improved through epoch 2, 4, or 6. Every run ended with higher validation MSE than its best epoch. All use one capacity-matched configuration with Adam at 0.0005 and dropout 0.1. SensorFault-Bench searched up to 40 configurations per dataset, architecture, and method. Four of its five trained ETTh1 winners use 0.0001. [D2 run ledger](runs/baseline/run_ledger.csv) · [Paper search](../SensorFault-Bench/docs/benchmark_protocol.md#selection) · [Published settings](../SensorFault-Bench/paper_artifact/supplementary_tables/selected_clean_validation_hyperparameters.csv)
- Replayed the four frozen D2 ETTh1 checkpoints on the benchmark-seeded draw of 10,000 windows (3,112 distinct origins). Read window starts from the drift rows in the local PatchTST scenario_samples.csv, sort by sample ID, and add the ETTh1 test start and 96-step lookback to source_sample_idx. Verify the mapping against the per-window clean MSE of the local stock PatchTST checkpoint before reusing it. The replay scores clean inputs only. D2 Informer scored 0.942338, Autoformer 0.516686, iTransformer 0.464801, and GAT 0.458770. The local PatchTST replay reproduced 0.440183. Published scores include PatchTST 0.431263, DLinear 0.437871, ModernTCN 0.461837, and SeasonalNaive 0.633996. The paper's scope has no ETTh2 or these four D2 backbones. [Source window draw](../runs/patchtst-etth1-published_best-mps-v1-f8f99f5/export-1795985885741/tables/scenario_samples.csv) · [Paper results](../SensorFault-Bench/paper_artifact/tables/default_configuration/full_results.csv)
- The earlier ETTh1 Informer diagnostic found a small validation change from lowering the learning rate (0.6312 to 0.6246), while a recent-level residual head at the same lower rate reached 0.4488. This is evidence that forecasting parameterization matters alongside the optimizer. The original baselines remain the fixed comparisons. [Informer validation ablation](../runs/informer-diagnosis-etth1-full-mps-v1-f8f99f5/validation_trials.csv)

- On CPU, reran three epochs per learning rate using D2's full 10,000 training draws, 2,992 validation windows after dropping the partial batch, same seeds and sampled origins, and no test evaluation. Reproduce with open_model, sampled_origins, and epoch_loss from run.py and replace only the Adam learning rate. ETTh2 iTransformer validation MSE at 0.0005 was 0.269789, 0.271501, 0.273012 and at 0.0001 was 0.278387, 0.264088, 0.265744. ETTh1 Autoformer at 0.0005 was 0.400046, 0.423251, 0.440505 and at 0.0001 was 0.421637, 0.400286, 0.398590. These short trials diagnose early training behavior and do not establish the best full-budget configuration.

## Learning-rate rerun

[tune.py](tune.py) uses the original D2 runner and adds equal validation-only pilots at 0.0001 and 0.0005. Each winner resumes from the pilot's model, Adam state, and validation history, then completes the clean and three-shift evaluation. Baseline code and artifacts retain their original hashes. CPU preflight passed all 16 rate–model–dataset combinations. CPU smoke verified eight winners, continuation to epoch 2, and all scenario exports. [Preflight](runs/lr-preflight/checks.json) · [Smoke ledger](runs/lr-smoke/run_ledger.csv) · [Smoke trial selections](runs/lr-smoke/lr_selection.csv)

A separate CPU check on ETTh2 iTransformer used the full training and validation window budgets for five epochs at each rate. It selected 0.0001 (best validation MSE 0.26409 versus 0.26979), continued the same Adam state through epoch six, and completed held-out evaluation. This was a bounded check with a six-epoch cap. A repeated Informer smoke run reused its checkpoints and exports.

## Tuned MPS results and benchmark comparison

- Verified 16 five-epoch pilots and all eight continuations. Each winning learning rate minimizes clean pilot validation MSE, and its Adam state and first five epochs match the continuation. Six pairs selected 0.0001 and two selected 0.0005. Verified all checkpoint/source hashes, 10,519 per-origin records per pair, matching perturbations/origins, metric aggregation, and all four figures. CPU replay of nine clean origins per pair matched saved MPS per-origin MAE within 1.2e-7. [Trial ledger](runs/lr-tuned/lr_selection.csv) · [Run ledger](runs/lr-tuned/run_ledger.csv)
- On the 824 matched D2 clean origins per dataset, tuning improved both MAE and RMSE for ETTh1 Informer and ETTh2 Autoformer. ETTh1 GAT and iTransformer reproduced their original results exactly. The other four tuned runs had worse clean MAE and RMSE despite better validation MSE. [Original results](runs/baseline/clean_baselines.csv) · [Tuned results](runs/lr-tuned/clean_baselines.csv)
- Benchmarked on the same 10,000 ETTh1 draws used in the earlier replay. The published RMSE column is the square root of published clean MSE. Published MAE is unavailable. Local MAE is available from the stock PatchTST checkpoint and the paper's deterministic 24-hour SeasonalNaive rule. Both were replayed on the benchmark windows, and the naïve MSE reproduced the paper value. D2 fault definitions and ETTh2 need their own comparisons. [Matched comparison CSV](runs/lr-tuned/etth1_benchmark_comparison.csv) · [Paper tables](../SensorFault-Bench/paper_artifact/tables/default_configuration/full_results.csv)

## Candidate next experiment

The completed fixed-rate and tuned runs are adequate comparators for a D2 intervention. In the original runs, ETTh1 GAT RMSE increased from 0.6771 clean to 0.895 at a 48-hour outage. ETTh2 GAT's maximum-severity regime transition added about 0.128 RMSE against its matched clean origins. Use GAT as a candidate first backbone on both datasets and Autoformer as an architecture cross-check. The proposed ablation is baseline, adaptive normalization, uncertainty-aware masking, and their combination. Fix checkpoint-selection and fault settings using training and validation data before further test evaluation. This recommendation does not change the accepted baseline protocol. [ETTh1 GAT](runs/baseline/ETTh1/GAT/metrics.csv) · [ETTh2 GAT](runs/baseline/ETTh2/GAT/metrics.csv)

## Next executable work

Use [the clean baseline table](runs/baseline/clean_baselines.csv), the per-model `metrics.csv` tables, and the four figures for the report and the next phase. Keep the frozen baseline results as comparators when testing adaptive normalization and uncertainty-aware masking on the same origins and scenario settings.
