# D2 reviewer experiments · 22 December 2026

Training on simulated outages reduced outage RMSE by **5.69%** and MAE by **6.10%** across 16 paired comparisons. Average clean RMSE fell 0.27%, a small difference. The two exceptions on outages were Autoformer on ETTh1 (+0.41%) and ETTh2 (+1.82%). Electricity accounted for much of the benefit. Excluding it leaves a 2.37% mean improvement across the other 12 pairs.

## Independent changes from the clean baseline

| Test | Adaptive MAE | Adaptive RMSE | Outage training MAE | Outage training RMSE |
|---|---:|---:|---:|---:|
| Clean | +3.88% | +1.25% | −0.36% | −0.27% |
| Drift | +1.24% | −0.58% | −0.24% | −0.20% |
| Regime transition | +2.24% | −0.42% | −0.62% | −0.64% |
| Outages | +15.70% | +10.05% | −6.10% | −5.69% |

Each entry averages percentage changes against the original model at the same severity. Negative means lower error. Each pair has equal weight after averaging nonzero levels. Transition scores pool observed targets across three events. The 512 rows include zero severity checks. The time windows overlap.

## Where outage training helped

Mean outage RMSE change by model and dataset, in percent.

| Dataset | iTransformer | GAT | Autoformer | Informer |
|---|---:|---:|---:|---:|
| ETTh1 | −9.26 | −6.75 | +0.41 | −2.39 |
| ETTh2 | −2.22 | −1.21 | +1.82 | −0.96 |
| Electricity | −23.94 | −22.45 | −10.88 | −5.27 |
| METR-LA | −2.04 | −2.06 | −0.10 | −3.71 |

| Missing steps | Adaptive RMSE | Outage training RMSE |
|---:|---:|---:|
| 6 | +0.76% | −3.46% |
| 12 | +1.25% | −5.68% |
| 24 | +7.18% | −5.41% |
| 48 | +31.02% | −8.20% |

At 48 missing steps an affected sensor has no observations in the adaptive estimator's entire recent window. Its center and scale revert to the standardized prior. This is a plausible explanation for the jump, though the experiment does not isolate that mechanism. Adaptive outage RMSE improved on ETTh1 (−2.83%) and METR-LA (−2.94%) and deteriorated on ETTh2 (+26.26%) and Electricity (+19.72%). Small shift RMSE gains coexist with worse MAE. There is no consistent distribution shift winner.

The earlier frozen adaptive intervention raised clean RMSE 14.33%. Training with the estimator reduced that penalty to 1.25%. The earlier uncertainty study remains separate. Binary masking beat empirical uncertainty weighting on mean 48-step RMSE. No interaction between the two retrained changes was tested.

## Evidence and limits

The returned set includes nine transferred adaptive fits and 23 subsequent fits. Keep it separate from the parallel local run. All three arms use matched hyperparameters and clean validation. One seed, synthetic failures, a fixed evaluation panel and matched training outage lengths limit generalization. These are descriptive results. The next priority is the final report and presentation.

Run `SensorFault-Bench/.venv/bin/python D2/audit_return.py D2/runs/m4-reviewed` from the repository root with the benchmark dependency present. The audit rebuilds and checks [paired scores](runs/m4-reviewed/comparison/paired.csv), checkpoint hashes, matched origins, training configurations and best validation epochs. See [protocol](PROJECT_CONTEXT.md) and [summary](runs/m4-reviewed/comparison/summary.md).

![Paired error changes](runs/m4-reviewed/comparison/curves.png)
