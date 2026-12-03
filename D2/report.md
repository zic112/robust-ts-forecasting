# Robust Time-Series Forecasting Under Sensor Failures and Distribution Shifts

**AI651 Deep Learning for Time, Space, and Graphs · Track D2 · Mid-Project Progress Report · Fall 2026**

## Introduction

Forecasting systems in energy infrastructure rely on histories from multiple sensors. A sensor can drift or stop reporting, while a change in operating conditions can alter the underlying process. Both events make forecasts harder, but they affect different parts of the forecasting problem. A measurement fault corrupts the available history. A regime change can change the future being forecast.

This project asks how forecasting architectures respond to gradual drift in input mean and variance, an abrupt regime change, and contiguous sensor outages [1]. We evaluate four compact models on two electricity transformer datasets and measure how their errors change with severity. This establishes a baseline for testing adaptive normalization and uncertainty-aware sensor masking. A practical goal is to reduce error under faults while preserving clean accuracy.

## Related Work

Reversible Instance Normalization (RevIN) standardizes individual input windows and reverses the transformation on the forecast [2]. Its dependence on local statistics motivates testing what happens when a window contains biased readings or long gaps. APT uses calendar-conditioned prototypes to generate affine transformations, adding time-dependent distribution information to the forecasting pipeline [3].

SensorFault-Bench measures forecasting degradation when the input history is corrupted and the recorded targets are held fixed. Its results show that clean accuracy rankings can differ from fault-time rankings [4]. ShifTS distinguishes temporal shifts from changes in the forecasting relationship [5]. SEER addresses unreliable observations by filtering and replacing low-quality time-series patches [6].

Our study asks how local normalization and uncertainty-aware masking affect the same compact backbones across both measurement faults and synthetic changes in system dynamics. We use paired clean and shifted windows so that changes in forecast error can be attributed to the specified stress condition within this experimental setup.

## Methodology

**Data and training.** ETTh1 and ETTh2 each contain 17,420 hourly observations of seven transformer variables [7]. We use a chronological 60/20/20 split and forecast all seven variables for 96 hours from the previous 96 hours. Each input and target window stays within its split. Global channel means and standard deviations are fitted on the training partition only. The models additionally apply per-window centering and scaling and reverse that transformation on their output.

**Baseline architectures.** The four compact implementations have between 52,615 and 54,560 trainable parameters. Informer uses ProbSparse temporal attention, convolutional distillation, and a one-pass decoder [8]. Autoformer combines moving-average decomposition with lag aggregation [9]. iTransformer uses one token per variable and applies attention across variables [10]. GAT treats each sensor as a node in a fully connected graph with self-loops and uses additive graph attention [11]. All eight primary runs use Adam at a fixed learning rate of 0.0005, batch size 16, MSE loss, and the same sampling and checkpoint-selection rules. Each epoch uses the same 10,000 sampled training windows in shuffled order and scores 2,992 clean validation windows from 3,000 draws. Training has a 200-epoch cap and stops after ten epochs without improvement in clean validation MSE.

**Controlled tests.** We freeze the minimum-validation-MSE checkpoint for each pair. All models see the same forecast origins and perturbations for a given dataset and condition.

1. **Gradual mean and variance drift.** A linear ramp introduces additive bias and multiplicative gain on three fixed sensor channels across the test interval. At severity 1, the ramp ends at a gain of 1.5 and a bias of one training standard deviation. Severity varies from 0 to 1 in increments of 0.25. Targets remain the recorded future.
2. **Abrupt system regime change.** At the 25%, 50%, and 75% points of the test period, separate synthetic trajectories switch to a causal recurrence with a level offset and greater persistence. Both history and future targets come from this trajectory. The sweep uses the same severity grid and tracks errors before, during, and after the transition.
3. **Contiguous sensor outages.** We withhold the last 6, 12, 24, or 48 readings on the same three channels, with zero missing hours as the clean control. The baseline uses causal forward filling and keeps the original targets.

We report MAE and RMSE on train-standardized targets. Clean, drift, and outage evaluations use 824 origins per dataset. The regime transition comparison pools 141 windows across three change points and computes changes against clean forecasts at those same origins.

## Preliminary Results

**Table 1. Standardized MAE / RMSE for the original fixed-rate baselines.** The three shifted columns show the strongest tested settings. Regime results cover transition windows.

| Dataset | Model | Clean | Max drift | Max regime change | 48 h outage |
|---|---|---:|---:|---:|---:|
| ETTh1 | Informer | 0.705 / 0.968 | 0.743 / 1.016 | 0.764 / 0.973 | 0.741 / 1.043 |
| ETTh1 | Autoformer | 0.501 / 0.720 | 0.562 / 0.785 | 0.651 / 0.830 | 0.577 / 0.833 |
| ETTh1 | iTransformer | 0.463 / 0.681 | 0.544 / 0.773 | 0.565 / 0.750 | 0.593 / 0.891 |
| ETTh1 | GAT | 0.462 / 0.677 | 0.534 / 0.760 | 0.584 / 0.758 | 0.592 / 0.895 |
| ETTh2 | Informer | 0.361 / 0.523 | 0.420 / 0.616 | 0.531 / 0.689 | 0.401 / 0.582 |
| ETTh2 | Autoformer | 0.368 / 0.543 | 0.412 / 0.611 | 0.610 / 0.773 | 0.398 / 0.586 |
| ETTh2 | iTransformer | 0.323 / 0.478 | 0.378 / 0.564 | 0.493 / 0.644 | 0.383 / 0.568 |
| ETTh2 | GAT | 0.325 / 0.479 | 0.380 / 0.564 | 0.494 / 0.644 | 0.381 / 0.565 |

GAT had the lowest clean RMSE on ETTh1, but a 48-hour outage increased its RMSE by 0.218. Autoformer had the lowest RMSE under that outage. On ETTh2, the strongest regime transition increased matched RMSE for all four models, with increases of 0.112–0.183. The results show that model ranking depends on the fault and dataset. [Baseline tables and severity curves](runs/baseline)

In a separate learning-rate study, we ran equal five-epoch pilots at 0.0001 and 0.0005 and continued each pair's validation winner. Tuning improved both clean test metrics in two pairs, worsened both in four, and yielded identical results in two. The largest gain was ETTh2 Autoformer, whose RMSE fell from 0.543 to 0.507. The original fixed-rate runs remain the primary reference for the robustness experiments. [Learning-rate selections](runs/lr-tuned/lr_selection.csv) · [Tuned clean results](runs/lr-tuned/clean_baselines.csv)

## Current Progress and Challenges

We validated both datasets, implemented and trained the four backbones, and completed all eight primary baseline evaluations on Apple MPS. We checked checkpoint selection, reproduced the aggregate metrics from per-origin errors, and verified that the four models shared the same test windows and perturbations on each dataset. The training code, configurations, checkpoints, and result tables are available locally.

Training MSE fell in all eight runs. Four runs reached their best validation score in the first epoch, and the others reached it by epoch six. Training stopped after 11–16 epochs, and evaluation used the best validation checkpoint. This divergence is consistent with early overfitting to the training period, and the chronological split may also contribute. The learning-rate study shows that better validation scores can yield mixed test results. Current limitations include two related datasets, overlapping windows, and synthetic faults and regime changes. The baseline runs currently cover one seed.

## Future Work

We will run controlled experiments and ablations that tune architecture components, including hidden width, depth, attention settings, and forecast heads. We will vary one factor at a time, record parameter counts and training time, and keep the data split and evaluation windows fixed. We will select configurations using clean and shifted validation errors before evaluating them on the held-out test scenarios. A separate optimizer ablation will test whether learning-rate decay improves the validation trajectory.

We will also compare the original baseline, adaptive normalization, uncertainty-aware masking, and their combination on a common backbone. One candidate normalizer estimates statistics from observed readings and falls back toward training statistics when few readings are available. We will test which changes reduce MAE and RMSE across severities, check the effect on clean accuracy, and repeat promising configurations across additional seeds and a second backbone.

## References

[1] AI651 teaching staff. *Project Ideas*, Track D, Idea 2, “What makes a forecaster robust?” Fall 2026. [Course brief](../AI651_Project_Ideas.pdf#page=9)

[2] Kim, T., Kim, J., Tae, Y., Park, C., Choi, J.-H., and Choo, J. “Reversible Instance Normalization for Accurate Time-Series Forecasting Against Distribution Shift.” ICLR, 2022. [Paper](https://openreview.net/pdf?id=cGDAkQo1C0p)

[3] Li, Y., Shao, Z., Yu, C., Fu, Y., Sun, T., Xu, Y., and Wang, F. “APT: Affine Prototype-Timestamp for Time Series Forecasting Under Distribution Shift.” AAAI, 2026. [DOI](https://doi.org/10.1609/aaai.v40i18.38542)

[4] Windmann, A., Wittenberg, P., Manca, G., Dix, M., Brandt, J. U., and Niggemann, O. “Benchmarking Sensor-Fault Robustness in Forecasting.” NeurIPS, Evaluations & Datasets, 2026. [Paper](https://arxiv.org/abs/2605.10822)

[5] Zhao, Z., Liu, H., and Prakash, B. A. “Tackling Time-Series Forecasting Generalization via Mitigating Concept Drift.” ICLR, 2026. [Proceedings](https://proceedings.iclr.cc/paper_files/paper/2026/hash/96d328a1f6d8396d8c8a62f2beee252a-Abstract-Conference.html)

[6] Qiu, X., Liu, X., Shen, T., Wu, X., Cheng, H., Yang, B., and Hu, J. “SEER: Transformer-based Robust Time Series Forecasting via Automated Patch Enhancement and Replacement.” ICML, 2026. [Proceedings](https://proceedings.mlr.press/v306/qiu26n.html)

[7] Zhou, H., et al. *Electricity Transformer Temperature Dataset*. [Official dataset repository](https://github.com/zhouhaoyi/ETDataset/tree/main/ETT-small)

[8] Zhou, H., Zhang, S., Peng, J., Zhang, S., Li, J., Xiong, H., and Zhang, W. “Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting.” AAAI, 2021. [Paper](https://arxiv.org/abs/2012.07436)

[9] Wu, H., Xu, J., Wang, J., and Long, M. “Autoformer: Decomposition Transformers with Auto-Correlation for Long-Term Series Forecasting.” NeurIPS, 2021. [Proceedings](https://proceedings.neurips.cc/paper/2021/hash/bcc0d400288793e8bdcd7c19a8ac0c2b-Abstract.html)

[10] Liu, Y., Hu, T., Zhang, H., Wu, H., Wang, S., Ma, L., and Long, M. “iTransformer: Inverted Transformers Are Effective for Time Series Forecasting.” ICLR, 2024. [Proceedings](https://proceedings.iclr.cc/paper_files/paper/2024/hash/2ea18fdc667e0ef2ad82b2b4d65147ad-Abstract-Conference.html)

[11] Veličković, P., Cucurull, G., Casanova, A., Romero, A., Liò, P., and Bengio, Y. “Graph Attention Networks.” ICLR, 2018. [Paper](https://arxiv.org/abs/1710.10903)
