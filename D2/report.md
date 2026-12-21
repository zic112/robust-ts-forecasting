# Robust Time-Series Forecasting Under Sensor Failures and Distribution Shifts

**AI651 Deep Learning for Time, Space, and Graphs · Track D2 · Mid-Project Progress Report · Fall 2026**

## Introduction

Forecasting systems in energy and transportation rely on histories from multiple sensors. A sensor can drift or stop reporting, while a change in operating conditions can alter the underlying process. Both events make forecasts harder, but they affect different parts of the forecasting problem. A measurement fault corrupts the available history. A regime change can change the future being forecast.

This project asks how forecasting architectures respond to gradual drift in input mean and variance, an abrupt regime change, and contiguous sensor outages [1]. We evaluate four compact models on transformer temperatures, electricity demand, and traffic speeds, and measure how their errors change with severity. This establishes a baseline for testing adaptive normalization and uncertainty-aware sensor masking. A practical goal is to reduce error under faults while preserving clean accuracy.

## Related Work

Reversible Instance Normalization (RevIN) standardizes individual input windows and reverses the transformation on the forecast [2]. Its dependence on local statistics motivates testing what happens when a window contains biased readings or long gaps. APT uses calendar-conditioned prototypes to generate affine transformations, adding time-dependent distribution information to the forecasting pipeline [3].

SensorFault-Bench measures forecasting degradation when the input history is corrupted and the recorded targets are held fixed. Its results show that clean accuracy rankings can differ from fault-time rankings [4]. ShifTS distinguishes temporal shifts from changes in the forecasting relationship [5]. SEER addresses unreliable observations by filtering and replacing low-quality time-series patches [6].

Our study asks how local normalization and uncertainty-aware masking affect the same compact backbones across both measurement faults and synthetic changes in system dynamics. We use paired clean and shifted windows so that changes in forecast error can be attributed to the specified stress condition within this experimental setup.

## Methodology

**Data and preprocessing.** ETTh1 and ETTh2 each have 17,420 hourly observations of seven transformer variables [7]. Electricity has 26,304 hourly observations across 321 clients [8]. METR-LA has 34,272 five-minute observations across 207 traffic sensors [9, 10]. We forecast the next 96 steps for all channels from the preceding 96 steps, equivalent to 96 hours for the hourly datasets and 8 hours for METR-LA. Each input and target window stays within one partition of a chronological 60/20/20 split. We fit channel means and standard deviations on training observations only. About 8.1% of METR-LA readings are missing. We forward-fill missing inputs within each split, using the fitted training mean before the first observation, and exclude missing targets from loss and scoring.

**Baseline architectures and training.** Informer uses ProbSparse temporal attention and convolutional distillation [11]. Autoformer combines moving-average decomposition with lag aggregation [12]. iTransformer applies attention across variable tokens [13], and GAT applies additive attention on a fully connected sensor graph with self-loops [14]. All models normalize each input window and reverse that transformation on the forecast. We adjust Informer and Autoformer widths for the two wider datasets to keep models between 52,615 and 54,560 trainable parameters across all runs. Each run uses Adam at 0.0005, batch size 16, and MSE loss. Each epoch shuffles the same 10,000 sampled training windows and evaluates 2,992 clean validation windows. Training has a 200-epoch cap and patience 10, and we freeze the checkpoint with minimum validation MSE.

**Controlled tests.** Models share forecast origins and perturbations within each dataset and condition.

1. **Gradual mean and variance drift.** A linear ramp introduces additive bias and multiplicative gain on a fixed panel covering about three-sevenths of each dataset's channels across the test interval. At severity 1, the ramp ends at a gain of 1.5 and a bias of one training standard deviation. Severity varies from 0 to 1 in increments of 0.25. Targets remain the recorded future.
2. **Abrupt system regime change.** At the 25%, 50%, and 75% points of the test period, separate synthetic trajectories switch to a causal recurrence with a level offset and greater persistence. Both history and future targets come from this trajectory. The sweep uses the same severity grid and tracks errors before, during, and after the transition.
3. **Contiguous sensor outages.** We withhold the last 6, 12, 24, or 48 readings on the same panel. Zero withheld readings gives the clean control. We forward-fill the imposed gaps and retain the original targets.

We report MAE and RMSE on training-standardized targets. Clean, drift, and outage evaluations use 824 forecast origins on each ETTh dataset, 1,268 on Electricity, and 1,666 on METR-LA. For each pair, we pool scored targets from 141 transition windows across three events and use the same origins for the clean comparison.

## Preliminary Results

**Table 1. Standardized MAE / RMSE for all 16 fixed-rate baselines.** Shifted columns show maximum severity. Regime scores cover transition windows. The longest outage is 48 hours for the hourly datasets and 4 hours for METR-LA.

| Dataset | Model | Clean | Drift | Regime | Outage |
|---|---|---:|---:|---:|---:|
| ETTh1 | Informer | 0.705 / 0.968 | 0.743 / 1.016 | 0.764 / 0.973 | 0.741 / 1.043 |
| ETTh1 | Autoformer | 0.501 / 0.720 | 0.562 / 0.785 | 0.651 / 0.830 | 0.577 / 0.833 |
| ETTh1 | iTransformer | 0.463 / 0.681 | 0.544 / 0.773 | 0.565 / 0.750 | 0.593 / 0.891 |
| ETTh1 | GAT | 0.462 / 0.677 | 0.534 / 0.760 | 0.584 / 0.758 | 0.592 / 0.895 |
| ETTh2 | Informer | 0.361 / 0.523 | 0.420 / 0.616 | 0.531 / 0.689 | 0.401 / 0.582 |
| ETTh2 | Autoformer | 0.368 / 0.543 | 0.412 / 0.611 | 0.610 / 0.773 | 0.398 / 0.586 |
| ETTh2 | iTransformer | 0.323 / 0.478 | 0.378 / 0.564 | 0.493 / 0.644 | 0.383 / 0.568 |
| ETTh2 | GAT | 0.325 / 0.479 | 0.380 / 0.564 | 0.494 / 0.644 | 0.381 / 0.565 |
| Electricity | Informer | 0.296 / 0.446 | 0.433 / 0.627 | 0.505 / 0.660 | 0.412 / 0.582 |
| Electricity | Autoformer | 0.309 / 0.460 | 0.426 / 0.613 | 0.530 / 0.677 | 0.494 / 0.678 |
| Electricity | iTransformer | 0.257 / 0.407 | 0.389 / 0.576 | 0.443 / 0.603 | 0.386 / 0.594 |
| Electricity | GAT | 0.252 / 0.404 | 0.383 / 0.571 | 0.436 / 0.597 | 0.392 / 0.610 |
| METR-LA | Informer | 0.582 / 0.964 | 0.715 / 1.093 | 0.627 / 0.883 | 0.677 / 1.082 |
| METR-LA | Autoformer | 0.715 / 1.103 | 0.817 / 1.212 | 0.726 / 0.968 | 0.776 / 1.189 |
| METR-LA | iTransformer | 0.615 / 1.016 | 0.728 / 1.128 | 0.565 / 0.848 | 0.714 / 1.147 |
| METR-LA | GAT | 0.613 / 1.015 | 0.729 / 1.129 | 0.549 / 0.827 | 0.717 / 1.144 |

On ETTh1, GAT had the lowest clean RMSE, and Autoformer had the lowest outage RMSE. On ETTh2, maximum regime severity raised matched transition RMSE for all four models by 0.112–0.183. [ETTh1 and ETTh2 baseline exports](runs/baseline)

Electricity GAT led on clean inputs, drift, and the regime transition. At the longest outage, iTransformer had the lowest MAE and Informer had the lowest RMSE. On METR-LA, Informer led on clean inputs, drift, and outage, while GAT had the lowest transition errors. [Electricity and METR-LA baseline exports](runs/baseline-extended)

![Line charts of the change in RMSE with outage duration for the four models on Electricity and METR-LA.](report_figures/outage.png)

**Figure 1. Outage sensitivity on Electricity and METR-LA.** Each line shows the increase in standardized RMSE relative to clean inputs. On Electricity, GAT and iTransformer already show substantial degradation at a six-hour outage.

![Line charts of the change in RMSE by forecast origin relative to a regime change, pooled across three events on each dataset.](report_figures/regime.png)

**Figure 2. Forecast error around a maximum-severity regime change.** At each offset, RMSE pools scored targets across three events before subtracting matched clean RMSE. Errors can rise before time zero because the forecast horizon already overlaps the new regime. Negative RMSE changes indicate lower error on the smoothed synthetic targets.

In a separate study on ETTh1 and ETTh2, we ran equal five-epoch pilots at 0.0001 and 0.0005 and continued each pair's validation winner. Tuning improved both clean test metrics in two pairs, worsened both in four, and yielded identical results in two. The largest gain was ETTh2 Autoformer, whose RMSE fell from 0.543 to 0.507. The original fixed-rate runs remain the primary reference for the robustness experiments. [Learning-rate selections](runs/lr-tuned/lr_selection.csv) · [Tuned clean results](runs/lr-tuned/clean_baselines.csv)

## Current Progress and Challenges

We completed all 16 fixed-rate training and evaluation runs on Apple MPS. We verified checkpoint selection and forecast window alignment, confirmed matched perturbations and observed-target counts, and reproduced aggregate metrics from per-origin errors.

The ETTh runs stopped after 11–16 epochs, with four reaching their best validation score in the first epoch. Electricity and METR-LA stopped after 15–82 epochs. A single seed and overlapping windows limit conclusions from small ranking differences. Faults and regime changes are synthetic, and the physical forecast and outage durations differ across sampling rates. We interpret rankings within each dataset.

## Future Work

We will test whether adaptive normalization reduces error as input statistics shift, and whether uncertainty-aware masking reduces error as sensor gaps grow. Our proposed normalizer extends RevIN [2] by estimating each sensor's center and scale from recent observed readings. It shrinks those estimates toward training statistics when recent observations are sparse. We will compare it with the full-window baseline and test how the adaptation rate trades off gradual-drift robustness against recovery after an abrupt regime change.

For masking, we will simulate contiguous gaps in training histories and estimate the expected squared forward-fill error by sensor and time since the last observation. At forecast time, we will retain the binary observation mask and downweight imputed readings with higher expected error. Both methods use only the available history at forecast time. On validation gaps with known values, we will compare uncertainty estimates with mean squared imputation errors grouped by gap duration.

We will start with GAT on Electricity and METR-LA. We will compare the baseline, normalization alone, masking alone, and their combination, with a binary-mask-only control to isolate the value of uncertainty weighting. We will choose settings on validation and compare paired MAE and RMSE across severities, recovery after regime changes, and clean accuracy against a tolerance set before test evaluation. We will repeat promising variants with additional seeds and iTransformer, then vary attention width or the forecast head one factor at a time to test sensitivity to architectural choices.

## References

[1] AI651 teaching staff. *Project Ideas*, Track D, Idea 2, “What makes a forecaster robust?” Fall 2026. [Course brief](../AI651_Project_Ideas.pdf#page=9)

[2] Kim, T., Kim, J., Tae, Y., Park, C., Choi, J.-H., and Choo, J. “Reversible Instance Normalization for Accurate Time-Series Forecasting Against Distribution Shift.” ICLR, 2022. [Paper](https://openreview.net/pdf?id=cGDAkQo1C0p)

[3] Li, Y., Shao, Z., Yu, C., Fu, Y., Sun, T., Xu, Y., and Wang, F. “APT: Affine Prototype-Timestamp for Time Series Forecasting Under Distribution Shift.” AAAI, 2026. [DOI](https://doi.org/10.1609/aaai.v40i18.38542)

[4] Windmann, A., Wittenberg, P., Manca, G., Dix, M., Brandt, J. U., and Niggemann, O. “Benchmarking Sensor-Fault Robustness in Forecasting.” NeurIPS, Evaluations & Datasets, 2026. [Paper](https://arxiv.org/abs/2605.10822)

[5] Zhao, Z., Liu, H., and Prakash, B. A. “Tackling Time-Series Forecasting Generalization via Mitigating Concept Drift.” ICLR, 2026. [Proceedings](https://proceedings.iclr.cc/paper_files/paper/2026/hash/96d328a1f6d8396d8c8a62f2beee252a-Abstract-Conference.html)

[6] Qiu, X., Liu, X., Shen, T., Wu, X., Cheng, H., Yang, B., and Hu, J. “SEER: Transformer-based Robust Time Series Forecasting via Automated Patch Enhancement and Replacement.” ICML, 2026. [Proceedings](https://proceedings.mlr.press/v306/qiu26n.html)

[7] Zhou, H., et al. *Electricity Transformer Temperature Dataset*. [Official dataset repository](https://github.com/zhouhaoyi/ETDataset/tree/main/ETT-small)

[8] Godahewa, R., Bergmeir, C., Webb, G., Hyndman, R., and Montero-Manso, P. *Electricity Hourly Dataset*, version 3. Zenodo, 2020. [Dataset](https://doi.org/10.5281/zenodo.4656140)

[9] Li, Y., Yu, R., Shahabi, C., and Liu, Y. “Diffusion Convolutional Recurrent Neural Network: Data-Driven Traffic Forecasting.” ICLR, 2018. [Paper](https://arxiv.org/abs/1707.01926)

[10] Kwak, S. *PEMS-BAY and METR-LA in CSV*, version 5. Zenodo, 2020. [Dataset](https://doi.org/10.5281/zenodo.5146275)

[11] Zhou, H., Zhang, S., Peng, J., Zhang, S., Li, J., Xiong, H., and Zhang, W. “Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting.” AAAI, 2021. [Paper](https://arxiv.org/abs/2012.07436)

[12] Wu, H., Xu, J., Wang, J., and Long, M. “Autoformer: Decomposition Transformers with Auto-Correlation for Long-Term Series Forecasting.” NeurIPS, 2021. [Proceedings](https://proceedings.neurips.cc/paper/2021/hash/bcc0d400288793e8bdcd7c19a8ac0c2b-Abstract.html)

[13] Liu, Y., Hu, T., Zhang, H., Wu, H., Wang, S., Ma, L., and Long, M. “iTransformer: Inverted Transformers Are Effective for Time Series Forecasting.” ICLR, 2024. [Proceedings](https://proceedings.iclr.cc/paper_files/paper/2024/hash/2ea18fdc667e0ef2ad82b2b4d65147ad-Abstract-Conference.html)

[14] Veličković, P., Cucurull, G., Casanova, A., Romero, A., Liò, P., and Bengio, Y. “Graph Attention Networks.” ICLR, 2018. [Paper](https://arxiv.org/abs/1710.10903)
