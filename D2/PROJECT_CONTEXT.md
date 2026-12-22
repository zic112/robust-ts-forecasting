# AI651 D2 project context

**Course** AI651 Deep Learning for Time, Space, and Graphs, Fall 2026  
**Topic** Track D, idea 2, “What makes a forecaster robust?”  
**Scope set by the user on December 4, 2026** Informer, Autoformer, iTransformer, and GAT on ETTh1, ETTh2, Electricity, and METR-LA. Run locally on the Apple M5 MacBook Air with 16 GB unified memory.

D2 asks which forecasting design choices help under gradual changes in mean and variance, an abrupt regime change, and contiguous sensor outages. The course calls for MAE and RMSE across severities and asks the full project to propose or evaluate adaptive normalization alongside uncertainty-aware sensor masking. This phase establishes clean-trained baselines and measures their failure modes. The [implementation plan](IMPLEMENTATION_PLAN.md) defines the protocol implemented by the [local runner](run.py). [Course brief, p. 9](../AI651_Project_Ideas.pdf#page=9)

The December 4 priority is evidence for the mid-project report covering data preparation, baseline implementation, preliminary results, and remaining work. The course sheet lists November 30 as the original update deadline, December 22 for the final report and code, and December 25–26 for the viva. [Course timeline, p. 12](../AI651_Project_Ideas.pdf#page=12)

## How to use the existing work

- The user directed fresh training for all eight model–dataset pairs. Reuse the four compact model implementations and their fixed configurations. Earlier ETTh1 and PatchTST runs supply historical evidence. [Model code](../d2_forecasters.py) · [Benchmark launcher](../d2_benchmark.py)
- SensorFault-Bench provides a reference for paired clean/fault evaluation, training, and checkpoint handling. Its default drift operator adds a constant input bias, and its outage operator forward-fills a synchronized gap. Its benchmark perturbs input histories while preserving targets, so D2 needs a coherent synthetic data-generating change for the regime study. [Local benchmark paper](../Reference_Papers/Benchmark_sensorfault.pdf) · [Benchmark protocol](../SensorFault-Bench/docs/benchmark_protocol.md)
- APT motivates testing whether observable calendar structure helps recover information suppressed by instance normalization. The baseline phase does not require APT replication. Keep true observation masks and corruption metadata in the evaluator so later methods can declare what they receive. [APT](../APT.pdf) · [Literature review](../LITERATURE_REVIEW.md)
- The submitted proposal records an earlier scope and is historical reference. [Submitted proposal](../Robust_Forecasting_Proposal.docx)

A separate learning-rate follow-up uses clean validation to choose between 0.0001 and 0.0005 for each model–dataset pair, with equal five-epoch pilots and identical model size, data, and seeds. The user requested this after the validation curves and short learning-rate checks showed that the fixed rate can be too aggressive. The original MPS baselines remain the fixed-configuration reference. [Learning-rate runner](tune.py) · [Diagnostic evidence](HANDOFF.md#baseline-validation-and-paper-comparison)

Electricity and METR-LA extend the original baseline to higher-dimensional load and traffic forecasting. The extension uses all channels at native cadence, the original 96-step protocol, and the same four architecture families. Electricity uses the Monash 321-client hourly release. METR-LA uses the DCRNN speeds through a versioned CSV mirror and excludes naturally missing targets from the loss and metrics. Informer and Autoformer use dataset-specific widths to retain comparable parameter counts. The extended runs are compared within each dataset because one sample is an hour in Electricity and five minutes in METR-LA. [Extension protocol and commands](IMPLEMENTATION_PLAN.md#electricity-and-metr-la-extension) · [Data sources and checksums](data_sources.json)

## Research questions for the baseline phase

1. How does each forecasting model degrade under the three specified shifts across the four datasets?
2. Does clean validation or test accuracy predict robustness rankings under each shift?
3. Which conditions show the largest failures and warrant adaptive normalization or uncertainty-aware masking in the next phase?

The report proposes recent observation-only normalization with shrinkage toward training statistics, coupled with uncertainty weighting for imputed readings. The first implemented experiment keeps the saved GAT weights fixed on Electricity and METR-LA so the effect of each forecast-time intervention is isolated. Fit imputation-error estimates on the training split and check them on validation gaps. Compare normalization alone, uncertainty weighting alone, and their combination with frozen GAT and a hard binary-mask control. Validation uses a 2% relative clean RMSE tolerance and equal scenario weighting before test evaluation. The extended experiment applies this same five-arm protocol to all 16 saved model–dataset pairs. Additional seeds and retraining remain follow-up experiments. [Future Work](report.md#future-work) · [Implemented protocol](IMPLEMENTATION_PLAN.md#6-frozen-backbone-intervention-experiment)

See [HANDOFF.md](HANDOFF.md) for current evidence and the next executable task.

## December 21 reviewer ablations

Mid-report feedback requests two independent additions to the same baseline. Reuse the 16 audited fixed-rate MPS controls and train 32 new models from their original initialization protocol. No combined changes, uncertainty weighting or extra parameters. Keep clean validation, Adam, model-specific rates, shuffle, early stopping and test design unchanged. Adaptive uses interventions.adaptive_stats throughout fitting and inference (48 recent steps, 12 prior observations, natural and induced missing readings excluded from moments). Outage training retains baseline normalization. Independently with probability 0.5 per training example, uniformly choose 6/12/24/48 trailing steps and a random subset of the evaluation panel's size, repeating the last available filled reading. This design mixes intact inputs and matched-duration outages without using test panel identities or altering labels. RNG independent of model and shuffle. Compare within-pair MAE/RMSE vs control and extra degradation vs matched clean. Average nonzero levels equally then pairs equally. Pool regime transitions by observed target count. Single seed, no interaction or statistical significance claim.
