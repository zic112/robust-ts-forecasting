# AI651 D2 project context

**Course** AI651 Deep Learning for Time, Space, and Graphs, Fall 2026  
**Topic** Track D, idea 2, “What makes a forecaster robust?”  
**Scope set by the user on December 4, 2026** Informer, Autoformer, iTransformer, and GAT on ETTh1 and ETTh2. Run locally on the Apple M5 MacBook Air with 16 GB unified memory.

D2 asks which forecasting design choices help under gradual changes in mean and variance, an abrupt regime change, and contiguous sensor outages. The course calls for MAE and RMSE across severities and asks the full project to propose or evaluate adaptive normalization alongside uncertainty-aware sensor masking. This phase establishes clean-trained baselines and measures their failure modes. The [implementation plan](IMPLEMENTATION_PLAN.md) defines the protocol implemented by the [local runner](run.py). [Course brief, p. 9](../AI651_Project_Ideas.pdf#page=9)

The December 4 priority is evidence for the mid-project report covering data preparation, baseline implementation, preliminary results, and remaining work. The course sheet lists November 30 as the original update deadline, December 22 for the final report and code, and December 25–26 for the viva. [Course timeline, p. 12](../AI651_Project_Ideas.pdf#page=12)

## How to use the existing work

- The user directed fresh training for all eight model–dataset pairs. Reuse the four compact model implementations and their fixed configurations. Earlier ETTh1 and PatchTST runs supply historical evidence. [Model code](../d2_forecasters.py) · [Benchmark launcher](../d2_benchmark.py)
- SensorFault-Bench provides a reference for paired clean/fault evaluation, training, and checkpoint handling. Its default drift operator adds a constant input bias, and its outage operator forward-fills a synchronized gap. Its benchmark perturbs input histories while preserving targets, so D2 needs a coherent synthetic data-generating change for the regime study. [Local benchmark paper](../Reference_Papers/Benchmark_sensorfault.pdf) · [Benchmark protocol](../SensorFault-Bench/docs/benchmark_protocol.md)
- APT motivates testing whether observable calendar structure helps recover information suppressed by instance normalization. The baseline phase does not require APT replication. Keep true observation masks and corruption metadata in the evaluator so later methods can declare what they receive. [APT](../APT.pdf) · [Literature review](../LITERATURE_REVIEW.md)
- The submitted proposal records an earlier scope and is historical reference. [Submitted proposal](../Robust_Forecasting_Proposal.docx)

A separate learning-rate follow-up uses clean validation to choose between 0.0001 and 0.0005 for each model–dataset pair, with equal five-epoch pilots and identical model size, data, and seeds. The user requested this after the validation curves and short learning-rate checks showed that the fixed rate can be too aggressive. The original MPS baselines remain the fixed-configuration reference. [Learning-rate runner](tune.py) · [Diagnostic evidence](HANDOFF.md#baseline-validation-and-paper-comparison)

## Research questions for the baseline phase

1. How does each forecasting model degrade under the three specified shifts on ETTh1 and ETTh2?
2. Does clean validation or test accuracy predict robustness rankings under each shift?
3. Which conditions show the largest failures and warrant adaptive normalization or uncertainty-aware masking in the next phase?

See [HANDOFF.md](HANDOFF.md) for current evidence and the next executable task.
