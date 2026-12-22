# Independent training ablations

Mean percentage change vs clean-trained baseline. Negative is better.
Each pair has equal weight. Fault averages exclude zero severity. Regime scores pool transition windows.

| Training change | Condition | MAE | RMSE | Pairs with lower RMSE |
|---|---|---:|---:|---:|
| Adaptive normalization | clean | +3.88% | +1.25% | 6/16 |
| Adaptive normalization | drift | +1.24% | -0.58% | 9/16 |
| Adaptive normalization | regime | +2.24% | -0.42% | 10/16 |
| Adaptive normalization | outage | +15.70% | +10.05% | 5/16 |
| Outage training | clean | -0.36% | -0.27% | 9/16 |
| Outage training | drift | -0.24% | -0.20% | 9/16 |
| Outage training | regime | -0.62% | -0.64% | 10/16 |
| Outage training | outage | -6.10% | -5.69% | 14/16 |

![Relative robustness curves](curves.png)
