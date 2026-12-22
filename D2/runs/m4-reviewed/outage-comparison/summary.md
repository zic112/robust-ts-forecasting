# Independent training ablations

Mean percentage change vs clean-trained baseline. Negative is better.
Each pair has equal weight. Fault averages exclude zero severity. Regime scores pool transition windows.

| Training change | Condition | MAE | RMSE | Pairs with lower RMSE |
|---|---|---:|---:|---:|
| Outage training | clean | -0.36% | -0.27% | 9/16 |
| Outage training | drift | -0.24% | -0.20% | 9/16 |
| Outage training | regime | -0.62% | -0.64% | 10/16 |
| Outage training | outage | -6.10% | -5.69% | 14/16 |

![Relative robustness curves](curves.png)
