Data: US market (Mkt-RF + RF), Kenneth French Data Library, 2000-01-03 to 2026-09-30, 6726 days.
In-sample: 2000-01-03 to 2013-05-16. Out-of-sample: 2013-05-17 to 2026-09-30 (3363 days).

## GARCH(1,1) fitted on in-sample data

| | GARCH normal | GARCH t |
|---|---|---|
| nu | 0.0452 | 0.1034 |
| beta0 | 0.000422 | 0.000234 |
| beta1 | 0.9019 | 0.9114 |
| beta2 | 0.0874 | 0.0644 |
| Long-run volatility | 0.198 | 0.111 |
| In-sample log likelihood | 10436.2 | 10469.0 |
| AIC | -20864.4 | -20927.9 |
| BIC | -20840.0 | -20897.3 |
| Out-of-sample log likelihood | 11083.9 | 11172.7 |
| Degrees of freedom | - | 9.09 |

Historical volatility, in-sample: 0.214. Historical mean log return, in-sample: 0.0325.

## One-day VaR backtest (out-of-sample)

| Model | Level | Expected exceedances | Actual | Kupiec p-value |
|---|---|---|---|---|
| Historical simulation (500 days) | 95% | 168 | 172 | 0.761 |
| EWMA (lambda = 0.94), normal | 95% | 168 | 194 | 0.046 |
| GARCH(1,1), normal | 95% | 168 | 169 | 0.946 |
| GARCH(1,1), t | 95% | 168 | 184 | 0.216 |
| Historical simulation (500 days) | 99% | 34 | 46 | 0.042 |
| EWMA (lambda = 0.94), normal | 99% | 34 | 76 | 0.000 |
| GARCH(1,1), normal | 99% | 34 | 67 | 0.000 |
| GARCH(1,1), t | 99% | 34 | 61 | 0.000 |
