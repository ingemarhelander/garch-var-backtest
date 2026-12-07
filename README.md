# GARCH volatility and Value-at-Risk backtest

I fit GARCH(1,1) models to daily US stock market returns and test how well they forecast one-day Value-at-Risk (VaR) on data the models have not seen.

![Exceedances](results/exceedances.png)

## How to run

```bash
pip install -r requirements.txt
python run.py      # downloads the data and writes results/ (1–2 minutes)
pytest             # 6 tests
```

The data is the daily US market return (Mkt-RF + RF) from the [Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html). `run.py` downloads it.

## What it does

1. Splits 2000–2026 into two halves. Models are fitted on 2000–2013 and tested on 2013–2026 (3363 days).
2. Fits GARCH(1,1) by maximum likelihood, once with normal errors and once with Student's t errors.
3. Forecasts the next day's 95% and 99% VaR with four models: historical simulation (last 500 days), EWMA (λ = 0.94), GARCH normal and GARCH t.
4. Counts the days where the loss was larger than VaR (exceedances), and tests the count with the Kupiec test.

The GARCH model, with yearly parameters and dt = 1/252:

r_i = ν·dt + sqrt(v_i·dt)·ξ_i,   v_{i+1} = β0 + β1·v_i + (β2/dt)·r_i²

## Conclusions

**At 95%, GARCH works well. At 99%, all models fail.** The chart above shows it. GARCH with normal errors has 169 exceedances, and 168 were expected. At 99% every model has too many: 46 to 76, against 34 expected. The Kupiec test rejects all four at the 5% level.

**Normal errors are the main problem at 99%.** Daily returns have fatter tails than the normal distribution. Student's t errors (9.1 degrees of freedom) fit better in-sample (AIC −20928 vs −20864) and out-of-sample (log likelihood 11173 vs 11084). They lower the 99% exceedances from 67 to 61, but that is still too many.

**GARCH reacts fast, but not fast enough for a crash.** In March 2020 the GARCH VaR (blue) widened within days, while historical simulation (orange) barely moved. The first large drops still broke the GARCH VaR, because the model only learns about a shock after it has happened.

![VaR backtest](results/var_backtest.png)

The parameters are fitted once on 2000–2013 and never updated. Re-fitting them, for example once a year, is a natural next step.

All parameter estimates and p-values are in [results/results.md](results/results.md).

## Background

This started from a computer exercise in TPPE61 Financial Optimization at Linköping University, where I wrote GARCH maximum likelihood estimation in MATLAB. This repository is my own extension in Python, with open data and a VaR backtest.
