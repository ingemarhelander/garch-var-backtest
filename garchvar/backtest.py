"""Value-at-Risk forecasts and the Kupiec test."""

import numpy as np
from scipy.stats import chi2, norm, t as student_t


def var_normal(mean, v, dt, alpha):
    """One-day VaR (as a positive loss) with normal returns."""
    return -(mean + np.sqrt(v * dt) * norm.ppf(1 - alpha))


def var_t(mean, v, dt, alpha, df):
    """One-day VaR with Student's t returns, scale sqrt(v*dt)."""
    return -(mean + np.sqrt(v * dt) * student_t.ppf(1 - alpha, df))


def var_historical(r, window, alpha):
    """VaR from the last `window` returns. Entry i uses r[i-window:i]. NaN for i < window."""
    out = np.full(len(r), np.nan)
    for i in range(window, len(r)):
        out[i] = -np.quantile(r[i - window:i], 1 - alpha)
    return out


def kupiec(n_exceed, n_obs, alpha):
    """Kupiec proportion-of-failures test. Returns (LR statistic, p-value)."""
    p = 1 - alpha
    x, n = n_exceed, n_obs
    log_l0 = (n - x) * np.log(1 - p) + x * np.log(p)
    phat = x / n
    log_l1 = 0.0
    if 0 < x < n:
        log_l1 = (n - x) * np.log(1 - phat) + x * np.log(phat)
    lr = -2 * (log_l0 - log_l1)
    return lr, 1 - chi2.cdf(lr, df=1)
