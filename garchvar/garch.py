"""GARCH(1,1) with normal and Student's t innovations, fitted by maximum likelihood.

Parameters are on a yearly basis, as in the course code:
    r_i = nu*dt + sqrt(v_i*dt) * xi_i
    v_{i+1} = beta0 + beta1*v_i + beta2/dt * r_i^2
x = [nu, beta0, beta1, beta2] (normal) or [nu, beta0, beta1, beta2, df] (t).
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln


def variance_garch(x, r, dt, v0=None):
    """Conditional variance. v[i] is the variance of r[i]; v[-1] is the next-day forecast.

    v0 is the starting variance. Default: the sample variance of r.
    """
    beta0, beta1, beta2 = x[1], x[2], x[3]
    v = np.empty(len(r) + 1)
    v[0] = np.var(r, ddof=1) / dt if v0 is None else v0
    for i in range(len(r)):
        v[i + 1] = beta0 + beta1 * v[i] + beta2 / dt * r[i] ** 2
    return v


def loglik_normal(x, r, dt, v=None):
    """Log likelihood of each observation with normal innovations."""
    if v is None:
        v = variance_garch(x, r, dt)
    s2 = v[:-1] * dt
    return -0.5 * (np.log(2 * np.pi * s2) + (r - x[0] * dt) ** 2 / s2)


def loglik_t(x, r, dt, v=None):
    """Log likelihood of each observation with Student's t innovations (scale sqrt(v*dt))."""
    df = x[-1]
    if v is None:
        v = variance_garch(x, r, dt)
    s2 = v[:-1] * dt
    return (gammaln((df + 1) / 2) - gammaln(df / 2) - 0.5 * np.log(np.pi * df)
            - 0.5 * np.log(s2)
            - (df + 1) / 2 * np.log1p((r - x[0] * dt) ** 2 / (df * s2)))


def fit_garch(r, dt, dist="normal"):
    """Maximum likelihood fit. Returns (x, log likelihood per observation)."""
    x0 = [0.1, 0.001, 0.90, 0.05]          # same start as the course code
    scale = [1, 1e-3, 1, 1]                # beta0 is much smaller than the others
    bounds = [(None, None), (1e-5, None), (0, 1), (0, 1)]
    loglik = loglik_normal
    if dist == "t":
        x0 += [8.0]
        scale += [1]
        bounds += [(2.1, 200)]
        loglik = loglik_t

    # The optimizer works on z = x / scale, so all variables have similar size.
    scale = np.array(scale)
    constraints = [{"type": "ineq", "fun": lambda z: 1 - z[2] - z[3]}]  # beta1 + beta2 <= 1
    res = minimize(lambda z: -np.sum(loglik(z * scale, r, dt)), np.array(x0) / scale,
                   method="SLSQP", bounds=bounds, constraints=constraints,
                   options={"maxiter": 1000, "ftol": 1e-10})
    if not res.success:
        raise RuntimeError(f"GARCH fit failed: {res.message}")
    x = res.x * scale
    return x, loglik(x, r, dt)


def variance_ewma(r, dt, lam=0.94):
    """EWMA variance (RiskMetrics), same layout as variance_garch."""
    v = np.empty(len(r) + 1)
    v[0] = np.var(r[:250], ddof=1) / dt
    for i in range(len(r)):
        v[i + 1] = lam * v[i] + (1 - lam) * r[i] ** 2 / dt
    return v


def aic_bic(loglik_sum, k, n):
    return 2 * k - 2 * loglik_sum, k * np.log(n) - 2 * loglik_sum
