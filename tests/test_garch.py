import numpy as np
from scipy.stats import norm, t as student_t

from garchvar.backtest import kupiec, var_historical
from garchvar.garch import fit_garch, loglik_normal, loglik_t, variance_garch

DT = 1 / 252


def simulate_garch(x, n, seed=0):
    """Simulate r_i = nu*dt + sqrt(v_i*dt)*xi_i with GARCH(1,1) variance."""
    rng = np.random.default_rng(seed)
    nu, beta0, beta1, beta2 = x
    v = beta0 / (1 - beta1 - beta2)
    r = np.empty(n)
    for i in range(n):
        r[i] = nu * DT + np.sqrt(v * DT) * rng.standard_normal()
        v = beta0 + beta1 * v + beta2 / DT * r[i] ** 2
    return r


def test_loglik_normal_matches_scipy():
    x = np.array([0.05, 0.002, 0.9, 0.05])
    r = simulate_garch(x, 500)
    v = variance_garch(x, r, DT)
    expected = norm.logpdf(r, loc=x[0] * DT, scale=np.sqrt(v[:-1] * DT))
    assert np.allclose(loglik_normal(x, r, DT), expected)


def test_loglik_t_matches_scipy():
    x = np.array([0.05, 0.002, 0.9, 0.05, 6.0])
    r = simulate_garch(x[:4], 500)
    v = variance_garch(x, r, DT)
    expected = student_t.logpdf(r, df=6.0, loc=x[0] * DT, scale=np.sqrt(v[:-1] * DT))
    assert np.allclose(loglik_t(x, r, DT), expected)


def test_fit_recovers_parameters():
    true = np.array([0.08, 0.004, 0.90, 0.08])
    r = simulate_garch(true, 8000, seed=1)
    x, _ = fit_garch(r, DT, "normal")
    assert abs(x[2] - true[2]) < 0.03
    assert abs(x[3] - true[3]) < 0.02
    long_run_true = true[1] / (1 - true[2] - true[3])
    long_run_fit = x[1] / (1 - x[2] - x[3])
    assert abs(long_run_fit / long_run_true - 1) < 0.2


def test_kupiec_no_rejection_at_expected_rate():
    lr, p = kupiec(n_exceed=10, n_obs=1000, alpha=0.99)
    assert lr < 1e-10 and p > 0.99


def test_kupiec_rejects_too_many_exceedances():
    _, p = kupiec(n_exceed=30, n_obs=1000, alpha=0.99)
    assert p < 0.01


def test_historical_var_uses_only_past_data():
    r = np.arange(10.0) - 5
    var = var_historical(r, window=4, alpha=0.75)
    assert np.isnan(var[3])
    assert var[4] == -np.quantile(r[0:4], 0.25)
