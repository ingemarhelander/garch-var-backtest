"""Fit GARCH(1,1) on the first half of the data and backtest one-day VaR on the second half.

Usage: python run.py
Writes results/results.md and results/var_backtest.png.
"""

from pathlib import Path

import numpy as np

from garchvar import plotstyle
from garchvar.backtest import kupiec, var_historical, var_normal, var_t
from garchvar.data import load_market_returns
from garchvar.garch import aic_bic, fit_garch, loglik_normal, loglik_t, variance_ewma, variance_garch

DT = 1 / 252
END = "2026-09-30"      # fixed end date, so the results do not change when new data is published
HS_WINDOW = 500
LEVELS = [0.95, 0.99]
OUT = Path(__file__).resolve().parent / "results"

plotstyle.apply()
import matplotlib.pyplot as plt  # noqa: E402


def main():
    OUT.mkdir(exist_ok=True)
    dates, r = load_market_returns(start="2000-01-01", end=END)
    n_half = len(r) // 2
    r_in, test = r[:n_half], slice(n_half, len(r))
    lines = [f"Data: US market (Mkt-RF + RF), Kenneth French Data Library, "
             f"{dates[0]} to {dates[-1]}, {len(r)} days.",
             f"In-sample: {dates[0]} to {dates[n_half - 1]}. "
             f"Out-of-sample: {dates[n_half]} to {dates[-1]} ({len(r) - n_half} days).", ""]

    # 1. Fit on in-sample data, evaluate likelihood on both periods
    fits = {}
    lines += ["## GARCH(1,1) fitted on in-sample data", "",
              "| | GARCH normal | GARCH t |", "|---|---|---|"]
    for dist, loglik in [("normal", loglik_normal), ("t", loglik_t)]:
        x, ll_in = fit_garch(r_in, DT, dist)
        # Filter the full series with in-sample parameters and in-sample starting variance,
        # so no out-of-sample data is used.
        v = variance_garch(x, r, DT, v0=np.var(r_in, ddof=1) / DT)
        ll_out = loglik(x, r[test], DT, v[n_half:])
        aic, bic = aic_bic(ll_in.sum(), len(x), len(r_in))
        fits[dist] = dict(x=x, v=v, ll_in=ll_in.sum(), ll_out=ll_out.sum(), aic=aic, bic=bic)

    df = fits["t"]["x"][4]
    for f, scale in [(fits["normal"], 1.0), (fits["t"], df / (df - 2))]:
        x = f["x"]   # long-run volatility; for t the variance is scale^2 * df / (df - 2)
        f["vol"] = np.sqrt(x[1] / (1 - x[2] - x[3]) * scale)

    rows = [("nu", "x", 0, ".4f"), ("beta0", "x", 1, ".6f"), ("beta1", "x", 2, ".4f"),
            ("beta2", "x", 3, ".4f"), ("Long-run volatility", "vol", None, ".3f"),
            ("In-sample log likelihood", "ll_in", None, ".1f"), ("AIC", "aic", None, ".1f"),
            ("BIC", "bic", None, ".1f"), ("Out-of-sample log likelihood", "ll_out", None, ".1f")]
    for name, key, idx, fmt in rows:
        a, b = (fits[d][key] if idx is None else fits[d][key][idx] for d in ("normal", "t"))
        lines.append(f"| {name} | {a:{fmt}} | {b:{fmt}} |")
    lines.append(f"| Degrees of freedom | - | {df:.2f} |")
    lines += ["", f"Historical volatility, in-sample: {np.std(r_in, ddof=1) / np.sqrt(DT):.3f}. "
              f"Historical mean log return, in-sample: {np.mean(r_in) / DT:.4f}.", ""]

    # 2. One-day VaR forecasts for the out-of-sample period
    v_ewma = variance_ewma(r, DT)
    x_n, x_t = fits["normal"]["x"], fits["t"]["x"]
    forecasts = {}
    for alpha in LEVELS:
        forecasts[alpha] = {
            "Historical simulation (500 days)": var_historical(r, HS_WINDOW, alpha)[test],
            "EWMA (lambda = 0.94), normal": var_normal(0.0, v_ewma[:-1], DT, alpha)[test],
            "GARCH(1,1), normal": var_normal(x_n[0] * DT, fits["normal"]["v"][:-1], DT, alpha)[test],
            "GARCH(1,1), t": var_t(x_t[0] * DT, fits["t"]["v"][:-1], DT, alpha, x_t[4])[test],
        }

    n_test = len(r) - n_half
    lines += ["## One-day VaR backtest (out-of-sample)", "",
              "| Model | Level | Expected exceedances | Actual | Kupiec p-value |",
              "|---|---|---|---|---|"]
    exceed = {}
    for alpha in LEVELS:
        exceed[alpha] = {}
        for model, var in forecasts[alpha].items():
            n_exc = int(np.sum(-r[test] > var))
            _, p = kupiec(n_exc, n_test, alpha)
            exceed[alpha][model] = n_exc
            lines.append(f"| {model} | {alpha:.0%} | {(1 - alpha) * n_test:.0f} | {n_exc} | {p:.3f} |")

    (OUT / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    plot(dates[test], r[test], forecasts[0.99])
    plot_exceedances(exceed, n_test)


def plot_exceedances(exceed, n_test):
    """Actual vs expected number of VaR exceedances, one panel per level."""
    fig, axes = plt.subplots(1, len(exceed), figsize=(10, 3.4), sharey=True)
    for ax, (alpha, counts) in zip(axes, exceed.items()):
        models = list(counts)[::-1]
        values = [counts[m] for m in models]
        expected = (1 - alpha) * n_test
        ax.barh(models, values, color=plotstyle.COLORS[0], height=0.6)
        ax.axvline(expected, color=plotstyle.TEXT, ls="--", lw=1)
        for y, v in enumerate(values):
            ax.annotate(str(v), (v, y), xytext=(3, 0), textcoords="offset points",
                        va="center", fontsize=8)
        ax.set_title(f"VaR {alpha:.0%}")
        ax.set_xlabel(f"Number of exceedances (dashed line: expected {expected:.0f})")
        ax.set_axisbelow(True)
        ax.set_xlim(0, max(values) * 1.15)
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(OUT / "exceedances.png", dpi=150)


def plot(d, r, var99):
    fig, axes = plt.subplots(2, 1, figsize=(10, 7))
    colors = {"GARCH(1,1), t": plotstyle.COLORS[0], "Historical simulation (500 days)": plotstyle.COLORS[1]}
    zoom = (d >= np.datetime64("2020-01-01")) & (d <= np.datetime64("2020-12-31"))
    for ax, mask, title in [(axes[0], slice(None), "Out-of-sample period"),
                            (axes[1], zoom, "Zoom: 2020")]:
        ax.plot(d[mask], r[mask], color="#b3b3b3", lw=0.5, label="Daily log return")
        for model, color in colors.items():
            ax.plot(d[mask], -var99[model][mask], color=color, lw=1.2, label=f"-VaR 99%, {model}")
        exc = mask_and(mask, -r > var99["GARCH(1,1), t"], len(r))
        ax.plot(d[exc], r[exc], "x", color=plotstyle.TEXT, ms=5, label="Exceedance, GARCH t")
        ax.set_title(title)
        ax.set_ylabel("Daily log return")
    axes[0].legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "var_backtest.png", dpi=150)


def mask_and(mask, cond, n):
    base = np.zeros(n, dtype=bool)
    base[mask] = True
    return base & cond


if __name__ == "__main__":
    main()
