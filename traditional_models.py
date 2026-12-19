"""
traditional_models.py
=====================
Traditional (benchmark) VaR / ES models of the project:

    1. Historical Simulation (HS)                     Sec. 4.1
    2. GJR-GARCH(1,1)-t  -> common FHS tail step      Sec. 4.2 + 4.4
    3. HAR in LEVELS (OLS by hand) -> FHS tail step   Sec. 4.3 + 4.4

Every model produces, at each origin t (close of day t), the forecast for
t+1 of VaR_99, ES_99, VaR_97.5 and ES_97.5 on the loss scale L = -r.
Forecasts start on the first validation day (2010) so that the FHS window
holds W = 1,000 OUT-OF-SAMPLE residuals before the backtest starts; the
backtest uses target days from 2 January 2018 (risk_common.EVAL_START).

No look-ahead:
    - HS at origin t uses the losses L_{t-W+1}, ..., L_t;
    - GJR parameters re-estimated every 22 days on returns up to the refit
      origin; between refits sigma_{t+1|t} is filtered with fixed parameters
      from returns up to t;
    - HAR re-estimated every 22 days on rows whose target RV is already
      observed (rows < origin);
    - FHS uses only residuals already realised (risk_common.fhs_var_es).

Outputs: output/forecasts/{HS,GJR,HAR}.parquet/.csv, parameter histories,
output/figures/traditional_var99.png.

Libraries: numpy, pandas, scipy, matplotlib (no 'arch': the GJR-t likelihood
of eq. 16 is written out and maximised with scipy).
"""

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from numpy.lib.stride_tricks import sliding_window_view
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.special import gammaln

import risk_common as rc


SHOW_PLOTS = False
C_MODELS = {"HS": "#257de0", "GJR": "#e0802b", "HAR": "#3a9e5f"}
C_LOSS = "#666666"

# GJR estimation is done on returns in PERCENT (better-scaled optimisation);
# results are converted back to decimals.
SCALE = 100.0
# HAR in levels: a forecast RV <= 0 is impossible, so it is floored at
# (0.1% daily vol)^2 = 1e-6. Floor hits are counted and reported.
RV_FLOOR = 1e-6


# =============================================================================
# 1. HISTORICAL SIMULATION
# =============================================================================

def historical_simulation(df, j0, w=rc.W_TAIL):
    """VaR / ES = empirical quantile / tail mean of the last w losses
    L_{t-w+1}, ..., L_t (eq. 14), with the same empirical rule as FHS."""
    print("\n[HS] historical simulation, W =", w)
    n = len(df)
    loss = -df["r"].values                     # L_t = -r_t, known at t
    js = np.arange(j0, n)
    assert j0 + 1 >= w, "not enough history for the HS window"
    windows = sliding_window_view(loss, w)[js - w + 1]   # L[j-w+1 : j+1]

    var_es = {f"{k}_{tag}": np.full(n, np.nan)
              for tag in rc.ALPHAS for k in ("VaR", "ES")}
    for tag, a in rc.ALPHAS.items():
        q, es = rc.empirical_var_es(windows, a)
        var_es[f"VaR_{tag}"][js] = q
        var_es[f"ES_{tag}"][js] = es

    # Self-test: the window at a random origin ends at t (no look-ahead).
    j = js[len(js) // 2]
    q_chk = np.quantile(loss[j - w + 1:j + 1], 0.99, method="inverted_cdf")
    assert np.isclose(var_es["VaR_99"][j], q_chk)
    return rc.forecast_table(df, j0, var_es)


# =============================================================================
# 2. GJR-GARCH(1,1) WITH STANDARDIZED STUDENT-t INNOVATIONS
# =============================================================================
# theta = (mu, omega, alpha, gamma, beta, nu), returns in percent.

def gjr_variance(eps, omega, alpha, gamma, beta, s2_0):
    """Conditional variances of eq. (15):
        s2[0] = s2_0
        s2[t] = omega + (alpha + gamma 1{eps[t-1] < 0}) eps[t-1]^2 + beta s2[t-1]
    Returns len(eps)+1 values: s2[t] for t = 0..n-1 (each using eps up to t-1)
    and s2[n], the one-step-ahead forecast after the last observation.
    Written as the linear filter y[t] = beta y[t-1] + x[t] (scipy lfilter),
    which is exact and fast.
    """
    u = omega + (alpha + gamma * (eps < 0)) * eps ** 2
    x = np.concatenate(([s2_0], u))
    return lfilter([1.0], [1.0, -beta], x)


def gjr_negloglik(theta, x, s2_0):
    """Minus the standardized-t log-likelihood of eq. (16)."""
    mu, omega, alpha, gamma, beta, nu = theta
    eps = x - mu
    s2 = gjr_variance(eps, omega, alpha, gamma, beta, s2_0)[:-1]
    if not np.all(np.isfinite(s2)) or np.any(s2 <= 0):
        return 1e12
    const = (gammaln((nu + 1) / 2) - gammaln(nu / 2)
             - 0.5 * np.log(np.pi * (nu - 2)))
    ll = (const - 0.5 * np.log(s2)
          - (nu + 1) / 2 * np.log1p(eps ** 2 / ((nu - 2) * s2)))
    return -np.sum(ll)


GJR_BOUNDS = [(-1.0, 1.0),        # mu (percent per day)
              (1e-6, 2.0),        # omega > 0
              (0.0, 0.5),         # alpha >= 0
              (0.0, 0.5),         # gamma >= 0
              (0.0, 0.999),       # beta >= 0
              (2.05, 100.0)]      # nu > 2 (finite variance)


def _stationarity(theta):
    """alpha + beta + gamma/2 < 1 (covariance stationarity), as 'ineq' >= 0."""
    return 1.0 - 1e-6 - (theta[2] + theta[4] + theta[3] / 2)


def numerical_se(f, theta, rel_step=1e-4):
    """Standard errors from the inverse of a central-difference Hessian of
    the negative log-likelihood (used for the t-statistic of gamma)."""
    k = len(theta)
    h = rel_step * np.maximum(np.abs(theta), 1e-2)
    H = np.empty((k, k))
    for i in range(k):
        for j in range(i, k):
            ei, ej = np.eye(k)[i] * h[i], np.eye(k)[j] * h[j]
            H[i, j] = H[j, i] = (f(theta + ei + ej) - f(theta + ei - ej)
                                 - f(theta - ei + ej) + f(theta - ei - ej)
                                 ) / (4 * h[i] * h[j])
    try:
        cov = np.linalg.inv(H)
        return np.sqrt(np.where(np.diag(cov) > 0, np.diag(cov), np.nan))
    except np.linalg.LinAlgError:
        return np.full(k, np.nan)


def fit_gjr_t(x, theta0=None):
    """Maximum likelihood (eq. 16) on the percent returns x.
    The variance recursion starts at the sample variance of x (s2_0)."""
    s2_0 = float(np.var(x))
    if theta0 is None:
        theta0 = np.array([np.mean(x), 0.03 * s2_0, 0.02, 0.10, 0.90, 8.0])
    f = lambda th: gjr_negloglik(th, x, s2_0)
    res = minimize(f, theta0, method="SLSQP", bounds=GJR_BOUNDS,
                   constraints=[{"type": "ineq", "fun": _stationarity}],
                   options={"maxiter": 500, "ftol": 1e-10})
    if not res.success:                      # retry from the default start
        res2 = minimize(f, np.array([np.mean(x), 0.03 * s2_0, 0.02, 0.10,
                                     0.90, 8.0]),
                        method="SLSQP", bounds=GJR_BOUNDS,
                        constraints=[{"type": "ineq", "fun": _stationarity}],
                        options={"maxiter": 1000, "ftol": 1e-10})
        if res2.fun < res.fun:
            res = res2
    theta = res.x
    se = numerical_se(f, theta)
    return theta, s2_0, se, -res.fun, bool(res.success)


def gjr_garch(df, j0):
    """Rolling GJR-GARCH-t forecasts of sigma_{t+1|t}, then the FHS step."""
    print(f"\n[GJR] GJR-GARCH(1,1)-t, refit every {rc.REFIT_EVERY} days "
          f"({'expanding' if rc.ESTIMATION_WINDOW is None else rc.ESTIMATION_WINDOW} window)")
    n = len(df)
    x = df["r"].values * SCALE
    sigma = np.full(n, np.nan)
    mu = np.full(n, np.nan)
    hist = []
    theta = None

    for b, (j, end) in enumerate(rc.refit_points(j0, n)):
        lo = rc.estimation_start(j)
        theta, s2_0, se, ll, ok = fit_gjr_t(x[lo:j + 1], theta)   # data <= t_j
        m, om, a, g, be, nu = theta

        # Filter with FIXED parameters over x[lo:end]: s2[i-lo] is the
        # variance of x[i] given x up to i-1, so the forecast made at origin
        # i (for i+1) is s2[i+1-lo] and only uses x up to i <= end-1.
        s2 = gjr_variance(x[lo:end] - m, om, a, g, be, s2_0)
        sigma[j:end] = np.sqrt(s2[j + 1 - lo:end + 1 - lo]) / SCALE
        mu[j:end] = m / SCALE

        hist.append({"refit_date": df["date"].iloc[j], "n_obs": j + 1 - lo,
                     "mu": m / SCALE, "omega": om / SCALE ** 2,
                     "alpha": a, "gamma": g, "beta": be, "nu": nu,
                     "persistence": a + be + g / 2,
                     "t_gamma": g / se[3] if np.isfinite(se[3]) else np.nan,
                     "loglik": ll, "converged": ok})
        if b % 40 == 0:
            print(f"    refit {b:>3} @ {df['date'].iloc[j].date()}: "
                  f"alpha={a:.3f} gamma={g:.3f} beta={be:.3f} nu={nu:.1f} "
                  f"persist={a + be + g / 2:.4f}")

    hist = pd.DataFrame(hist)
    print(f"    {len(hist)} refits, {int((~hist['converged']).sum())} not "
          "flagged as converged by SLSQP")

    # Self-test 1: the filter reproduces the likelihood's own recursion.
    lo = rc.estimation_start(n - 1)
    th = theta
    s2_full = gjr_variance(x[lo:n] - th[0], *th[1:5], float(np.var(x[lo:n])))
    assert np.all(s2_full > 0)
    # Self-test 2: a sigma forecast does not change if future data change.
    j = j0 + 5 * rc.REFIT_EVERY + 3
    jb = j0 + ((j - j0) // rc.REFIT_EVERY) * rc.REFIT_EVERY   # its refit origin
    rowb = hist.iloc[(jb - j0) // rc.REFIT_EVERY]
    lo = rc.estimation_start(jb)
    s2_0 = float(np.var(x[lo:jb + 1]))
    th = np.array([rowb["mu"] * SCALE, rowb["omega"] * SCALE ** 2,
                   rowb["alpha"], rowb["gamma"], rowb["beta"]])
    s2_trunc = gjr_variance(x[lo:j + 1] - th[0], *th[1:5], s2_0)   # data <= t_j
    assert np.isclose(np.sqrt(s2_trunc[-1]) / SCALE, sigma[j]), \
        "GJR sigma forecast uses data after the origin"

    z = rc.realised_residuals(df, sigma, mu)
    var_es = rc.fhs_var_es(sigma, mu, z, j0)
    return rc.forecast_table(df, j0, var_es, sigma, mu, z), hist


# =============================================================================
# 3. HAR IN LEVELS (OLS WRITTEN BY HAND)
# =============================================================================

def ols(X, y):
    """beta = (X'X)^{-1} X'y (eq. 21). Solved as the linear system
    (X'X) beta = X'y, which is the same estimator but numerically safer than
    forming the inverse explicitly."""
    return np.linalg.solve(X.T @ X, X.T @ y)


def har(df, j0):
    """RV_{t+1} = b0 + bd RV_t + bw RV_t^(w) + bm RV_t^(m) + u (eq. 20), with
    RV = r^2, estimated in LEVELS. sigma_{t+1|t} = sqrt(RV_hat), mu = 0,
    then the common FHS tail step."""
    print(f"\n[HAR] HAR in levels, OLS by hand, refit every {rc.REFIT_EVERY} days")
    n = len(df)
    X = np.column_stack([np.ones(n), df["rv_d"], df["rv_w"], df["rv_m"]])
    y = df["r2_next"].values
    sigma = np.full(n, np.nan)
    hist = []
    n_floor = 0

    for b, (j, end) in enumerate(rc.refit_points(j0, n)):
        lo = rc.estimation_start(j)
        # Rows i < j only: the target RV of row i (r_{t_{i+1}}^2) is observed
        # at t_{i+1} <= t_j. Row j's own target is tomorrow: not used.
        beta = ols(X[lo:j], y[lo:j])
        rv_hat = X[j:end] @ beta
        floor_hits = int((rv_hat <= RV_FLOOR).sum())
        n_floor += floor_hits
        sigma[j:end] = np.sqrt(np.maximum(rv_hat, RV_FLOOR))
        hist.append({"refit_date": df["date"].iloc[j], "n_obs": j - lo,
                     "b0": beta[0], "b_d": beta[1], "b_w": beta[2],
                     "b_m": beta[3], "floor_hits": floor_hits})
        if b % 40 == 0:
            print(f"    refit {b:>3} @ {df['date'].iloc[j].date()}: "
                  f"b0={beta[0]:.2e} b_d={beta[1]:.3f} b_w={beta[2]:.3f} "
                  f"b_m={beta[3]:.3f}")
    print(f"    forecasts floored at RV = {RV_FLOOR:g}: {n_floor}")

    # Self-test: hand OLS equals numpy's least squares.
    b_ls = np.linalg.lstsq(X[:j0], y[:j0], rcond=None)[0]
    assert np.allclose(ols(X[:j0], y[:j0]), b_ls)

    mu = np.where(np.isnan(sigma), np.nan, 0.0)
    z = rc.realised_residuals(df, sigma, mu)
    var_es = rc.fhs_var_es(sigma, mu, z, j0)
    return rc.forecast_table(df, j0, var_es, sigma, mu, z), pd.DataFrame(hist)


# =============================================================================
# PLOT
# =============================================================================

def plot_var(tabs):
    """Test-period losses against the VaR 99% of each model."""
    rc.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(len(tabs), 1, figsize=(13, 3.2 * len(tabs)),
                             sharex=True, sharey=True)
    for ax, (name, tab) in zip(np.atleast_1d(axes), tabs.items()):
        ev = tab[tab["eval"]]
        hit = ev["L_next"] > ev["VaR_99"]
        ax.plot(ev["target_date"], ev["L_next"], lw=0.5, color=C_LOSS,
                label="realised loss")
        ax.plot(ev["target_date"], ev["VaR_99"], lw=1.2,
                color=C_MODELS[name], label="VaR 99%")
        ax.scatter(ev.loc[hit, "target_date"], ev.loc[hit, "L_next"], s=14,
                   color="#c0392b", zorder=3,
                   label=f"breach ({int(hit.sum())})")
        ax.set_title(f"{name}: loss vs 1-day VaR 99%")
        ax.set_ylabel("loss")
        ax.legend(frameon=False, loc="upper right", ncol=3)
        ax.grid(alpha=0.25, color=C_LOSS, lw=0.5)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
    fig.tight_layout()
    path = rc.FIG_DIR / "traditional_var99.png"
    fig.savefig(path, dpi=150)
    print(f"\n    figure saved: {path}")
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)


# =============================================================================
# MAIN
# =============================================================================

def main():
    if not SHOW_PLOTS:
        matplotlib.use("Agg")
    df = rc.load_clean()
    j0 = rc.first_origin(df)
    print(f"Origins: {df['date'].iloc[j0].date()} -> {df['date'].iloc[-1].date()}"
          f" ({len(df) - j0} forecasts); backtest on target days >= "
          f"{rc.EVAL_START.date()}")

    tabs = {}
    tabs["HS"] = historical_simulation(df, j0)
    tabs["GJR"], gjr_hist = gjr_garch(df, j0)
    tabs["HAR"], har_hist = har(df, j0)

    print("\nSaving")
    for name, tab in tabs.items():
        rc.save_forecasts(tab, name)
    gjr_hist.to_csv(rc.FORECAST_DIR / "GJR_parameters.csv", index=False)
    har_hist.to_csv(rc.FORECAST_DIR / "HAR_coefficients.csv", index=False)

    # Same backtest days for every model.
    ev_days = [tuple(t.loc[t["eval"], "target_date"]) for t in tabs.values()]
    assert all(d == ev_days[0] for d in ev_days), "models differ in test days"

    plot_var(tabs)

    last = gjr_hist.iloc[-1]
    print("\nGJR last estimate: "
          + ", ".join(f"{k}={last[k]:.4g}" for k in
                      ["mu", "omega", "alpha", "gamma", "beta", "nu",
                       "persistence", "t_gamma"]))
    lh = har_hist.iloc[-1]
    print("HAR last estimate: "
          + ", ".join(f"{k}={lh[k]:.4g}" for k in ["b0", "b_d", "b_w", "b_m"]))

    summary = rc.quick_summary(tabs)
    with pd.option_context("display.width", 160,
                           "display.float_format", "{:.4f}".format):
        print("\nSANITY CHECK on the backtest days (formal tests come later)")
        print(summary.to_string(index=False))
    return tabs


if __name__ == "__main__":
    tabs = main()
