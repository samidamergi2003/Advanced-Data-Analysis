"""
ml_models.py
============
Machine-learning (challenger) VaR / ES models of the project, as in the
explainer v4 (Sec. 1.4: 3 traditional vs. 3 ML models):

    1. GBM volatility (boosted trees, QLIKE)  -> common FHS tail step   Sec. 5.3
    2. LSTM volatility (QLIKE)                 -> common FHS tail step   Sec. 5.4
    3. Quantile GBM (pinball loss, direct VaR / ES)                      Sec. 5.5

Protocol (Sec. 3.7)
    - TUNING: each hyperparameter candidate is trained on 1990-2009 (train
      split) and scored on 2010-2017 (validation split) with the model's own
      training loss (QLIKE or pinball).
    - VALIDATION FORECASTS: the chosen model, trained on 1990-2009, makes the
      rolling one-step forecasts of 2010-2017. They are genuine out-of-sample
      forecasts, and their residuals fill the FHS window (W = 1,000) before
      the test starts ("Timeline for the FHS residual window", Sec. 3.7).
    - TEST FORECASTS: the model is re-trained on 1990-2017 with the chosen
      hyperparameters before the first test day (2 January 2018), then
      refitted once a year on an expanding window. Each fit uses only rows
      whose target is already observed at the refit origin.
    - Early stopping never looks at validation or test data: it uses the
      last INNER_VAL_FRAC of each training window (chronological).
    - Inputs of the LSTM are standardized with the mean / std of the rows
      of that training window only.

The volatility models feed the SAME FHS function as GJR and HAR
(risk_common.fhs_var_es: same rule, same W, same days, mu = 0 as for HAR),
with the OUT-OF-SAMPLE residuals (Sec. 4.4), so any difference in the
backtests comes from the volatility forecast alone.

Choices to report in the paper
    - Early stopping uses the last 20% of each training window, not the
      validation set (Sec. 5.4): the validation years are already used to
      choose the hyperparameters, and the refits on 1990-2017 and later
      have no validation set left.
    - ES of the quantile GBM: eq. (35) with K = 10 levels (the explainer's
      example is K = 5; see ES_LEVELS below for why K = 5 understates ES
      under fat tails).
    - ML models are refitted once a year, the econometric models every 22
      days (both allowed by Sec. 3.7); ML forecasts still use each day's
      features, only their parameters are held fixed for the year.
    - Caveat: the hyperparameters were chosen on 2010-2017, and the
      residuals of 2014-2017 enter the first FHS windows of the test period.

Outputs: output/forecasts/{GBM,LSTM,QGBM}.parquet/.csv,
output/forecasts/ML_tuning.csv, output/figures/ml_var99.png.

Libraries: numpy, pandas, matplotlib, xgboost, torch.
"""

import time

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import torch
import xgboost as xgb
from numpy.lib.stride_tricks import sliding_window_view

import risk_common as rc


SHOW_PLOTS = False
SEED = 42
C_MODELS = {"GBM": "#257de0", "LSTM": "#e0802b", "QGBM": "#3a9e5f"}
C_LOSS = "#666666"

# Returns are used in PERCENT inside the ML models (better-scaled losses and
# gradients); every forecast is converted back to decimals.
SCALE = 100.0

FEATURES = (["r"] + [f"r_lag{k}" for k in range(1, 5)]
            + ["vol_5", "vol_22", "vol_66", "downvol_22", "drawdown",
               "rv_d", "rv_w", "rv_m"])
RET_COLS = ["r", "r_lag1", "r_lag2", "r_lag3", "r_lag4"]
VOL_COLS = ["vol_5", "vol_22", "vol_66", "downvol_22"]
RV_COLS = ["rv_d", "rv_w", "rv_m"]

INNER_VAL_FRAC = 0.20     # last 20% of each training window: early stopping
SEQ_LEN = 22              # days of features read by the LSTM
# The LSTM is trained from N_SEEDS random initialisations and the variance
# forecasts are averaged, so the results do not hinge on one lucky or
# unlucky starting point.
N_SEEDS = 3

# Quantile levels of the quantile GBM:
#   0.975 -> VaR_97.5, 0.99 -> VaR_99, and the K levels of eq. (35)
#   alpha_k = 0.975 + (k - 1/2)(1 - 0.975)/K -> ES_97.5 (their average).
# K = 10, not the K = 5 of the explainer's example: eq. (35) is a midpoint
# rule for the integral of VaR_u over [0.975, 1], and the last slice of a fat
# tail is far more spread out than the others, so its midpoint quantile is
# well below its average. On the 1990-2024 losses the grid understates the
# empirical ES_97.5 by 4.3% with K = 5 and by 1.2% with K = 10. K = 20 adds
# little (1.2%) and needs the 0.9994 quantile (~5 days beyond it since 1990).
ES_K = 10
ES_LEVELS = 0.975 + (np.arange(1, ES_K + 1) - 0.5) * 0.025 / ES_K
Q_LEVELS = np.sort(np.concatenate(([0.975, 0.99], ES_LEVELS)))
I_975 = int(np.argmin(np.abs(Q_LEVELS - 0.975)))
I_99 = int(np.argmin(np.abs(Q_LEVELS - 0.99)))
I_ES = [int(np.argmin(np.abs(Q_LEVELS - a))) for a in ES_LEVELS]

# Hyperparameter grids (kept small: each candidate is a full training run).
GRID_GBM = [{"max_depth": d, "eta": e} for d in (2, 3, 4) for e in (0.02, 0.05)]
GRID_LSTM = [{"hidden": h} for h in (8, 16, 32)]
GRID_QGBM = [{"max_depth": d, "min_child_weight": m}
             for d in (2, 3) for m in (20, 100)]


# =============================================================================
# SHARED HELPERS
# =============================================================================

def refit_schedule(df, j0):
    """Blocks (j, end) of forecast origins that share one fitted model; the
    model of block (j, end) is trained on rows < j (Sec. 3.7):
      - (j0, j_test): validation forecasts 2010-2017, model trained on
        1990-2009 (rows < j0 = the train split);
      - from j_test, the origin whose target is the first test day
        (2 January 2018): model re-trained on 1990-2017, then refitted at
        the origin whose target is the first trading day of each year."""
    n = len(df)
    tyear = df["target_date"].dt.year.values
    j_test = int(np.argmax(df["target_date"].values
                           >= rc.EVAL_START.to_datetime64()))
    assert j_test > j0
    starts = [j0] + [j for j in range(j_test, n)
                     if j == j_test or tyear[j] != tyear[j - 1]]
    ends = starts[1:] + [n]
    return list(zip(starts, ends))


def split_rows(df):
    """Row ranges of the tuning stage: fit on train, score on validation."""
    split = df["split"].values
    tr = np.flatnonzero(split == "train")
    va = np.flatnonzero(split == "val")
    assert tr[-1] + 1 == va[0], "train and validation are not contiguous"
    return (tr[0], tr[-1] + 1), (va[0], va[-1] + 1)


def inner_split(lo, hi, frac=INNER_VAL_FRAC):
    """Chronological split of the training rows [lo, hi) for early stopping."""
    cut = lo + int(round((hi - lo) * (1 - frac)))
    return (lo, cut), (cut, hi)


def tree_inputs(df):
    """Raw features in percent units (trees do not need scaling)."""
    X = df[FEATURES].copy()
    X[RET_COLS + VOL_COLS] *= SCALE
    X[RV_COLS] *= SCALE ** 2
    X["drawdown"] *= SCALE
    return X.values.astype(float)


def nn_inputs(df):
    """Features for the LSTM: returns in
    percent, vol and RV terms in logs (their levels have extreme outliers,
    e.g. rv_d in Oct 2008, that would dominate a standardized input)."""
    X = pd.DataFrame(index=df.index)
    for c in RET_COLS:
        X[c] = df[c] * SCALE
    for c in VOL_COLS:
        X["log_" + c] = np.log(df[c] * SCALE + 1e-2)
    for c in RV_COLS:
        X["log_" + c] = np.log(df[c] * SCALE ** 2 + 1e-4)
    X["drawdown"] = df["drawdown"] * SCALE
    return X.values.astype(float)


def standardize(X, lo, hi):
    """Standardize with the mean / std of rows [lo, hi) only (no leakage)."""
    mu = X[lo:hi].mean(axis=0)
    sd = X[lo:hi].std(axis=0)
    sd[sd == 0] = 1.0
    return (X - mu) / sd


def sequences(X, k=SEQ_LEN):
    """S[i] = X[i-k+1 : i+1] (shape k x p): the last k days up to origin i.
    Rows i < k-1 have no full history and are filled with NaN."""
    n, p = X.shape
    S = np.full((n, k, p), np.nan)
    S[k - 1:] = sliding_window_view(X, k, axis=0).transpose(0, 2, 1)
    return S


def qlike(y, s2):
    """QLIKE of eq. (24), averaged; y = realised r^2, s2 = forecast variance."""
    y = np.maximum(y, 1e-12)
    return float(np.mean(y / s2 - np.log(y / s2) - 1))


def pinball(L, Q, levels=Q_LEVELS):
    """Average over days of the pinball loss of eq. (25), summed over levels."""
    u = L[:, None] - Q
    return float(np.mean(np.sum(u * (levels[None, :] - (u < 0)), axis=1)))


def quantiles_to_var_es(Q):
    """Sorted quantile forecasts (percent) -> VaR / ES dict (decimals)."""
    Q = np.sort(Q, axis=1)                       # repair any crossing
    return {"VaR_99": Q[:, I_99] / SCALE,
            "VaR_975": Q[:, I_975] / SCALE,
            "ES_975": Q[:, I_ES].mean(axis=1) / SCALE}


def run_rolling(df, j0, fit_predict, name):
    """Expanding-window fits of refit_schedule: fit on rows [0, j) (targets
    observed by t_j), predict rows [j, end). Returns the stacked
    predictions (NaN before j0)."""
    out = None
    t0 = time.time()
    for j, end in refit_schedule(df, j0):
        pred = fit_predict(j, end)
        if out is None:
            out = np.full((len(df),) + pred.shape[1:], np.nan)
        out[j:end] = pred
        tg = df["target_date"]
        # Rows < j: their targets are the returns up to t_j = date[j].
        print(f"    [{name}] trained on returns up to {df['date'].iloc[j].date()}"
              f" -> forecasts for {tg.iloc[j].date()} .. "
              f"{tg.iloc[end - 1].date()} ({end - j} days, "
              f"{time.time() - t0:.0f}s)")
    return out


def tune(grid, score_fn, name):
    """Score every candidate on the validation split; return the best."""
    rows = []
    for hp in grid:
        t0 = time.time()
        s = score_fn(hp)
        rows.append({"model": name, **hp, "val_loss": s})
        print(f"    [{name}] {hp}: validation loss {s:.5f} "
              f"({time.time() - t0:.0f}s)")
    res = pd.DataFrame(rows)
    best = grid[int(res["val_loss"].idxmin())]
    print(f"    [{name}] chosen: {best}")
    return best, res


def vol_table(df, j0, s2_pct):
    """Variance forecasts (percent^2) -> sigma, mu = 0 -> common FHS step."""
    sigma = np.sqrt(s2_pct) / SCALE
    mu = np.where(np.isnan(sigma), np.nan, 0.0)
    z = rc.realised_residuals(df, sigma, mu)
    var_es = rc.fhs_var_es(sigma, mu, z, j0)
    return rc.forecast_table(df, j0, var_es, sigma, mu, z)


# =============================================================================
# HAND-WRITTEN ADAM AND TRAINING LOOP (used by the LSTM)
# =============================================================================

class Adam:
    """Adam (Kingma & Ba, 2015) with L2 weight decay, written out.
    The decay applies to weight matrices only (p.dim() >= 2), not to bias
    vectors: shrinking a bias towards 0 has no regularising value (the
    read-out bias sets the average variance level)."""

    def __init__(self, params, lr=1e-3, wd=0.0, b1=0.9, b2=0.999, eps=1e-8):
        self.params, self.lr, self.wd = params, lr, wd
        self.b1, self.b2, self.eps, self.t = b1, b2, eps, 0
        self.m = [torch.zeros_like(p) for p in params]
        self.v = [torch.zeros_like(p) for p in params]

    @torch.no_grad()
    def step(self):
        self.t += 1
        for p, m, v in zip(self.params, self.m, self.v):
            g = p.grad + self.wd * p if p.dim() >= 2 else p.grad
            m.mul_(self.b1).add_(g, alpha=1 - self.b1)
            v.mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
            m_hat = m / (1 - self.b1 ** self.t)
            v_hat = v / (1 - self.b2 ** self.t)
            p -= self.lr * m_hat / (v_hat.sqrt() + self.eps)


def fit_torch(params, forward, loss_fn, Xtr, ytr, Xes, yes, lr=1e-3, wd=1e-4,
              batch=128, max_epochs=300, patience=25, seed=SEED):
    """Mini-batch training with early stopping on (Xes, yes), the inner
    early-stopping rows; the best parameters are restored at the end."""
    gen = torch.Generator().manual_seed(seed)
    opt = Adam(params, lr=lr, wd=wd)
    best, best_state, wait = np.inf, None, 0
    n = len(Xtr)
    for epoch in range(max_epochs):
        perm = torch.randperm(n, generator=gen)
        for k in range(0, n, batch):
            idx = perm[k:k + batch]
            loss = loss_fn(forward(Xtr[idx]), ytr[idx])
            for p in params:
                p.grad = None
            loss.backward()
            opt.step()
        with torch.no_grad():
            v = float(loss_fn(forward(Xes), yes))
        if v < best - 1e-7:
            best, wait = v, 0
            best_state = [p.detach().clone() for p in params]
        else:
            wait += 1
            if wait >= patience:
                break
    with torch.no_grad():
        for p, b in zip(params, best_state):
            p.copy_(b)
    return best, epoch + 1


def as_t(a):
    return torch.as_tensor(a, dtype=torch.float32)


# =============================================================================
# 1. GBM VOLATILITY (QLIKE) -> FHS
# =============================================================================

def _qlike_obj(f, dtrain):
    """QLIKE in terms of f = ln sigma^2:  y e^{-f} + f  (+ const).
    gradient = 1 - y e^{-f}; Hessian set to its expectation E[y e^{-f}] = 1
    (Fisher scoring), because the exact Hessian y e^{-f} is ~0 on quiet days
    and makes the Newton leaf values explode."""
    y = dtrain.get_label()
    return 1.0 - y * np.exp(-f), np.ones_like(f)


def _qlike_metric(f, dmat):
    return "qlike", qlike(dmat.get_label(), np.exp(f))


def _gbm_fit_predict(X, y, fit_rows, pred_rows, hp):
    """Fit on fit_rows (with inner early stopping) and return ln sigma^2
    for pred_rows. Base margin = ln of the mean training target."""
    (lo, hi) = fit_rows
    (a, b), (c, d) = inner_split(lo, hi)
    f0 = np.log(y[a:b].mean())

    def dm(r0, r1, label=True):
        m = xgb.DMatrix(X[r0:r1], label=y[r0:r1] if label else None)
        m.set_base_margin(np.full(r1 - r0, f0))
        return m

    params = {"max_depth": hp["max_depth"], "eta": hp["eta"],
              "min_child_weight": 50, "subsample": 0.8,
              "colsample_bytree": 0.8, "lambda": 1.0,
              "disable_default_eval_metric": 1, "seed": SEED, "nthread": 4}
    dtr, des = dm(a, b), dm(c, d)
    bst = xgb.train(params, dtr, num_boost_round=3000, obj=_qlike_obj,
                    custom_metric=_qlike_metric, evals=[(des, "es")],
                    early_stopping_rounds=100, verbose_eval=False)
    return bst.predict(dm(*pred_rows, label=False),
                       iteration_range=(0, bst.best_iteration + 1))


def gbm_vol(df, j0):
    print("\n[GBM] gradient-boosted volatility, QLIKE loss, target ln r^2_{t+1}")
    X = tree_inputs(df)
    y = df["r2_next"].values * SCALE ** 2
    tr, va = split_rows(df)

    best, res = tune(GRID_GBM, lambda hp: qlike(
        y[va[0]:va[1]], np.exp(_gbm_fit_predict(X, y, tr, va, hp))), "GBM")
    f = run_rolling(df, j0, lambda j, end: _gbm_fit_predict(
        X, y, (0, j), (j, end), best), "GBM")
    return vol_table(df, j0, np.exp(f)), res


# =============================================================================
# 2. LSTM VOLATILITY (QLIKE) -> FHS
# =============================================================================

class LSTMVol(torch.nn.Module):
    """LSTM over the last SEQ_LEN days (eqs. 29-33); variance = softplus of
    a linear read-out of the last hidden state (eq. 34), in percent^2."""

    def __init__(self, n_in, hidden):
        super().__init__()
        self.lstm = torch.nn.LSTM(n_in, hidden, batch_first=True)
        self.head = torch.nn.Linear(hidden, 1)

    def forward(self, x):
        h, _ = self.lstm(x)
        return torch.nn.functional.softplus(self.head(h[:, -1, :])).squeeze(-1) + 1e-3


def _qlike_torch(s2, y):
    return torch.mean(y / s2 + torch.log(s2))


def _lstm_fit_predict(Xraw, y, fit_rows, pred_rows, hp):
    """N_SEEDS LSTMs from different initialisations; the variance forecast
    is their average."""
    lo, hi = max(fit_rows[0], SEQ_LEN - 1), fit_rows[1]
    S = sequences(standardize(Xraw, lo, hi))
    (a, b), (c, d) = inner_split(lo, hi)
    preds = []
    for seed in range(SEED, SEED + N_SEEDS):
        torch.manual_seed(seed)
        model = LSTMVol(Xraw.shape[1], hp["hidden"])
        # Start the read-out at the mean training variance: softplus^{-1}(mean y).
        with torch.no_grad():
            m = float(y[a:b].mean())
            model.head.bias.fill_(np.log(np.expm1(m)))
        fit_torch(list(model.parameters()), model, _qlike_torch,
                  as_t(S[a:b]), as_t(y[a:b]), as_t(S[c:d]), as_t(y[c:d]),
                  seed=seed)
        with torch.no_grad():
            preds.append(model(as_t(S[pred_rows[0]:pred_rows[1]])).numpy())
    return np.mean(preds, axis=0).astype(float)


def lstm_vol(df, j0):
    print(f"\n[LSTM] LSTM volatility over the last {SEQ_LEN} days, QLIKE loss")
    X = nn_inputs(df)
    y = df["r2_next"].values * SCALE ** 2
    tr, va = split_rows(df)

    best, res = tune(GRID_LSTM, lambda hp: qlike(
        y[va[0]:va[1]], _lstm_fit_predict(X, y, tr, va, hp)), "LSTM")
    s2 = run_rolling(df, j0, lambda j, end: _lstm_fit_predict(
        X, y, (0, j), (j, end), best), "LSTM")
    return vol_table(df, j0, s2), res


# =============================================================================
# 3. QUANTILE GBM (direct VaR / ES)
# =============================================================================

def _qgbm_fit_predict(X, L, fit_rows, pred_rows, hp):
    """One multi-quantile booster (xgboost 'reg:quantileerror'): one output
    per level of Q_LEVELS, each trained with its pinball loss (eq. 25)."""
    (a, b), (c, d) = inner_split(*fit_rows)
    params = {"objective": "reg:quantileerror",
              "quantile_alpha": Q_LEVELS.tolist(), "eval_metric": "quantile",
              "max_depth": hp["max_depth"], "eta": 0.05,
              "min_child_weight": hp["min_child_weight"], "subsample": 0.8,
              "colsample_bytree": 0.8, "lambda": 1.0, "seed": SEED,
              "nthread": 4}
    dtr = xgb.DMatrix(X[a:b], label=L[a:b])
    des = xgb.DMatrix(X[c:d], label=L[c:d])
    bst = xgb.train(params, dtr, num_boost_round=3000, evals=[(des, "es")],
                    early_stopping_rounds=100, verbose_eval=False)
    Q = bst.predict(xgb.DMatrix(X[pred_rows[0]:pred_rows[1]]),
                    iteration_range=(0, bst.best_iteration + 1))
    return np.sort(Q.reshape(len(Q), -1), axis=1)


def quantile_gbm(df, j0):
    print(f"\n[QGBM] quantile gradient boosting, levels {np.round(Q_LEVELS, 4)}")
    X = tree_inputs(df)
    L = df["L_next"].values * SCALE
    tr, va = split_rows(df)

    best, res = tune(GRID_QGBM, lambda hp: pinball(
        L[va[0]:va[1]], _qgbm_fit_predict(X, L, tr, va, hp)), "QGBM")
    Q = run_rolling(df, j0, lambda j, end: _qgbm_fit_predict(
        X, L, (0, j), (j, end), best), "QGBM")
    n_cross = _count_crossings(Q)
    print(f"    quantile crossings repaired by sorting: {n_cross}")
    return rc.forecast_table(df, j0, quantiles_to_var_es(Q)), res


def _count_crossings(Q):
    ok = ~np.isnan(Q).any(axis=1)
    return int((np.diff(Q[ok], axis=1) < -1e-12).any(axis=1).sum())


# =============================================================================
# PLOT
# =============================================================================

def plot_var(tabs):
    """Test-period losses against the VaR 99% of each ML model."""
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
    path = rc.FIG_DIR / "ml_var99.png"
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
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)

    df = rc.load_clean()
    j0 = rc.first_origin(df)
    print(f"Origins: {df['date'].iloc[j0].date()} -> {df['date'].iloc[-1].date()}"
          f" ({len(df) - j0} forecasts); 2010-2017 with the model trained on "
          f"1990-2009, test with yearly refits from 1990-2017; backtest on "
          f"target days >= {rc.EVAL_START.date()}")

    tabs, tuning = {}, []
    for name, fn in [("GBM", gbm_vol), ("LSTM", lstm_vol),
                     ("QGBM", quantile_gbm)]:
        t0 = time.time()
        tabs[name], res = fn(df, j0)
        tuning.append(res)
        print(f"    [{name}] done in {time.time() - t0:.0f}s")

    print("\nSaving")
    for name, tab in tabs.items():
        rc.save_forecasts(tab, name)
    pd.concat(tuning, ignore_index=True).to_csv(
        rc.FORECAST_DIR / "ML_tuning.csv", index=False)

    # Same backtest days as the traditional models.
    ref = pd.read_parquet(rc.FORECAST_DIR / "HS.parquet")
    ref_days = tuple(ref.loc[ref["eval"], "target_date"])
    for name, tab in tabs.items():
        assert tuple(tab.loc[tab["eval"], "target_date"]) == ref_days, \
            f"{name} has different test days from HS"

    plot_var(tabs)

    trad = {k: pd.read_parquet(rc.FORECAST_DIR / f"{k}.parquet")
            for k in ("HS", "GJR", "HAR")}
    summary = rc.quick_summary({**trad, **tabs})
    with pd.option_context("display.width", 160,
                           "display.float_format", "{:.4f}".format):
        print("\nSANITY CHECK on the backtest days (formal tests come later)")
        print(summary.to_string(index=False))
    return tabs


if __name__ == "__main__":
    tabs = main()
