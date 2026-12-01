"""Small-sample forecasting of annual aggregate series, with rolling-origin backtests.

All models work on log levels, so intervals are asymmetric in levels and never negative.
With 10-14 annual observations, intervals are the point: forecasts are reported as ranges.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.exponential_smoothing.ets import ETSModel


def _naive(y: np.ndarray, h: int, alpha: float):
    resid = np.diff(y)
    s = resid.std(ddof=1) if len(resid) > 1 else 0.0
    steps = np.arange(1, h + 1)
    mean = np.repeat(y[-1], h)
    z = stats.norm.ppf(1 - alpha / 2)
    return mean, mean - z * s * np.sqrt(steps), mean + z * s * np.sqrt(steps)


def _drift(y: np.ndarray, h: int, alpha: float):
    n = len(y)
    d = np.diff(y)
    slope = d.mean()
    s = (d - slope).std(ddof=1) if n > 2 else 0.0
    steps = np.arange(1, h + 1)
    mean = y[-1] + slope * steps
    se = s * np.sqrt(steps * (1 + steps / (n - 1)))
    z = stats.norm.ppf(1 - alpha / 2)
    return mean, mean - z * se, mean + z * se


def _damped(y: np.ndarray, h: int, alpha: float):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = ETSModel(pd.Series(y), error="add", trend="add", damped_trend=True).fit(disp=False)
        fr = m.get_prediction(start=len(y), end=len(y) + h - 1).summary_frame(alpha=alpha)
    return fr["mean"].values, fr["pi_lower"].values, fr["pi_upper"].values


def _linear(y: np.ndarray, h: int, alpha: float):
    n = len(y)
    t = np.arange(n)
    b, a = np.polyfit(t, y, 1)
    resid = y - (a + b * t)
    s = np.sqrt((resid ** 2).sum() / (n - 2))
    tf = np.arange(n, n + h)
    mean = a + b * tf
    se = s * np.sqrt(1 + 1 / n + (tf - t.mean()) ** 2 / ((t - t.mean()) ** 2).sum())
    q = stats.t.ppf(1 - alpha / 2, n - 2)
    return mean, mean - q * se, mean + q * se


MODELS = {"naive": _naive, "drift": _drift, "damped_trend": _damped, "linear_trend": _linear}


def backtest(series: pd.Series, min_train: int = 6, horizon: int = 2) -> pd.DataFrame:
    """Rolling-origin evaluation. Returns MAPE (%) by model and horizon on the level scale."""
    y = np.log(series.values.astype(float))
    rows = []
    for origin in range(min_train, len(y)):
        for name, fn in MODELS.items():
            h = min(horizon, len(y) - origin)
            mean, _, _ = fn(y[:origin], h, 0.2)
            for step in range(h):
                actual = np.exp(y[origin + step])
                pred = np.exp(mean[step])
                rows.append({"model": name, "h": step + 1, "origin": int(series.index[origin - 1]),
                             "ape": abs(pred - actual) / actual * 100})
    bt = pd.DataFrame(rows)
    return bt.groupby(["model", "h"])["ape"].agg(["mean", "count"]).rename(
        columns={"mean": "mape", "count": "n_forecasts"}).reset_index()


def forecast(series: pd.Series, model: str, h: int = 3) -> pd.DataFrame:
    y = np.log(series.values.astype(float))
    m80, l80, u80 = MODELS[model](y, h, 0.2)
    _, l95, u95 = MODELS[model](y, h, 0.05)
    years = np.arange(series.index.max() + 1, series.index.max() + 1 + h)
    return pd.DataFrame({"year": years, "mean": np.exp(m80), "lo80": np.exp(l80), "hi80": np.exp(u80),
                         "lo95": np.exp(l95), "hi95": np.exp(u95), "model": model})
