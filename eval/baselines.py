"""Baseline predictors required by spec §5: no-change and simple S-curve extrapolation."""
from __future__ import annotations

import numpy as np


def no_change_baseline(eval_years: np.ndarray, obs_years: np.ndarray, obs_values: np.ndarray) -> np.ndarray:
    """Flat forecast anchored at the first observed non-NaN point."""
    mask = ~np.isnan(obs_values)
    if not mask.any():
        return np.full(len(eval_years), np.nan)
    y0 = float(obs_values[mask][0])
    return np.full(len(eval_years), y0, dtype=np.float64)


def simple_s_curve_extrapolation(
    eval_years: np.ndarray,
    obs_years: np.ndarray,
    obs_values: np.ndarray,
    fit_max_pen: float = 0.15,
) -> dict:
    """Fit 2-parameter logistic S-curve strictly on early pre-takeoff observations and extrapolate.

    Uses observations with 0 < p <= fit_max_pen (falling back to the earliest 2 strictly interior
    observations if fewer than 2 lie in (0, fit_max_pen]). This mirrors real-time forecasting
    before the inflection point is known.
    """
    mask = (~np.isnan(obs_values)) & (obs_values > 0.0) & (obs_values < 1.0)
    ys, vs = obs_years[mask], obs_values[mask]
    early = vs <= fit_max_pen
    if early.sum() >= 2:
        fy, fv = ys[early], vs[early]
    elif len(ys) >= 2:
        fy, fv = ys[:2], vs[:2]
    else:
        return {
            "pred": np.full(len(eval_years), np.nan),
            "t50": np.nan,
            "k": np.nan,
            "fit_years": [],
        }

    logits = np.log(fv / (1.0 - fv))
    slope, intercept = np.polyfit(fy, logits, 1)
    if slope <= 1e-6:
        slope = 1e-6
    t50 = float(-intercept / slope)
    z = np.clip(intercept + slope * eval_years, -40.0, 40.0)
    pred = 1.0 / (1.0 + np.exp(-z))
    return {
        "pred": pred,
        "t50": t50,
        "k": float(slope),
        "fit_years": [float(y) for y in fy],
    }


def mae(pred: np.ndarray, obs: np.ndarray) -> float:
    m = (~np.isnan(pred)) & (~np.isnan(obs))
    return float(np.mean(np.abs(pred[m] - obs[m]))) if m.any() else float("nan")


def rmse(pred: np.ndarray, obs: np.ndarray) -> float:
    m = (~np.isnan(pred)) & (~np.isnan(obs))
    return float(np.sqrt(np.mean((pred[m] - obs[m]) ** 2))) if m.any() else float("nan")


def crossing_year(years: np.ndarray, values: np.ndarray, level: float) -> float:
    """First linear-interpolated year where values cross upward past `level`."""
    m = ~np.isnan(values)
    ys, vs = years[m], values[m]
    if len(ys) < 2:
        return float("nan")
    for i in range(len(ys) - 1):
        if vs[i] <= level <= vs[i + 1] and vs[i + 1] > vs[i]:
            frac = (level - vs[i]) / (vs[i + 1] - vs[i])
            return float(ys[i] + frac * (ys[i + 1] - ys[i]))
    return float("nan")


def crossing_down_year(years: np.ndarray, values: np.ndarray, level: float, after_year: float = -1e9) -> float:
    """First linear-interpolated year after `after_year` where values cross downward below `level`."""
    m = (~np.isnan(values)) & (years >= after_year)
    ys, vs = years[m], values[m]
    if len(ys) < 2:
        return float("nan")
    for i in range(len(ys) - 1):
        if vs[i] >= level >= vs[i + 1] and vs[i] > vs[i + 1]:
            frac = (vs[i] - level) / (vs[i] - vs[i + 1])
            return float(ys[i] + frac * (ys[i + 1] - ys[i]))
    return float("nan")
