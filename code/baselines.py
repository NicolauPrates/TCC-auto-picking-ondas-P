"""
baselines.py
============
Classical (non-neural) first-arrival pickers, to serve as a baseline for
comparison against the CNN.

Why this matters for the thesis
-------------------------------
Reporting "the CNN reached a MAE of X us" in isolation says nothing: the reader
cannot tell whether X is good. The question the committee will ask is *"how much
of that did classical statistics already solve?"*. The two methods below are the
standards of the automatic-picking literature and run without any training —
they quantify the real gain brought by deep learning.

Implemented methods
-------------------
1. STA/LTA (Short-Term Average / Long-Term Average)
   Ratio between the mean energy in a short window and in a long window, both
   ending at the current sample. When the wavefront arrives, the short window
   "fills" with energy before the long one and the ratio spikes. The pick is the
   first sample at which the ratio crosses a threshold. It is fast and robust,
   but biased: the ratio only crosses the threshold AFTER enough energy has
   entered the short window, so the pick tends to lag the true onset.

2. AIC (Akaike Information Criterion, Maeda 1985 formulation)
   Treats the trace as two distinct autoregressive series — noise before the
   arrival, signal after — and searches for the split point k that minimizes

       AIC(k) = k*log(var(x[:k])) + (n-k-1)*log(var(x[k:]))

   It uses neither a threshold nor a window parameter, and is precise at
   localizing the onset. In exchange it is fragile when applied to the whole
   trace: any transient before the P wave creates a spurious global minimum.

3. HYBRID STA/LTA -> AIC  (the strong baseline, and standard practice)
   Uses STA/LTA for a coarse, robust estimate, then refines with AIC in a narrow
   window around it. It combines the robustness of the former with the precision
   of the latter, and it is this one that the CNN should be compared against.

All functions are vectorized over batches (B, n) via cumulative sums — O(n) cost
per trace, viable for the ~7.4k traces of the test set.
"""

from __future__ import annotations

import numpy as np

from data_loader import DT, T_START

_EPS = 1e-12


# --------------------------------------------------------------------------- #
# Utilities
# --------------------------------------------------------------------------- #
def _trailing_mean(c: np.ndarray, length: int) -> np.ndarray:
    """Causal moving average (window ending at i) from a cumsum.

    `c` is the cumsum with a leading zero, shape (B, n+1). Returns (B, n).
    The first `length-1` positions use a truncated window (smaller divisor),
    which avoids discarding the start of the trace.
    """
    b, n1 = c.shape
    n = n1 - 1
    idx = np.arange(n)
    lo = np.maximum(0, idx - length + 1)
    div = (idx - lo + 1).astype(np.float64)
    return (c[:, 1:] - c[:, lo]) / div


def _as_2d(x: np.ndarray) -> tuple[np.ndarray, bool]:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        return x[None, :], True
    return x, False


def idx_to_us(idx: np.ndarray, t0: float = T_START, dt: float = DT) -> np.ndarray:
    """Convert a sample index to absolute time in microseconds."""
    return t0 + np.asarray(idx, dtype=np.float64) * dt


# --------------------------------------------------------------------------- #
# 1. STA/LTA
# --------------------------------------------------------------------------- #
def sta_lta_ratio(
    x: np.ndarray,
    sta_us: float = 1.0,
    lta_us: float = 10.0,
    dt: float = DT,
) -> np.ndarray:
    """STA/LTA ratio over the energy characteristic function (x^2)."""
    x2d, _ = _as_2d(x)
    n_sta = max(1, int(round(sta_us / dt)))
    n_lta = max(n_sta + 1, int(round(lta_us / dt)))

    cf = x2d ** 2                                     # characteristic function
    c = np.concatenate([np.zeros((cf.shape[0], 1)), np.cumsum(cf, axis=1)], axis=1)
    sta = _trailing_mean(c, n_sta)
    lta = _trailing_mean(c, n_lta)
    return sta / np.maximum(lta, _EPS)


def sta_lta_pick(
    x: np.ndarray,
    sta_us: float = 1.0,
    lta_us: float = 10.0,
    threshold: float = 3.0,
    dt: float = DT,
    t0: float = T_START,
    guard_us: float = 2.0,
) -> np.ndarray:
    """Pick by first threshold crossing. Returns times in us.

    `guard_us` ignores the initial stretch of the trace, where the LTA has not
    yet accumulated enough statistics and the ratio is numerically unstable.

    If no sample crosses the threshold, it falls back to the argmax of the
    ratio — this way the function always returns a pick (a fair comparison
    cannot simply omit the hard cases).
    """
    x2d, was1d = _as_2d(x)
    r = sta_lta_ratio(x2d, sta_us, lta_us, dt)

    guard = max(1, int(round(guard_us / dt)))
    r_masked = r.copy()
    r_masked[:, :guard] = 0.0

    over = r_masked > threshold
    any_over = over.any(axis=1)
    first = np.argmax(over, axis=1)                   # first True
    fallback = np.argmax(r_masked, axis=1)            # no crossing
    idx = np.where(any_over, first, fallback)

    out = idx_to_us(idx, t0, dt)
    return out[0] if was1d else out


# --------------------------------------------------------------------------- #
# 2. AIC
# --------------------------------------------------------------------------- #
def aic_curve(x: np.ndarray) -> np.ndarray:
    """Maeda's AIC curve, vectorized. Edges receive +inf (never win)."""
    x2d, _ = _as_2d(x)
    b, n = x2d.shape

    z = np.zeros((b, 1))
    s1 = np.concatenate([z, np.cumsum(x2d, axis=1)], axis=1)
    s2 = np.concatenate([z, np.cumsum(x2d ** 2, axis=1)], axis=1)

    k = np.arange(1, n - 1, dtype=np.float64)          # valid split points
    n1 = k
    n2 = n - k

    m1 = s1[:, 1:n - 1] / n1
    v1 = s2[:, 1:n - 1] / n1 - m1 ** 2
    m2 = (s1[:, -1:] - s1[:, 1:n - 1]) / n2
    v2 = (s2[:, -1:] - s2[:, 1:n - 1]) / n2 - m2 ** 2

    v1 = np.maximum(v1, _EPS)
    v2 = np.maximum(v2, _EPS)
    aic = k * np.log(v1) + (n - k - 1) * np.log(v2)

    full = np.full((b, n), np.inf)
    full[:, 1:n - 1] = aic
    return full


def aic_pick(
    x: np.ndarray,
    dt: float = DT,
    t0: float = T_START,
) -> np.ndarray:
    """AIC applied to the whole trace. Returns times in us."""
    x2d, was1d = _as_2d(x)
    idx = np.argmin(aic_curve(x2d), axis=1)
    out = idx_to_us(idx, t0, dt)
    return out[0] if was1d else out


# --------------------------------------------------------------------------- #
# 3. Hybrid STA/LTA -> AIC
# --------------------------------------------------------------------------- #
def hybrid_pick(
    x: np.ndarray,
    sta_us: float = 1.0,
    lta_us: float = 10.0,
    threshold: float = 3.0,
    refine_us: float = 10.0,
    dt: float = DT,
    t0: float = T_START,
    guard_us: float = 2.0,
) -> np.ndarray:
    """STA/LTA for coarse localization + AIC for local refinement.

    `refine_us` is the half-length of the refinement window around the coarse
    pick. It must be wide enough to contain the true onset (STA/LTA lags), but
    narrow enough that AIC is not attracted by other transients.
    """
    x2d, was1d = _as_2d(x)
    b, n = x2d.shape

    coarse_us = sta_lta_pick(x2d, sta_us, lta_us, threshold, dt, t0, guard_us)
    coarse_idx = np.round((coarse_us - t0) / dt).astype(int)

    half = max(2, int(round(refine_us / dt)))
    width = 2 * half
    # refinement window, shifted backwards: STA/LTA errs by delaying the pick
    start = np.clip(coarse_idx - int(1.5 * half), 0, n - width)

    rows = np.arange(b)[:, None]
    cols = start[:, None] + np.arange(width)[None, :]
    sub = x2d[rows, cols]                              # (B, width)

    local = np.argmin(aic_curve(sub), axis=1)
    idx = start + local

    out = idx_to_us(idx, t0, dt)
    return out[0] if was1d else out


# --------------------------------------------------------------------------- #
# Metrics and tuning
# --------------------------------------------------------------------------- #
def pick_metrics(y_pred: np.ndarray, y_true: np.ndarray) -> dict:
    """The same metrics used for the CNN, for a direct comparison.

    mae_us     mean absolute error (us)
    mse_us2    mean squared error (us^2) — penalizes large errors quadratically
    rmse_us    sqrt(MSE), back in us; the gap RMSE - MAE measures the tail weight
    medae_us   median absolute error (us) — the typical error, immune to the tail
    bias_us    mean signed error (us); positive = picks too late
    r2         coefficient of determination, 1 - SS_res / SS_tot, with SS_tot
               taken around the mean of the true picks. R2 = 1 is perfect, 0 is
               no better than always predicting that mean, and NEGATIVE means
               worse than that constant. It is relative to the spread of the
               labels: on a set whose picks barely vary (the external test, a
               0.71 us range) even a small error drives R2 strongly negative.
    acc_*us    fraction of picks within the tolerance

    MAPE is deliberately absent: the picks are times relative to the trigger,
    so many are negative or close to zero and a percentage error is undefined.
    """
    yt = np.asarray(y_true, np.float64)
    err = np.asarray(y_pred, np.float64) - yt
    a = np.abs(err)
    mse = float((err ** 2).mean())
    ss_tot = float(((yt - yt.mean()) ** 2).sum())
    return {
        "mae_us": float(a.mean()),
        "mse_us2": mse,
        "rmse_us": float(np.sqrt(mse)),
        "medae_us": float(np.median(a)),
        "bias_us": float(err.mean()),
        "r2": float(1.0 - (err ** 2).sum() / ss_tot) if ss_tot > 0 else float("nan"),
        "acc_0p5us": float((a <= 0.5).mean()),
        "acc_1us": float((a <= 1.0).mean()),
        "acc_2us": float((a <= 2.0).mean()),
        "acc_5us": float((a <= 5.0).mean()),
    }


def tune_sta_lta(
    x: np.ndarray,
    y_true: np.ndarray,
    sta_grid=(0.5, 1.0, 2.0, 3.0),
    lta_grid=(5.0, 10.0, 20.0, 30.0),
    thr_grid=(2.0, 3.0, 5.0, 8.0),
    dt: float = DT,
    t0: float = T_START,
    objective: str = "mae_us",
    verbose: bool = True,
) -> tuple[dict, list]:
    """Grid search over the STA/LTA parameters.

    IMPORTANT: run this on the VALIDATION set, never on the test set. Tuning the
    baseline's parameters on the test set would unduly favour it and invalidate
    the comparison — the same methodological care taken with the CNN.
    """
    results = []
    best = None
    for sta in sta_grid:
        for lta in lta_grid:
            if lta <= sta * 2:
                continue
            for thr in thr_grid:
                p = sta_lta_pick(x, sta, lta, thr, dt, t0)
                m = pick_metrics(p, y_true)
                row = {"sta_us": sta, "lta_us": lta, "threshold": thr, **m}
                results.append(row)
                if best is None or row[objective] < best[objective]:
                    best = row
    if verbose and best is not None:
        print(f"  best STA/LTA: sta={best['sta_us']} lta={best['lta_us']} "
              f"thr={best['threshold']} -> {objective}={best[objective]:.3f}")
    return best, results


def tune_hybrid(
    x: np.ndarray,
    y_true: np.ndarray,
    sta_us: float,
    lta_us: float,
    threshold: float,
    refine_grid=(3.0, 5.0, 8.0, 12.0, 20.0),
    dt: float = DT,
    t0: float = T_START,
    objective: str = "mae_us",
    verbose: bool = True,
) -> tuple[dict, list]:
    """Tune only the width of the AIC refinement window (on validation)."""
    results, best = [], None
    for r in refine_grid:
        p = hybrid_pick(x, sta_us, lta_us, threshold, r, dt, t0)
        m = pick_metrics(p, y_true)
        row = {"refine_us": r, **m}
        results.append(row)
        if best is None or row[objective] < best[objective]:
            best = row
    if verbose and best is not None:
        print(f"  best AIC refinement: refine_us={best['refine_us']} -> "
              f"{objective}={best[objective]:.3f}")
    return best, results
