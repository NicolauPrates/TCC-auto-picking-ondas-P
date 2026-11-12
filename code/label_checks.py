# -*- coding: utf-8 -*-
"""
label_checks.py — checks on the time origin of the training labels.

Why this exists
---------------
The manual picks of the training set are times relative to the *trigger* of the
acquisition system, and many of them are negative. The data repository and the
paper that describes it (Guo, Vanorio & Ding 2024; 2025) define the trigger as
"one channel of the AE system being activated" when its waveform meets the user
criterion — a level of 0.5 V with positive slope — but do not say whether that
instant is common to every channel of an event or specific to each channel. The
two readings predict different things, and both can be tested on the raw
waveforms:

* per-channel trigger: every waveform crosses +0.5 V with positive slope at
  t = 0 (its own trigger), and its P onset cannot come after that crossing, so
  the picks would be <= 0;
* common trigger: only the channel that fired crosses the level at t = 0; the
  other channels of the same event may cross it at any time, or never, and
  their picks may be positive (later arrivals at farther sensors).

Three checks are run and recorded in one folder per execution, like every other
evaluation of the project:

1. trigger-level crossings of the raw waveforms around t = 0;
2. fraction of picks beyond the geometric bound d_max / V_P — the largest
   travel-time difference between two points of the specimen;
3. the window vs. whole-trace comparison restricted to the test waveforms whose
   pick lies inside the cropped window, computed from the saved predictions.

Usage
-----
    python label_checks.py          # all checks, figure and record
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from data_loader import DT, N_SAMPLES, T_START, load_cache
from run_logger import Run

OUTPUT_BASE = "evaluation"

# Acquisition and specimen (Guo, Vanorio & Ding 2025, Sect. 2)
TRIGGER_LEVEL_V = 0.5
SPECIMEN_LENGTH_MM = 49.45
SPECIMEN_DIAMETER_MM = 25.14

# P-wave velocity used for event location in Berea sandstone by the same
# laboratory (Ding, Clark & Vanorio 2023), plus two values for sensitivity.
VP_REFERENCE_KM_S = 3.151
VP_SENSITIVITY_KM_S = (2.5, 3.151, 4.0)

# Tolerances around t = 0 for "crosses the level at the trigger", in samples
# (0 = exact sample, 2 = +-0.2 us, 10 = +-1 us).
TOLERANCES = (0, 2, 10)
MAIN_TOL = 2

# Reference runs (see CLAUDE.md) and the cropped window of the window model
RUN_FULL = "2026-07-30_1936__full_trace"
RUN_WINDOW = "2026-11-07_1233__window_m30_60"
WINDOW_US = (-30.0, 60.0)
WINDOW_MARGIN_US = 2.0

I0 = int(round(-T_START / DT))   # index of t = 0 (sample 500)
CHUNK = 4000


# --------------------------------------------------------------------------- #
# 1. Trigger-level crossings
# --------------------------------------------------------------------------- #
def _up_crossings(x: np.ndarray, level: float) -> np.ndarray:
    """True at sample k when x[k-1] < level <= x[k] (positive slope)."""
    up = np.zeros(x.shape, dtype=bool)
    up[:, 1:] = (x[:, :-1] < level) & (x[:, 1:] >= level)
    return up


def trigger_crossings(waves: np.ndarray, level: float = TRIGGER_LEVEL_V) -> pd.DataFrame:
    """Per-waveform crossing statistics of the raw (volt) waveforms."""
    n = waves.shape[0]
    cols = {f"up_at_t0_tol{w}": np.zeros(n, bool) for w in TOLERANCES}
    cols.update({
        "down_at_t0": np.zeros(n, bool),      # -0.5 V, negative slope, +-MAIN_TOL
        "first_up_us": np.full(n, np.nan),
        "up_before_t0": np.zeros(n, bool),    # crossing earlier than -MAIN_TOL samples
        "max_v": np.zeros(n),
        "min_v": np.zeros(n),
    })
    for s in range(0, n, CHUNK):
        x = np.asarray(waves[s:s + CHUNK], dtype=np.float32)
        up = _up_crossings(x, level)
        down = np.zeros(x.shape, dtype=bool)
        down[:, 1:] = (x[:, :-1] > -level) & (x[:, 1:] <= -level)
        sl = slice(s, s + x.shape[0])
        for w in TOLERANCES:
            cols[f"up_at_t0_tol{w}"][sl] = up[:, I0 - w:I0 + w + 1].any(axis=1)
        cols["down_at_t0"][sl] = down[:, I0 - MAIN_TOL:I0 + MAIN_TOL + 1].any(axis=1)
        any_up = up.any(axis=1)
        first = np.where(any_up, up.argmax(axis=1), -1)
        cols["first_up_us"][sl] = np.where(first >= 0, T_START + first * DT, np.nan)
        cols["up_before_t0"][sl] = up[:, :I0 - MAIN_TOL].any(axis=1)
        cols["max_v"][sl] = x.max(axis=1)
        cols["min_v"][sl] = x.min(axis=1)
    return pd.DataFrame(cols)


def summarize_crossings(cr: pd.DataFrame, picks: np.ndarray) -> dict:
    n = len(cr)
    self_trig = cr[f"up_at_t0_tol{MAIN_TOL}"].to_numpy()
    first_at_t0 = np.abs(cr["first_up_us"].to_numpy()) <= MAIN_TOL * DT + 1e-6

    def _group(mask: np.ndarray, prefix: str) -> dict:
        p = picks[mask]
        if p.size == 0:
            return {f"{prefix}_n": 0}
        return {
            f"{prefix}_n": int(p.size),
            f"{prefix}_median_pick_us": float(np.median(p)),
            f"{prefix}_frac_pick_le_0": float((p <= 0).mean()),
            f"{prefix}_frac_pick_gt_0": float((p > 0).mean()),
            f"{prefix}_p01_pick_us": float(np.percentile(p, 1)),
            f"{prefix}_p99_pick_us": float(np.percentile(p, 99)),
        }

    out = {
        "n_waveforms": int(n),
        "trigger_level_v": TRIGGER_LEVEL_V,
        "frac_max_reaches_level": float((cr["max_v"] >= TRIGGER_LEVEL_V).mean()),
        "frac_never_reaches_level": float((cr["max_v"] < TRIGGER_LEVEL_V).mean()),
    }
    for w in TOLERANCES:
        out[f"frac_up_cross_at_t0_pm{w * DT:.1f}us"] = float(cr[f"up_at_t0_tol{w}"].mean())
    out.update({
        "frac_down_cross_at_t0_pm0.2us": float(cr["down_at_t0"].mean()),
        "frac_first_up_cross_at_t0_pm0.2us": float(first_at_t0.mean()),
        "frac_up_cross_before_t0": float(cr["up_before_t0"].mean()),
        "median_peak_v": float(np.median(cr["max_v"])),
    })
    out.update(_group(self_trig, "crossing_at_t0"))
    out.update(_group(~self_trig, "no_crossing_at_t0"))
    return out


# --------------------------------------------------------------------------- #
# 2. Geometric bound
# --------------------------------------------------------------------------- #
def max_distance_mm() -> float:
    """Largest distance between two points of the cylinder (its diagonal)."""
    return float(np.hypot(SPECIMEN_LENGTH_MM, SPECIMEN_DIAMETER_MM))


def geometric_bound(picks: np.ndarray) -> pd.DataFrame:
    d = max_distance_mm()
    rows = []
    for vp in VP_SENSITIVITY_KM_S:
        bound = d / vp                       # mm / (mm/us) = us
        above = picks > bound
        below = picks < -bound
        rows.append({
            "vp_km_s": vp,
            "bound_us": bound,
            "n_above": int(above.sum()),
            "frac_above": float(above.mean()),
            "n_below": int(below.sum()),
            "frac_below": float(below.mean()),
            "frac_outside": float((above | below).mean()),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 3. Window vs. whole trace on the same subset
# --------------------------------------------------------------------------- #
def window_vs_full(runs_dir: str = "runs") -> dict:
    cols = ["Waveform ID", "manual_pick_us", "cnn_error_us"]
    full = pd.read_csv(os.path.join(runs_dir, RUN_FULL, "test_predictions.csv"),
                       usecols=cols)
    win = pd.read_csv(os.path.join(runs_dir, RUN_WINDOW, "test_predictions.csv"),
                      usecols=cols)
    m = full.merge(win, on="Waveform ID", suffixes=("_full", "_win"), validate="1:1")
    if not np.allclose(m["manual_pick_us_full"], m["manual_pick_us_win"]):
        raise ValueError("The two runs were not evaluated on the same labels.")

    y = m["manual_pick_us_full"].to_numpy()
    ef = np.abs(m["cnn_error_us_full"].to_numpy())
    ew = np.abs(m["cnn_error_us_win"].to_numpy())
    a, b = WINDOW_US
    inside = (y >= a + WINDOW_MARGIN_US) & (y <= b - WINDOW_MARGIN_US)

    def _cmp(mask: np.ndarray, prefix: str) -> dict:
        win_better = ew[mask] < ef[mask]
        full_better = ef[mask] < ew[mask]
        return {
            f"{prefix}_n": int(mask.sum()),
            f"{prefix}_mae_full_us": float(ef[mask].mean()),
            f"{prefix}_mae_window_us": float(ew[mask].mean()),
            f"{prefix}_medae_full_us": float(np.median(ef[mask])),
            f"{prefix}_medae_window_us": float(np.median(ew[mask])),
            f"{prefix}_frac_window_better": float(win_better.mean()),
            f"{prefix}_frac_full_better": float(full_better.mean()),
            f"{prefix}_frac_ties": float((ew[mask] == ef[mask]).mean()),
        }

    out = {"runs_compared": f"{RUN_FULL} vs {RUN_WINDOW}",
           "inside_definition_us": f"[{a + WINDOW_MARGIN_US:g}, {b - WINDOW_MARGIN_US:g}]",
           "n_outside_window": int((~inside).sum())}
    out.update(_cmp(np.ones_like(inside), "all"))
    out.update(_cmp(inside, "inside"))
    return out


# --------------------------------------------------------------------------- #
# Figure and record
# --------------------------------------------------------------------------- #
def plot_picks_by_crossing(picks: np.ndarray, self_trig: np.ndarray, bound_us: float):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    groups = [(self_trig, "#c2185b", "crosses +0.5 V at t = 0"),
              (~self_trig, "#1f5fa8", "does not cross at t = 0")]

    ax = axes[0]
    bins = np.arange(-20, 20.25, 0.5)
    for mask, color, label in groups:
        ax.hist(picks[mask], bins=bins, histtype="step", lw=1.6, color=color,
                label=f"{label} (n = {mask.sum():,})")
    ax.axvline(0, color="k", ls="--", lw=1, label="trigger (t = 0)")
    ax.set_xlabel("Manual P pick (µs)")
    ax.set_ylabel("Count")
    ax.set_title("Zoom on [-20, +20] µs")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    bins = np.arange(-50, 140.5, 1.0)
    for mask, color, label in groups:
        ax.hist(picks[mask], bins=bins, histtype="step", lw=1.4, color=color, label=label)
    for s in (-1, 1):
        ax.axvline(s * bound_us, color="#555555", ls=":", lw=1.4,
                   label=f"±d_max/V_P = ±{bound_us:.1f} µs" if s > 0 else None)
    ax.set_yscale("log")
    ax.set_xlabel("Manual P pick (µs)")
    ax.set_title("Full range (log scale)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    fig.suptitle("Manual picks grouped by the trigger-level crossing of each waveform")
    fig.tight_layout()
    return fig


def _write_record(cross: dict, bound: pd.DataFrame, cmp: dict, fig) -> str:
    run = Run("label_checks", base=OUTPUT_BASE, verbose=False)
    for fmt in ("png", "pdf"):
        fig.savefig(os.path.join(run.figdir, f"T1_picks_by_trigger_crossing.{fmt}"),
                    dpi=300, format=fmt, bbox_inches="tight", facecolor="white")
    bound.to_csv(run.path("geometric_bound.csv"), index=False)

    run.section("SETUP", {
        "sources": "trigger level and specimen: Guo, Vanorio & Ding (2025); "
                   "V_P: Ding, Clark & Vanorio (2023)",
        "specimen_mm": f"L = {SPECIMEN_LENGTH_MM}, D = {SPECIMEN_DIAMETER_MM}",
        "d_max_mm": max_distance_mm(),
        "vp_reference_km_s": VP_REFERENCE_KM_S,
        "t0_index": I0,
        "crossing_tolerance_main_us": MAIN_TOL * DT,
        "files": "geometric_bound.csv, figures/T1_picks_by_trigger_crossing.*",
    })
    run.section("TRIGGER CROSSINGS", cross)
    ref = bound[np.isclose(bound["vp_km_s"], VP_REFERENCE_KM_S)].iloc[0]
    run.section("GEOMETRIC BOUND", {
        "bound_us_at_vp_reference": float(ref["bound_us"]),
        "n_picks_above_bound": int(ref["n_above"]),
        "frac_picks_above_bound": float(ref["frac_above"]),
        "n_picks_below_minus_bound": int(ref["n_below"]),
        "frac_picks_below_minus_bound": float(ref["frac_below"]),
        "frac_picks_outside_bound": float(ref["frac_outside"]),
    })
    run.section("WINDOW VS WHOLE TRACE (TEST)", cmp)
    run.save(status="completed")
    return run.dir


def main() -> str:
    import matplotlib
    matplotlib.use("Agg")

    waves, picks = load_cache()
    picks = np.asarray(picks, dtype=np.float64)
    if waves.shape[1] != N_SAMPLES:
        raise ValueError("Unexpected cache layout.")

    cr = trigger_crossings(waves)
    cross = summarize_crossings(cr, picks)
    bound = geometric_bound(picks)
    cmp = window_vs_full()
    fig = plot_picks_by_crossing(picks, cr[f"up_at_t0_tol{MAIN_TOL}"].to_numpy(),
                                 max_distance_mm() / VP_REFERENCE_KM_S)
    folder = _write_record(cross, bound, cmp, fig)

    print("== trigger crossings")
    for k, v in cross.items():
        print(f"  {k:<40} {v}")
    print("== geometric bound")
    print(bound.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("== window vs whole trace (test)")
    for k, v in cmp.items():
        print(f"  {k:<40} {v}")
    print(f"\nrecord: {os.path.abspath(folder)}")
    return folder


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__.split("\n")[1]).parse_args()
    main()
