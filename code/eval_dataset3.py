"""
eval_dataset3.py
================
Applies the trained whole-trace CNN and the three classical pickers to the two
records of `dataset_3/` and draws them with every pick (figure E3).

Run with (ia_petroleo environment):
    & "C:\\Users\\Pinguim\\anaconda3\\envs\\ia_petroleo\\python.exe" eval_dataset3.py
    (optional: --run <run id under runs/>; default: the whole-trace reference)

The set
-------
Two active-transmission records of sample `R02` (Berea sandstone, L 70.0 mm,
D 38.06 mm) at axial / confining stress of 2 / 1 MPa and 40 / 39 MPa, saved by
the oscilloscope software as `.psdata` (read by `external_data.read_psdata`).
They come from the same laboratory and research project as `dataset_2/` and
share its acquisition format: 2,006 samples at 0.1 us, data starting at
~-0.1 us (no pre-trigger region), channel A = signal, channel B = trigger, and
an electrical transient at t ~ 0. Manual picks (in `dataset_3/labels.csv`, made
by an analyst other than the author): 30.41 us (2 MPa) and 25.86 us (40 MPa).

Configurations (same meaning as in `eval_external.py`)
------------------------------------------------------
A) DIRECT: the trace is placed on the training grid by its physical time.
B) DELAY-CORRECTED: the trace is shifted by the delta of `dataset_2/`
   (median dataset_2 pick - median training pick = 17.82 us). Unlike in
   `eval_external.py`, delta is NOT computed from the labels of the set being
   evaluated: the acquisition system is the same, so the dataset_2 calibration
   is reused, and the labels of `dataset_3/` enter only the error computation.

With two records there is no meaningful aggregate statistic (no bootstrap
interval, no correlation); the result is the per-record error of each method.
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

import external_data as ext
from baselines import pick_metrics
from eval_external import (GUARD_US, METHOD_STYLE, classical_on_external,
                           delay_correction, evaluate_models, load_models, load_runs)

DIRECTORY = "dataset_3"
OUTPUT = os.path.join("external_evaluation", "dataset_3")
REFERENCE_RUN = "2026-07-30_1936__full_trace"      # whole-trace reference model


def main(run_id: str = REFERENCE_RUN):
    os.makedirs(os.path.join(OUTPUT, "figures"), exist_ok=True)
    runs, models = load_models(load_runs(only=[run_id]))
    if not runs:
        raise SystemExit(f"model of run {run_id} could not be loaded")
    r = runs[0]
    window = ("whole trace" if r["crop_start_us"] is None
              else f"[{r['crop_start_us']:g}, {r['crop_end_us']:g}] us")
    print(f"model: {r['id']}  window={window}  norm={r['normalization']}  "
          f"source-test MAE={r['source_mae']:.3f} us")

    base = ext.load(DIRECTORY, verbose=True)
    true = base.picks
    checks = channel_checks(base)
    print("\nCHANNEL CHECKS")
    print(checks.to_string(float_format=lambda v: f"{v:.4g}"))
    checks.to_csv(os.path.join(OUTPUT, "channel_checks.csv"))

    # delta calibrated on dataset_2 (same acquisition system), not on these labels
    delta = delay_correction(ext.load("dataset_2", verbose=False).picks)
    print(f"delta for configuration B (from dataset_2): {delta:.2f} us")

    predA = evaluate_models(runs, models, 0.0, directory=DIRECTORY)[0][r["id"]]
    predB = evaluate_models(runs, models, delta, directory=DIRECTORY)[0][r["id"]]

    par = r["baselines"]
    cls = classical_on_external(base, par)

    methods = {"CNN A (direct)": predA, "CNN B (corrected)": predB, **cls}
    det = {"file": base.names, "manual_pick_us": true}
    for name, p in methods.items():
        det[f"{name}_us"] = p
        det[f"error_{name}_us"] = p - true
    per_trace = pd.DataFrame(det)
    per_trace.to_csv(os.path.join(OUTPUT, "predictions_per_trace.csv"), index=False)

    pd.set_option("display.width", 200)
    print("\nPICKS (us) AND ERRORS (pick - manual, us)")
    show = pd.DataFrame({"manual": true, **{k: v for k, v in methods.items()}},
                        index=[ext.short_label(n) for n in base.names])
    print(show.to_string(float_format=lambda v: f"{v:8.2f}"))
    err = show.drop(columns="manual").sub(show["manual"], axis=0)
    print(err.to_string(float_format=lambda v: f"{v:+8.2f}"))

    summary = {name: pick_metrics(p, true) for name, p in methods.items()}
    print("\nMAE and bias over the two records (us):")
    for name, m in summary.items():
        print(f"  {name:<20} MAE {m['mae_us']:7.2f}   bias {m['bias_us']:+7.2f}")

    make_figure(base, predA, predB, cls)
    write_record(base, r, delta, per_trace, summary, par, checks)
    return per_trace


def channel_checks(base) -> pd.DataFrame:
    """Which channel is the signal, and how strong the electrical transient is.

    * RMS of channel A in the 20 us after the manual pick over the RMS of its
      quiet segment (from the transient guard to 2 us before the pick);
    * mean of channel B after the guard (the trigger pulse stays high);
    * peak of channel A inside the transient (t < 3 us) over its peak after the
      guard, and whether the transient reaches the input range of the channel.
    """
    rows = {}
    for name, pick in zip(base.names, base.picks):
        d = ext.read_psdata(os.path.join(DIRECTORY, name))
        t, a = d["Channel A"]
        tb, b = d["Channel B"]
        quiet = a[(t > GUARD_US) & (t < pick - 2.0)]
        after = a[(t >= pick) & (t < pick + 20.0)]
        transient_peak = np.abs(a[t < 3.0]).max()
        rows[ext.short_label(name)] = {
            "rms_after_over_quiet": np.sqrt((after ** 2).mean() / (quiet ** 2).mean()),
            "channel_B_mean_V": b[tb > GUARD_US].mean(),
            "channel_A_range_V": d["range_V"]["Channel A"],
            "transient_peak_V": transient_peak,
            "signal_peak_V": np.abs(a[t > GUARD_US]).max(),
            "transient_over_signal_peak": transient_peak / np.abs(a[t > GUARD_US]).max(),
            "transient_at_full_scale": bool(transient_peak >= 0.999 * d["range_V"]["Channel A"]),
        }
    return pd.DataFrame(rows).T


# --------------------------------------------------------------------------- #
def make_figure(base, pA: np.ndarray, pB: np.ndarray, cls: dict) -> None:
    """E3: each record in full (left) and zoomed around the manual pick (right).

    Amplitudes are normalized by the peak after the transient guard, so the
    electrical transient at t ~ 0 (larger than the acoustic signal in the 2 MPa
    record) is clipped by the axis rather than shrinking the waveform. A pick
    outside a panel is written at its edge with its value.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3,
                         "font.size": 10, "savefig.bbox": "tight",
                         "savefig.facecolor": "white"})
    true = base.picks
    picks = [
        ("Manual", true, dict(color="crimson", lw=1.8)),
        ("CNN (A, direct)", pA, dict(color="#059669", lw=1.5, ls="--")),
        ("CNN (B, corrected)", pB, dict(color="#059669", lw=1.5, ls=":")),
        *[(name, cls[name], style) for name, style in METHOD_STYLE.items()],
    ]
    HALF_ZOOM = 8.0

    fig, axes = plt.subplots(len(base), 2, figsize=(13, 3.6 * len(base)),
                             gridspec_kw={"width_ratios": [1.6, 1]})
    axes = np.atleast_2d(axes)
    for i in range(len(base)):
        t, a = base.times[i], base.raw[i]
        y = a / max(np.abs(a[t > GUARD_US]).max(), 1e-12)
        for j, xlim in enumerate([(t[0] - 2.0, t[-1]),
                                  (true[i] - HALF_ZOOM, true[i] + HALF_ZOOM)]):
            ax = axes[i, j]
            ax.plot(t, y, lw=0.6 if j == 0 else 0.9, color="#334155")
            ax.axvspan(-1, 3, color="#94a3b8", alpha=0.25)
            n_off = 0
            for name, p, style in picks:
                v = float(p[i])
                if xlim[0] <= v <= xlim[1]:
                    ax.axvline(v, **style)
                else:
                    right = v > xlim[1]
                    ax.text(xlim[1] - 0.01 * (xlim[1] - xlim[0]) if right
                            else xlim[0] + 0.01 * (xlim[1] - xlim[0]),
                            0.95 - 0.09 * n_off,
                            f"{name} {'→' if right else '←'} {v:.1f} µs",
                            transform=ax.get_xaxis_transform(),
                            ha="right" if right else "left", va="top", fontsize=7,
                            color=style["color"], fontweight="bold")
                    n_off += 1
            ax.set_xlim(*xlim)
            if j == 0:
                ax.set_ylim(-1.15, 1.15)
                ax.set_ylabel("Normalized amplitude")
                ax.set_title(f"{ext.short_label(base.names[i])}: whole record",
                             fontsize=10)
            else:
                m = (t >= xlim[0]) & (t <= xlim[1])
                peak = np.abs(y[m]).max()
                ax.set_ylim(-1.1 * peak, 1.45 * peak)    # headroom for edge labels
                ax.set_title(f"Zoom around the manual pick ({true[i]:.2f} µs)",
                             fontsize=10)
                ax.text(0.015, 0.04, "\n".join(f"{name}: {float(p[i]):.2f} µs"
                                               for name, p, _ in picks),
                        transform=ax.transAxes, fontsize=7, va="bottom",
                        family="monospace",
                        bbox=dict(fc="white", ec="#cbd5e1", alpha=0.9))
    for ax in axes[-1]:
        ax.set_xlabel("Time (µs)")
    handles = [plt.Line2D([], [], label=name, **style) for name, _, style in picks]
    handles.append(plt.Rectangle((0, 0), 1, 1, color="#94a3b8", alpha=0.25,
                                 label="electrical transient"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles),
               fontsize=8.5, bbox_to_anchor=(0.5, -0.01))
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    figdir = os.path.join(OUTPUT, "figures")
    for f in ("png", "pdf"):
        fig.savefig(os.path.join(figdir, f"E3_dataset_3_traces.{f}"), dpi=300)
    plt.close(fig)
    print(f"figure saved to {os.path.abspath(figdir)}")


def write_record(base, r, delta, per_trace, summary, par, checks) -> None:
    """Self-describing record of this evaluation (summary.txt / summary.json)."""
    from run_logger import Run

    run = Run("dataset_3", base="external_evaluation", verbose=False)
    run.section("EXTERNAL SET", {
        "directory": DIRECTORY,
        "n_traces": len(base),
        "samples": f"R02 = {ext.SAMPLES['R02']}",
        "format": "PicoScope .psdata, channel A (signal), 2006 samples at 0.1 us",
        "picks_us": ", ".join(f"{p:.2f}" for p in base.picks),
        "fabricated_grid_fraction": base.filled_fraction,
    })
    run.section("MODEL", {
        "run": r["id"],
        "crop_start_us": r["crop_start_us"],
        "crop_end_us": r["crop_end_us"],
        "normalization": r["normalization"],
        "source_test_mae_us": r["source_mae"],
    })
    run.section("CONFIGURATIONS", {
        "A": "direct, delta = 0",
        "B": "delta calibrated on dataset_2 (not on these labels)",
        "delta_us": delta,
        "classical_guard_us": GUARD_US,
        "classical_parameters": (f"sta={par['par_sta_us']} lta={par['par_lta_us']} "
                                 f"thr={par['par_threshold']} "
                                 f"refine={par['par_refine_us']}"),
    })
    for label, row in checks.iterrows():
        run.section(f"CHANNELS {label}", {c: (bool(v) if isinstance(v, (bool, np.bool_))
                                             else float(v)) for c, v in row.items()})
    for _, row in per_trace.iterrows():
        label = ext.short_label(row["file"])
        run.section(f"PICKS {label}", {
            c: float(v) for c, v in row.items() if c != "file"
        })
    run.section("OVER THE TWO RECORDS", {
        f"{name} mae_us": m["mae_us"] for name, m in summary.items()
    } | {
        f"{name} bias_us": m["bias_us"] for name, m in summary.items()
    })
    run.save(status="completed")
    print(f"record written to {run.path('summary.txt')}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="External test on dataset_3 (R02).")
    ap.add_argument("--run", default=REFERENCE_RUN, help="run id under runs/")
    main(ap.parse_args().run)
