"""Thesis versions of the multi-panel figures, redrawn from saved results.

The committee asked for the learning curves, the error diagnosis and the method
comparison to be laid out in one column, so that each panel can be read at the
size of the page, and for the 16 external traces to go on a landscape page.
This script redraws those figures from files that earlier runs already saved;
it loads no model and computes no new result:

    runs/<run>/history.csv                          learning curves
    runs/<run>/test_predictions.csv                 error diagnosis, comparison
    external_evaluation/dataset_2/predictions_per_trace.csv  external figures
    dataset_2/                                      raw external traces

Figures are sized to the text width of the thesis (160 mm), so the font sizes
set here are the sizes printed on the page.

Changes from the earlier versions:
- learning curves: three stacked panels (Huber loss, MAE, validation hit rate),
  with a dashed line at the best validation epoch on all three;
- method comparison: the error boxes are computed on the unclipped errors and
  the axis is limited to +-5 us; a box that lies entirely outside the axis (AIC)
  is reported by an arrow with its median and quartiles, instead of being
  flattened at the edge as it was when the errors were clipped before the box
  statistics were computed.

Usage:  python thesis_figures.py
Output: figures/thesis/<name>.{png,pdf}
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import external_data as ext

RUNS = "runs"
WHOLE = "2026-07-30_1936__full_trace"
WINDOW = "2026-11-07_1233__window_m30_60"
EXTERNAL = os.path.join("external_evaluation", "dataset_2")
OUT = os.path.join("figures", "thesis")

TEXT_WIDTH_IN = 160 / 25.4          # text width of the thesis
TEXT_HEIGHT_LANDSCAPE_IN = 240 / 25.4

TRAIN_COLOR, VAL_COLOR = "#2b6cb0", "#dd6b20"
BEST_COLOR = "#4a5568"
HIT_COLORS = {"0p5us": "#2b6cb0", "1us": "#dd6b20", "2us": "#2f855a"}
METHOD_COLORS = {
    "STA/LTA": "#2b6cb0",
    "AIC (whole trace)": "#7c3aed",
    "Hybrid STA/LTA→AIC": "#d97706",
    "CNN 1-D (this work)": "#059669",
}
# classical picks in the external figure (same styles as eval_external.py)
EXT_STYLE = {
    "STA/LTA": dict(color="#2b6cb0", ls="-.", lw=1.0),
    "AIC": dict(color="#7c3aed", ls=":", lw=1.2),
    "Hybrid": dict(color="#d97706", ls=(0, (3, 1, 1, 1, 1, 1)), lw=1.1),
}

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.grid": True, "grid.alpha": 0.3, "savefig.bbox": "tight",
    "savefig.facecolor": "white", "figure.dpi": 110,
})


def save(fig, name: str) -> None:
    os.makedirs(OUT, exist_ok=True)
    for fmt in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{fmt}"), dpi=300)
    plt.close(fig)
    print(f"saved {os.path.join(OUT, name)}.{{png,pdf}}")


# --------------------------------------------------------------------------- #
def learning_curves(run: str, name: str) -> None:
    h = pd.read_csv(os.path.join(RUNS, run, "history.csv"))
    ep = h["epoch"].to_numpy() + 1
    best = int(np.argmin(h["val_mae_us"].to_numpy()))
    best_ep, best_mae = int(ep[best]), float(h["val_mae_us"].iloc[best])

    fig, ax = plt.subplots(3, 1, figsize=(TEXT_WIDTH_IN, 7.4), sharex=True)
    ax[0].plot(ep, h["loss"], color=TRAIN_COLOR, lw=1.4, label="training")
    ax[0].plot(ep, h["val_loss"], color=VAL_COLOR, lw=1.4, label="validation")
    ax[0].set(ylabel="Huber loss", title="Huber loss")

    ax[1].plot(ep, h["mae_us"], color=TRAIN_COLOR, lw=1.4, label="training")
    ax[1].plot(ep, h["val_mae_us"], color=VAL_COLOR, lw=1.4, label="validation")
    ax[1].set(ylabel="MAE (µs)", title="Mean absolute error")

    for key, label in (("0p5us", "0.5"), ("1us", "1"), ("2us", "2")):
        ax[2].plot(ep, h[f"val_acc_{key}"], color=HIT_COLORS[key], lw=1.4,
                   label=f"within ±{label} µs")
    ax[2].set(ylabel="Fraction of waveforms", ylim=(0, 1), xlabel="Epoch",
              title="Validation hit rate")

    for a in ax:
        a.axvline(best_ep, color=BEST_COLOR, ls="--", lw=1.1)
    # the dashed line is labelled once, in the MAE panel
    ax[1].plot([], [], color=BEST_COLOR, ls="--", lw=1.1,
               label=f"best epoch ({best_ep}, validation MAE "
                     f"{best_mae:.3f} µs)")
    ax[0].legend(loc="upper right", framealpha=1)
    ax[1].legend(loc="upper right", framealpha=1)
    ax[2].legend(loc="lower right", ncol=3, framealpha=1)
    ax[2].set_xlim(0.5, ep[-1] + 0.5)
    fig.tight_layout(h_pad=0.8)
    save(fig, name)


# --------------------------------------------------------------------------- #
def error_diagnosis(run: str, name: str) -> None:
    p = pd.read_csv(os.path.join(RUNS, run, "test_predictions.csv"))
    y, yhat = p["manual_pick_us"].to_numpy(), p["cnn_pick_us"].to_numpy()
    err = yhat - y

    fig, ax = plt.subplots(3, 1, figsize=(TEXT_WIDTH_IN, 8.6))
    lim = [min(y.min(), yhat.min()) - 3, max(y.max(), yhat.max()) + 3]
    ax[0].scatter(y, yhat, s=4, alpha=0.2, color="#2b6cb0", edgecolors="none")
    ax[0].plot(lim, lim, "k--", lw=0.9, label="y = x")
    ax[0].set(title="Predicted versus manual pick", xlabel="Manual pick (µs)",
              ylabel="CNN pick (µs)", xlim=lim, ylim=lim)
    ax[0].legend(loc="upper left")

    ax[1].hist(err, bins=200, range=(-10, 10), color="#2b6cb0")
    ax[1].axvline(0, color="k", ls="--", lw=0.9)
    ax[1].set(title=f"Distribution of the error (MAE = {np.mean(np.abs(err)):.3f} "
                    "µs), clipped to ±10 µs",
              xlabel="Predicted − manual (µs)", ylabel="Number of waveforms",
              xlim=(-10, 10))

    ax[2].scatter(y, np.abs(err), s=4, alpha=0.2, color="#c53030",
                  edgecolors="none")
    ax[2].set(title="Absolute error versus manual pick",
              xlabel="Manual pick (µs)", ylabel="|Error| (µs)",
              yscale="log", xlim=lim)
    fig.tight_layout(h_pad=1.0)
    save(fig, name)


# --------------------------------------------------------------------------- #
def method_comparison(run: str, name: str) -> None:
    p = pd.read_csv(os.path.join(RUNS, run, "test_predictions.csv"))
    y = p["manual_pick_us"].to_numpy()
    errors = {
        "STA/LTA": p["stalta_pick_us"].to_numpy() - y,
        "AIC (whole trace)": p["aic_pick_us"].to_numpy() - y,
        "Hybrid STA/LTA→AIC": p["hybrid_pick_us"].to_numpy() - y,
        "CNN 1-D (this work)": p["cnn_pick_us"].to_numpy() - y,
    }
    names = list(errors)
    ticks = [n.replace(" ", "\n", 1) for n in names]

    fig, ax = plt.subplots(3, 1, figsize=(TEXT_WIDTH_IN, 9.0))

    tol = np.linspace(0, 5, 501)
    for n, e in errors.items():
        ae = np.sort(np.abs(e))
        frac = np.searchsorted(ae, tol, side="right") / len(ae)
        ax[0].plot(tol, frac, lw=1.6, color=METHOD_COLORS[n], label=n)
    ax[0].axvline(1.0, color="k", ls=":", lw=0.8)
    ax[0].set(title="Cumulative hit rate", xlabel="Tolerance on |error| (µs)",
              ylabel="Fraction of waveforms", xlim=(0, 5), ylim=(0, 1))
    ax[0].legend(loc="center right")

    x = np.arange(len(names))
    bw = 0.38
    mae = [np.mean(np.abs(errors[n])) for n in names]
    medae = [np.median(np.abs(errors[n])) for n in names]
    ax[1].bar(x - bw / 2, mae, bw, label="MAE", color="#94a3b8")
    ax[1].bar(x + bw / 2, medae, bw, label="MedAE", color="#0f766e")
    for xi, (a, m) in enumerate(zip(mae, medae)):
        ax[1].text(xi - bw / 2, a * 1.12, f"{a:.2f}", ha="center", fontsize=7.5)
        ax[1].text(xi + bw / 2, m * 1.12, f"{m:.2f}", ha="center", fontsize=7.5)
    ax[1].set(title="MAE and MedAE (logarithmic scale)", ylabel="µs",
              yscale="log", ylim=(0.1, 300), xticks=x)
    ax[1].set_xticklabels(ticks)
    ax[1].legend(loc="upper right")

    # boxes from the unclipped errors; the axis, not the data, is limited
    YL = 5.0
    data = [errors[n] for n in names]
    bp = ax[2].boxplot(data, showfliers=False, patch_artist=True, widths=0.55,
                       whis=(5, 95))
    for patch, n in zip(bp["boxes"], names):
        patch.set_facecolor(METHOD_COLORS[n])
        patch.set_alpha(0.65)
    for med in bp["medians"]:
        med.set_color("black")
    ax[2].axhline(0, color="k", ls="--", lw=0.8)
    ax[2].set_ylim(-YL, YL)
    for i, n in enumerate(names, start=1):
        q1, q2, q3 = np.percentile(errors[n], [25, 50, 75])
        if q1 > YL:                      # whole box above the axis
            ax[2].annotate("", xy=(i + 0.2, YL * 0.98), xytext=(i + 0.2, YL * 0.6),
                           arrowprops=dict(arrowstyle="->", color="black",
                                           lw=1.2))
            ax[2].text(i, -2.4,
                       f"box above the axis:\nmedian {q2:+.1f} µs,\n"
                       f"quartiles {q1:+.1f} and {q3:+.1f} µs",
                       ha="center", va="center", fontsize=7.5,
                       bbox=dict(boxstyle="round,pad=0.3", fc="white",
                                 ec="#cbd5e0"))
    ax[2].set(title="Distribution of the error (box: quartiles; whiskers: "
                    "5th and 95th percentiles)",
              ylabel="Predicted − manual (µs)",
              xticks=np.arange(1, len(names) + 1))
    ax[2].set_xticklabels(ticks)
    fig.tight_layout(h_pad=1.0)
    save(fig, name)


# --------------------------------------------------------------------------- #
def _external_predictions():
    base = ext.load("dataset_2", verbose=False)
    pred = pd.read_csv(os.path.join(EXTERNAL, "predictions_per_trace.csv"))
    pred = pred.set_index("file").loc[base.names]
    run_tag = "CNN_full_trace_2026-07-30"
    return base, pred, pred[f"{run_tag}_A_us"].to_numpy(), \
        pred[f"{run_tag}_B_us"].to_numpy()


def external_traces(name: str) -> None:
    base, pred, pA, pB = _external_predictions()
    true = base.picks
    xlim = (-2.0, 45.0)

    fig, axes = plt.subplots(4, 4, figsize=(TEXT_HEIGHT_LANDSCAPE_IN, 5.6),
                             sharex=True)
    for i, ax in enumerate(axes.ravel()):
        t, a = base.times[i], base.raw[i]
        ax.plot(t, a / max(np.abs(a).max(), 1e-9), lw=0.45, color="#334155")
        ax.axvspan(-1, 3, color="#94a3b8", alpha=0.3, lw=0)
        ax.axvline(true[i], color="crimson", lw=1.4)
        ax.axvline(pA[i], color="#059669", lw=1.3, ls="--")
        ax.axvline(pB[i], color="#059669", lw=1.3, ls=":")
        n_off = 0
        for method, style in EXT_STYLE.items():
            pk = float(pred[f"{method}_us"].iloc[i])
            if xlim[0] <= pk <= xlim[1]:
                ax.axvline(pk, **style)
            else:
                right = pk > xlim[1]
                ax.text(xlim[1] - 0.6 if right else xlim[0] + 0.6,
                        0.95 - 0.16 * n_off,
                        f"{method} {'→' if right else '←'} {pk:.0f} µs",
                        transform=ax.get_xaxis_transform(),
                        ha="right" if right else "left", va="top", fontsize=6,
                        color=style["color"], fontweight="bold")
                n_off += 1
        ax.set_xlim(*xlim)
        ax.set_ylim(-1.1, 1.1)
        ax.set_title(f"{ext.short_label(base.names[i])} ({true[i]:.2f} µs)",
                     fontsize=7)
        ax.tick_params(labelsize=6.5)
        ax.set_yticks([-1, 0, 1])
        ax.grid(alpha=0.25)
    for ax in axes[-1]:
        ax.set_xlabel("Time (µs)", fontsize=7.5)
    for ax in axes[:, 0]:
        ax.set_ylabel("Norm. amplitude", fontsize=7)
    handles = [
        plt.Line2D([], [], color="crimson", lw=1.4, label="manual pick"),
        plt.Line2D([], [], color="#059669", lw=1.3, ls="--", label="CNN (A, direct)"),
        plt.Line2D([], [], color="#059669", lw=1.3, ls=":", label="CNN (B, shifted)"),
        *[plt.Line2D([], [], label=m, **s) for m, s in EXT_STYLE.items()],
        plt.Rectangle((0, 0), 1, 1, color="#94a3b8", alpha=0.3,
                      label="electrical transient"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=7, fontsize=7.5,
               bbox_to_anchor=(0.5, -0.035), frameon=False)
    fig.tight_layout(rect=[0, 0.02, 1, 1], h_pad=0.6, w_pad=0.4)
    save(fig, name)


def external_trend(name: str) -> None:
    base, pred, pA, pB = _external_predictions()
    true = base.picks
    info = [ext.parse_sample_name(n) for n in base.names]
    idx = np.array([i for i, p in enumerate(info) if p["code"] == "R01"])
    stress = np.array([info[i]["axial_MPa"] for i in idx])
    order = np.argsort(stress)
    idx, stress = idx[order], stress[order]
    const = float(np.median(true))

    fig, ax = plt.subplots(2, 1, figsize=(TEXT_WIDTH_IN, 6.6))
    ax[0].plot(stress, true[idx], "o-", color="crimson", lw=1.8, ms=5,
               label="manual pick")
    ax[0].plot(stress, pB[idx], "s--", color="#059669", ms=5, label="CNN (B)")
    ax[0].axhline(const, color="#64748b", ls=":", lw=1.8,
                  label=f"constant predictor ({const:.2f} µs)")
    ax[0].set(xlabel="Axial stress (MPa)", ylabel="P-wave arrival (µs)",
              title="Sample R01 under increasing axial stress")
    ax[0].legend(loc="upper right")

    lim = [true[idx].min() - 0.15, true[idx].max() + 0.15]
    ax[1].scatter(true[idx], pB[idx], s=30, color="#059669", label="CNN (B)",
                  zorder=3)
    ax[1].plot(lim, lim, "k--", lw=0.9, label="y = x")
    ax[1].axhline(const, color="#64748b", ls=":", lw=1.8, label="constant")
    ax[1].set(xlabel="Manual pick (µs)", ylabel="Predicted pick (µs)",
              title=f"Predicted versus manual pick (sample R01, {len(idx)} records)",
              xlim=lim)
    ax[1].legend(loc="upper left")
    fig.tight_layout(h_pad=1.2)
    save(fig, name)


if __name__ == "__main__":
    learning_curves(WHOLE, "learning_curves_full_trace")
    learning_curves(WINDOW, "learning_curves_window")
    error_diagnosis(WHOLE, "error_diagnosis_full_trace")
    method_comparison(WHOLE, "method_comparison")
    external_traces("external_traces")
    external_trend("external_physical_trend")
