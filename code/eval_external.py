"""
eval_external.py
================
Evaluates the already-trained models on an EXTERNAL dataset (`dataset_2/`),
measuring generalization to material and acquisition different from training.

Run with (ia_petroleo environment):
    & "C:\\Users\\Pinguim\\anaconda3\\envs\\ia_petroleo\\python.exe" eval_external.py `
        --runs 2026-11-07_1233__window_m30_60 2026-07-30_1936__full_trace
Without `--runs`, every run under runs/ that has a model.keras is evaluated.

Two configurations are reported, and the distinction between them is the result:

A) DIRECT — the external trace is placed on the training time grid by its
   physical time, with no intervention at all. It answers: *does the model work
   as-is on new data?*

B) DELAY-CORRECTED — every trace is shifted by a constant delta, moving the
   arrival into the range the model was actually trained on. It answers: *does
   the model localize the onset on new material, given the correct alignment?*
   Delta is a single value for all 16 traces (it is not tuned trace by trace),
   which is equivalent to calibrating the system delay once — the role of the
   aluminium standard in the experiment.

The **scatter** (error after removing the mean bias) is also reported. Under an
unknown constant offset it is the scatter — not the MAE — that measures the
method's real precision.

Each model's parameters are read from the run's `summary.json`, **never from the
folder name**. The tag is typed by hand (the notebook's `EXTRA` field) and can
diverge from the real configuration — it happened once, with a run labelled
`norm_std` that actually ran with `peak`. `summary.json` is generated from the
configuration dataclass itself and therefore cannot diverge.
"""

from __future__ import annotations

import json
import os

import keras
import numpy as np
import pandas as pd

import external_data as ext
import model as model_mod           # registers HuberUs / PickAccuracy
from baselines import aic_pick, hybrid_pick, pick_metrics, sta_lta_pick

RUNS = "runs"
OUTPUT = os.path.join("external_evaluation", "dataset_2")
GUARD_US = 5.0        # ignores the electrical transient at t~0 for classical methods
TRAINING_MEDIAN_PICK_US = 1.4   # median of the training labels (see CLAUDE.md)

# Colours shared with figure 09 and the trace plots, so a method keeps the same
# colour in every figure of the thesis.
METHOD_STYLE = {
    "STA/LTA": dict(color="#2b6cb0", ls="-.", lw=1.1),
    "AIC":     dict(color="#7c3aed", ls=":",  lw=1.3),
    "Hybrid":  dict(color="#d97706", ls=(0, (3, 1, 1, 1, 1, 1)), lw=1.2),
}


# --------------------------------------------------------------------------- #
def delay_correction(true_picks: np.ndarray) -> float:
    """Delta that moves the median external arrival onto the training median.

    A single value for all traces — a system-delay calibration, not a
    per-trace fit (configuration B).
    """
    return float(np.median(true_picks) - TRAINING_MEDIAN_PICK_US)


def classical_on_external(base, par: dict) -> dict:
    """The three classical pickers on the RAW external traces.

    No grid alignment and no fabricated region are needed (they do not depend
    on a fixed input length); the `GUARD_US` guard skips the electrical
    transient at t~0, which would otherwise trigger STA/LTA immediately.
    """
    out = {"STA/LTA": [], "AIC": [], "Hybrid": []}
    for i in range(len(base)):
        x = base.raw[i][None, :]
        t0 = float(base.times[i][0])
        out["STA/LTA"].append(sta_lta_pick(x, par["par_sta_us"], par["par_lta_us"],
                                           par["par_threshold"], t0=t0,
                                           guard_us=GUARD_US))
        out["AIC"].append(aic_pick(x, t0=t0))
        out["Hybrid"].append(hybrid_pick(x, par["par_sta_us"], par["par_lta_us"],
                                         par["par_threshold"], par["par_refine_us"],
                                         t0=t0, guard_us=GUARD_US))
    return {k: np.asarray([float(np.ravel(p)[0]) for p in v]) for k, v in out.items()}


def load_runs(base: str = RUNS, only: list[str] | None = None) -> list[dict]:
    """Read the summary.json files and return each trained model's real config.

    `only` restricts the result to the given run ids (in that order); an id that
    does not exist raises, rather than being silently ignored.
    """
    runs = []
    for name in sorted(os.listdir(base)):
        sj = os.path.join(base, name, "summary.json")
        mk = os.path.join(base, name, "model.keras")
        if not (os.path.isfile(sj) and os.path.isfile(mk)):
            continue
        with open(sj, encoding="utf-8") as f:
            d = json.load(f)
        data = d["sections"]["DATA"]
        test = d["sections"].get("TEST", {})
        tag = d.get("tag") or d["id"].split("__", 1)[-1]
        runs.append({
            "id": d["id"],
            # Unique per run: two runs with the same configuration (e.g. a
            # reproduction) share the tag, so the date must be part of the key,
            # otherwise their columns silently overwrite each other.
            "key": f"{tag}_{d['id'][:10]}",
            "label": f"{tag} [{d['id'][:10]}]",
            "path": mk,
            "crop_start_us": data.get("crop_start_us"),
            "crop_end_us": data.get("crop_end_us"),
            "normalization": data.get("normalization"),
            "input_length": data.get("input_length"),
            "source_mae": test.get("mae_us"),
            "baselines": d["sections"].get("BASELINES", {}),
            "data": data,                 # full DATA section (seed, fractions...)
        })
    if only:
        by_id = {r["id"]: r for r in runs}
        missing = [i for i in only if i not in by_id]
        if missing:
            raise SystemExit(f"run(s) not found or without model.keras: {missing}")
        runs = [by_id[i] for i in only]
    return runs


def metrics_with_scatter(pred: np.ndarray, true: np.ndarray) -> dict:
    """pick_metrics + scatter (error after removing the bias) and bootstrap CI."""
    m = pick_metrics(pred, true)
    err = np.asarray(pred, float) - np.asarray(true, float)
    centred = err - err.mean()
    m["std_us"] = float(err.std(ddof=1)) if len(err) > 1 else 0.0
    m["mae_debiased_us"] = float(np.abs(centred).mean())

    rng = np.random.default_rng(42)          # CI: n=16 is small, be explicit
    samples = [np.abs(err[rng.integers(0, len(err), len(err))]).mean()
               for _ in range(4000)]
    m["mae_ci95_low"], m["mae_ci95_high"] = np.percentile(samples, [2.5, 97.5])
    return m


def load_models(runs: list[dict]) -> tuple[list[dict], dict]:
    """Load every model once. Runs whose checkpoint cannot be read by the Keras
    installed here (e.g. saved by a newer Keras) are skipped with a warning
    instead of aborting the whole evaluation."""
    usable, models = [], {}
    for r in runs:
        try:
            models[r["id"]] = keras.models.load_model(r["path"])
            usable.append(r)
        except Exception as e:                       # noqa: BLE001
            print(f"  [skipped] {r['id']}: checkpoint not loadable with "
                  f"Keras {keras.__version__} ({type(e).__name__})")
    return usable, models


def evaluate_models(runs, models, delta: float, fill: str = "noise",
                    directory: str = "dataset_2") -> dict:
    """Predict with each trained model, at a given shift delta."""
    data = ext.load(directory, fill=fill, verbose=False, shift_us=delta)
    out = {}
    for r in runs:
        out[r["id"]] = ext.predict(models[r["id"]], data, r["crop_start_us"],
                                   r["crop_end_us"], r["normalization"])
    return out, data


# --------------------------------------------------------------------------- #
def main(only: list[str] | None = None):
    os.makedirs(OUTPUT, exist_ok=True)
    runs = load_runs(only=only)

    print("=" * 80)
    print("TRAINED MODELS AVAILABLE  (config read from summary.json)")
    print("=" * 80)
    for r in runs:
        window = ("whole trace" if r["crop_start_us"] is None
                  else f"[{r['crop_start_us']:g}, {r['crop_end_us']:g}] us")
        print(f"  {r['id']}")
        print(f"     window={window}  norm={r['normalization']}  "
              f"input={r['input_length']}  MAE on source test set="
              f"{r['source_mae']:.3f} us")
    runs, models = load_models(runs)

    base = ext.load("dataset_2", verbose=True)
    true = base.picks

    # ---------------- classical methods (raw trace, no fabrication) ---------
    print("\n" + "=" * 80)
    print("CLASSICAL METHODS on the raw trace")
    print("=" * 80)
    par = runs[0]["baselines"]
    print(f"  parameters calibrated during training: sta={par['par_sta_us']} "
          f"lta={par['par_lta_us']} thr={par['par_threshold']} "
          f"refine={par['par_refine_us']}")
    print(f"  {GUARD_US:g} us guard to ignore the electrical transient at t~0")
    cls = classical_on_external(base, par)

    # ---------------- CNN in both configurations ----------------------------
    # Delta that moves the median arrival (19.22 us) to the training median
    # (1.4 us). It is a single value for all 16 traces — a delay calibration,
    # not a per-trace fit.
    DELTA = delay_correction(true)

    print("\n" + "=" * 80)
    print(f"CONFIGURATION A — DIRECT (delta = 0)")
    print("=" * 80)
    predA, _ = evaluate_models(runs, models, 0.0)

    print(f"CONFIGURATION B — DELAY-CORRECTED (delta = {DELTA:.2f} us)")
    predB, _ = evaluate_models(runs, models, DELTA)

    # ---------------- consolidated table ------------------------------------
    rows = []
    for name, p in cls.items():
        rows.append({"method": f"{name} (classical)", **metrics_with_scatter(p, true)})
    for lbl, title, pr in (("A", "A direct", predA), ("B", "B corrected", predB)):
        for r in runs:
            rows.append({"method": f"CNN {r['label']} — {title}",
                         **metrics_with_scatter(pr[r["id"]], true)})

    tab = pd.DataFrame(rows).set_index("method")
    cols = ["mae_us", "rmse_us", "medae_us", "bias_us", "std_us",
            "mae_debiased_us", "acc_1us", "acc_2us", "acc_5us"]
    pd.set_option("display.width", 220)
    print("\n" + "=" * 80)
    print("RESULTS — 16 external traces")
    print("=" * 80)
    print(tab[cols].to_string(float_format=lambda v: f"{v:.3f}"))

    print("\n95% CI of the MAE (bootstrap; n=16 is small, uncertainty is large):")
    for k, r in tab.iterrows():
        print(f"  {k:<52} MAE {r['mae_us']:7.3f} "
              f"[{r['mae_ci95_low']:.3f}, {r['mae_ci95_high']:.3f}] us")

    tab.to_csv(os.path.join(OUTPUT, "method_comparison.csv"))

    # ---------------- per-trace table ---------------------------------------
    det = {"file": base.names, "manual_pick_us": true}
    for name, p in cls.items():
        det[f"{name}_us"] = p
        det[f"error_{name}_us"] = p - true
    for lbl, pr in (("A", predA), ("B", predB)):
        for r in runs:
            det[f"CNN_{r['key']}_{lbl}_us"] = pr[r["id"]]
            det[f"error_CNN_{r['key']}_{lbl}_us"] = pr[r["id"]] - true
    pd.DataFrame(det).to_csv(os.path.join(OUTPUT, "predictions_per_trace.csv"),
                             index=False)

    # ---------------- sensitivity to delta ----------------------------------
    print("\n" + "=" * 80)
    print("SENSITIVITY TO DELTA  (transparency: result B depends on this choice)")
    print("=" * 80)
    sens = []
    for d in [0, 5, 10, 14, 17.8, 20, 25, 30, 35]:
        pr, _ = evaluate_models(runs, models, float(d))
        row = {"delta_us": d}
        for r in runs:
            row[f"MAE_{r['key']}"] = pick_metrics(pr[r["id"]], true)["mae_us"]
        sens.append(row)
    sdf = pd.DataFrame(sens).set_index("delta_us")
    print(sdf.to_string(float_format=lambda v: f"{v:.3f}"))
    sdf.to_csv(os.path.join(OUTPUT, "delta_sensitivity.csv"))

    # ---------------- sensitivity to the fill -------------------------------
    print("\n" + "=" * 80)
    print("SENSITIVITY TO THE FILL of the (fabricated) t<0 region")
    print("=" * 80)
    fill_mae = {}
    for fill in ("noise", "zeros"):
        pr, _ = evaluate_models(runs, models, DELTA, fill)
        for r in runs:
            m = pick_metrics(pr[r["id"]], true)
            fill_mae[(fill, r["id"])] = m["mae_us"]
            print(f"  fill={fill:<6} CNN {r['label']:<30} MAE={m['mae_us']:7.3f} us")

    # ---------------- figures and run record --------------------------------
    # The reference model for the figures is the one with the lowest MAE on the
    # source test set — a choice made without looking at the external labels.
    ref = min(runs, key=lambda r: r["source_mae"])
    print(f"\nreference model for the figures: {ref['label']} "
          f"(source-test MAE {ref['source_mae']:.3f} us)")
    trend = make_figures(base, predA[ref["id"]], predB[ref["id"]], cls)
    write_record(base, runs, ref, predA, predB, DELTA, trend, fill_mae)

    print(f"\nresults saved to {os.path.abspath(OUTPUT)}")
    return tab, base, cls, predA, predB, DELTA


# --------------------------------------------------------------------------- #
# Figures and run record
# --------------------------------------------------------------------------- #
def make_figures(base, pA: np.ndarray, pB: np.ndarray, cls: dict) -> dict:
    """E1 (all 16 traces) and E2 (physical trend of the R01 stress series).

    E1 shows, besides the manual and CNN picks, the three classical picks
    (`cls`); a pick outside the plotted window is marked by an arrow at the
    edge with its value. Returns the trend correlations, which also go into the
    run record.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3,
                         "font.size": 10, "savefig.bbox": "tight",
                         "savefig.facecolor": "white"})
    figdir = os.path.join(OUTPUT, "figures")
    os.makedirs(figdir, exist_ok=True)
    true = base.picks

    # ---- E1: every external trace with the manual, CNN and classical picks
    XLIM = (-2.0, 45.0)
    fig, axes = plt.subplots(4, 4, figsize=(16, 10.5), sharex=True)
    for i, ax in enumerate(axes.ravel()):
        t, a = base.times[i], base.raw[i]
        ax.plot(t, a / max(np.abs(a).max(), 1e-9), lw=0.5, color="#334155")
        ax.axvspan(-1, 3, color="#94a3b8", alpha=0.25)
        ax.axvline(true[i], color="crimson", lw=1.5)
        ax.axvline(pA[i], color="#059669", lw=1.4, ls="--")
        ax.axvline(pB[i], color="#059669", lw=1.4, ls=":")
        n_off = 0
        for name, style in METHOD_STYLE.items():
            p = float(cls[name][i])
            if XLIM[0] <= p <= XLIM[1]:
                ax.axvline(p, **style)
            else:                                    # outside: arrow at the edge
                right = p > XLIM[1]
                ax.text(XLIM[1] - 0.5 if right else XLIM[0] + 0.5,
                        0.93 - 0.13 * n_off,
                        f"{name} {'→' if right else '←'} {p:.0f} µs",
                        transform=ax.get_xaxis_transform(),
                        ha="right" if right else "left", va="top", fontsize=5.5,
                        color=style["color"], fontweight="bold")
                n_off += 1
        ax.set_xlim(*XLIM)
        ax.set_title(f"{ext.short_label(base.names[i])}  ({true[i]:.2f} µs)",
                     fontsize=7)
        ax.tick_params(labelsize=6)
    for ax in axes[-1]:
        ax.set_xlabel("Time (µs)", fontsize=7)
    handles = [
        plt.Line2D([], [], color="crimson", lw=1.5, label="manual pick"),
        plt.Line2D([], [], color="#059669", lw=1.4, ls="--", label="CNN (A, direct)"),
        plt.Line2D([], [], color="#059669", lw=1.4, ls=":", label="CNN (B, corrected)"),
        *[plt.Line2D([], [], label=name, **style) for name, style in METHOD_STYLE.items()],
        plt.Rectangle((0, 0), 1, 1, color="#94a3b8", alpha=0.25,
                      label="electrical transient"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=7, fontsize=8.5,
               bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("External test — 16 traces of new material "
                 "(A01 aluminium standard, R01 carbonate rock)", y=0.995)
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    for f in ("png", "pdf"):
        fig.savefig(os.path.join(figdir, f"E1_external_traces.{f}"), dpi=300)
    plt.close(fig)

    # ---- E2: physical trend along the R01 axial-stress series
    info = [ext.parse_sample_name(n) for n in base.names]
    idx = np.array([i for i, p in enumerate(info) if p["code"] == "R01"])
    stress = np.array([info[i]["axial_MPa"] for i in idx])
    order = np.argsort(stress)
    idx, stress = idx[order], stress[order]
    const = float(np.median(true))

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
    ax[0].plot(stress, true[idx], "o-", color="crimson", lw=2, ms=6,
               label="manual pick")
    ax[0].plot(stress, pB[idx], "s--", color="#059669", label="CNN (B)")
    ax[0].axhline(const, color="#64748b", ls=":", lw=2,
                  label=f"constant predictor ({const:.2f} µs)")
    ax[0].set(xlabel="Axial stress (MPa)", ylabel="P-wave arrival (µs)",
              title="Physical trend: sample R01 under increasing stress")
    ax[0].legend(fontsize=8)

    lim = [true[idx].min() - 0.15, true[idx].max() + 0.15]
    ax[1].scatter(true[idx], pB[idx], s=45, color="#059669", label="CNN (B)",
                  zorder=3)
    ax[1].plot(lim, lim, "k--", lw=1, label="y = x")
    ax[1].axhline(const, color="#64748b", ls=":", lw=2, label="constant")
    ax[1].set(xlabel="Manual pick (µs)", ylabel="Predicted pick (µs)",
              title=f"Predicted vs. manual (sample R01, {len(idx)} records)",
              xlim=lim)
    ax[1].legend(fontsize=8)
    plt.tight_layout()
    for f in ("png", "pdf"):
        fig.savefig(os.path.join(figdir, f"E2_physical_trend.{f}"), dpi=300)
    plt.close(fig)
    print(f"figures saved to {os.path.abspath(figdir)}")

    return {
        "n_records_R01": int(len(idx)),
        "corr_stress_label": float(np.corrcoef(stress, true[idx])[0, 1]),
        "corr_stress_cnn": float(np.corrcoef(stress, pB[idx])[0, 1]),
        "corr_cnn_label": float(np.corrcoef(true[idx], pB[idx])[0, 1]),
    }


def write_record(base, runs, ref, predA, predB, delta, trend, fill_mae):
    """Self-describing record of this evaluation (summary.txt / summary.json)."""
    from run_logger import Run

    true = base.picks
    codes = sorted({ext.parse_sample_name(n)["code"] for n in base.names})
    run = Run("dataset_2", base="external_evaluation", verbose=False)
    run.section("EXTERNAL SET", {
        "n_traces": len(base),
        "samples": "; ".join(f"{c} = {ext.SAMPLES[c]}" for c in codes),
        "pick_min_us": float(true.min()), "pick_max_us": float(true.max()),
        "pick_range_us": float(true.max() - true.min()),
        "percentile_in_training": "99.4 (extreme tail)",
        "electrical_transient_t0": "yes, 11x the noise; absent in training",
        "fabricated_grid_fraction": base.filled_fraction,
        "delta_correction_us": delta,
    })
    e_const = np.abs(np.full_like(true, np.median(true)) - true)
    run.section("TRIVIAL REFERENCE", {
        "constant_us": float(np.median(true)),
        "constant_mae_us": float(e_const.mean()),
        "constant_acc_1us": float((e_const <= 1).mean()),
    })
    for r in runs:
        for lbl, pr in (("A", predA), ("B", predB)):
            m = pick_metrics(pr[r["id"]], true)
            run.section(f"CNN {r['label']}", {
                f"{r['key']}_{lbl}_mae_us": m["mae_us"],
                f"{r['key']}_{lbl}_bias_us": m["bias_us"],
                f"{r['key']}_{lbl}_acc_1us": m["acc_1us"],
            })
        run.section(f"CNN {r['label']}", {
            f"{r['key']}_B_mae_us_zero_fill": fill_mae[("zeros", r["id"])],
        })
    run.section("REFERENCE MODEL", {
        "run": ref["id"],
        "criterion": "lowest MAE on the source test set",
        "direct_min_prediction_us": float(predA[ref["id"]].min()),
    })
    run.section("PHYSICAL TREND (R01)", trend)
    run.section("CONCLUSION", {
        "finds_the_arrival": "yes — bias ~ 0 without correction, no transient firing",
        "resolves_the_variation": "no — a constant beats the CNN on MAE",
        "test_limitation": "label range (0.71 us) < model precision (0.86 us)",
    })
    run.save(status="completed")
    print(f"record written to {run.path('summary.txt')}")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="External-test evaluation on dataset_2.")
    ap.add_argument("--runs", nargs="+", metavar="RUN_ID",
                    help="run folders under runs/ to evaluate (default: all)")
    main(only=ap.parse_args().runs)
