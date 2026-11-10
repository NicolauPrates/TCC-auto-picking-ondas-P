"""
evaluate_splits.py
==================
Full evaluation of trained models on the three sets — TRAIN, TEST and the
EXTERNAL test (`dataset_2/`) — side by side with the three classical pickers
(STA/LTA, AIC, hybrid STA/LTA->AIC), using every metric in
`baselines.pick_metrics`: MAE, MSE, RMSE, MedAE, bias, R² and hit rates.

Run with (ia_petroleo environment):
    & "C:\\Users\\Pinguim\\anaconda3\\envs\\ia_petroleo\\python.exe" evaluate_splits.py `
        --runs 2026-11-07_1233__window_m30_60 2026-07-30_1936__full_trace

Outputs, in `evaluation/<date>__all_splits/`:
    metrics.csv          one row per (split, method), every metric
    metrics_tables.txt   the same numbers as one readable table per split
    summary.txt / .json  setup and headline numbers (run_logger record)
and, in each evaluated run's `figures/` folder, the trace plots 05/06/07 with
the manual, CNN and classical picks overlaid.

Methodological notes
--------------------
* TRAIN is evaluated WITHOUT augmentation and without shuffling. The training
  generator shifts every trace randomly; evaluating through it would score the
  model on altered traces with labels that move on every call.
* On TRAIN the CNN's numbers are optimistic by construction — the model was
  fitted on those traces. They are reported to measure OVERFITTING: compare the
  CNN's train metrics with its test metrics. The classical pickers were never
  fitted to the training labels, so for them the train set is just more data.
* The classical pickers use the parameters calibrated on VALIDATION during
  training (stored in each run's summary.json); they are never re-tuned here.
* EXTERNAL: the CNN appears in the two configurations of `eval_external.py`
  (A direct, B delay-corrected); the classical pickers run on the raw trace with
  the 5 us guard that skips the electrical transient.
* R² is computed against the spread of each set's own labels, so it is NOT
  comparable across sets: the external picks vary by only 0.71 us, which drives
  every method's R² strongly negative there (see `pick_metrics`).
"""

from __future__ import annotations

import argparse
import os

import keras
import numpy as np
import pandas as pd

import external_data as ext
import model as _model  # noqa: F401  (registers HuberUs / PickAccuracy)
from baselines import aic_pick, hybrid_pick, pick_metrics, sta_lta_pick
from data_loader import (DatasetConfig, WaveformDataset, load_cache, make_splits,
                         time_axis)
from eval_external import (METHOD_STYLE, classical_on_external, delay_correction,
                           load_runs)
from run_logger import Run

OUTPUT_BASE = "evaluation"
CHUNK = 3000                 # traces per block for the classical pickers (RAM)
CLASSICAL = {"STA/LTA": "STA/LTA", "AIC": "AIC (whole trace)",
             "Hybrid": "Hybrid STA/LTA->AIC"}
SLUG = {"STA/LTA": "stalta", "AIC": "aic", "Hybrid": "hybrid"}
METRICS = ["n", "mae_us", "mse_us2", "rmse_us", "medae_us", "bias_us", "r2",
           "acc_0p5us", "acc_1us", "acc_2us", "acc_5us"]


# --------------------------------------------------------------------------- #
# Predictions
# --------------------------------------------------------------------------- #
def split_indices(run: dict) -> dict:
    """The run's own train/val/test split, rebuilt from its recorded seed."""
    d = run["data"]
    _, picks = load_cache()
    tr, va, te = make_splits(len(picks), tuple(d.get("fractions", (0.70, 0.15, 0.15))),
                             int(d.get("seed", 42)))
    return {"train": tr, "val": va, "test": te}


def cnn_on_split(mdl, run: dict, waves, picks, idx: np.ndarray) -> np.ndarray:
    """CNN picks (absolute us) for `idx`, with NO augmentation and no shuffling."""
    cfg = DatasetConfig(batch_size=256, crop_start_us=run["crop_start_us"],
                        crop_end_us=run["crop_end_us"],
                        normalization=run["normalization"])
    ds = WaveformDataset(waves, picks, idx, cfg, training=False)
    pred = ds.to_absolute_us(mdl.predict(ds, verbose=0).ravel())
    # same safety check as the notebook: the generator's labels match the CSV
    assert np.allclose(ds.to_absolute_us(ds.true_targets()), picks[idx], atol=1e-3)
    return pred


def classical_on_split(waves, idx: np.ndarray, par: dict) -> dict:
    """The three classical pickers on `idx`, processed in blocks of CHUNK traces
    so that 34k traces x 2,500 samples in float64 never sit in memory at once."""
    out = {k: [] for k in CLASSICAL}
    for s in range(0, len(idx), CHUNK):
        X = np.asarray(waves[idx[s:s + CHUNK]], dtype=np.float64)
        out["STA/LTA"].append(sta_lta_pick(X, par["par_sta_us"], par["par_lta_us"],
                                           par["par_threshold"]))
        out["AIC"].append(aic_pick(X))
        out["Hybrid"].append(hybrid_pick(X, par["par_sta_us"], par["par_lta_us"],
                                         par["par_threshold"], par["par_refine_us"]))
    return {k: np.concatenate(v) for k, v in out.items()}


# --------------------------------------------------------------------------- #
# Trace plots (shared with the notebook)
# --------------------------------------------------------------------------- #
def plot_trace_picks(t, traces, manual, cnn, classical: dict, title: str,
                     cnn_label: str = "CNN"):
    """One panel per trace: waveform + manual pick + CNN pick + classical picks.

    `classical` maps "STA/LTA" / "AIC" / "Hybrid" to arrays aligned with
    `manual`. The window is centred on the manual and CNN picks; a classical
    pick that falls outside it is shown as an arrow at the edge with its value
    (and kept in the legend), instead of silently disappearing — whole-trace AIC
    errs by ~58 us on average, so this is common.
    """
    import matplotlib.pyplot as plt

    n = len(manual)
    fig, axes = plt.subplots(n, 1, figsize=(12.5, 2.15 * n), squeeze=False)
    for i, ax in enumerate(axes[:, 0]):
        w = np.asarray(traces[i], dtype=np.float32)
        ax.plot(t, w / max(np.abs(w).max(), 1e-8), lw=0.6, color="#334155")
        err = cnn[i] - manual[i]
        ax.axvline(manual[i], color="crimson", lw=1.6,
                   label=f"manual {manual[i]:.2f} µs")
        ax.axvline(cnn[i], color="#059669", lw=1.6, ls="--",
                   label=f"{cnn_label} {cnn[i]:.2f} µs (Δ {err:+.2f})")
        c = 0.5 * (manual[i] + cnn[i])
        span = max(25.0, 3 * abs(err))
        # never wider than the recorded trace: for large errors the span would
        # otherwise extend hundreds of us into regions with no data
        lo, hi = max(c - span, float(t[0])), min(c + span, float(t[-1]))
        n_off = 0
        for name, style in METHOD_STYLE.items():
            p = float(classical[name][i])
            label = f"{name} {p:.2f} µs (Δ {p - manual[i]:+.2f})"
            if lo <= p <= hi:
                ax.axvline(p, label=label, **style)
            else:
                right = p > hi
                pad = 0.01 * (hi - lo)
                ax.text(hi - pad if right else lo + pad, 0.95 - 0.17 * n_off,
                        f"{name} {'→' if right else '←'} {p:.1f} µs",
                        transform=ax.get_xaxis_transform(),
                        ha="right" if right else "left", va="top", fontsize=7,
                        color=style["color"], fontweight="bold")
                ax.plot([], [], label=label + " (off-screen)", **style)
                n_off += 1
        ax.set_xlim(lo, hi)
        ax.set_ylabel("Amp.")
        ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=7,
                  frameon=False)
    axes[-1, 0].set_xlabel("Time (µs)")
    fig.suptitle(title, y=0.998)
    fig.tight_layout()
    return fig


def trace_figures(waves, test_idx, y_true, y_pred, classical: dict,
                  cnn_label: str = "CNN") -> list:
    """Figures 05/06/07 (random sample, best, worst) as (name, fig) pairs.

    The selection is the same as before classical picks were added (fixed seed
    for the sample; best/worst by the CNN's |error|), so the same traces appear.
    """
    t = time_axis()
    err = np.asarray(y_pred) - np.asarray(y_true)

    def fig_for(pos, title):
        pos = np.asarray(pos)
        return plot_trace_picks(t, [waves[test_idx[p]] for p in pos], y_true[pos],
                                y_pred[pos], {k: v[pos] for k, v in classical.items()},
                                title, cnn_label)

    order = np.argsort(np.abs(err))
    sample = np.random.default_rng(1).choice(len(err), 6, replace=False)
    return [
        ("05_sample_predictions",
         fig_for(sample, "Random sample from the test set")),
        ("06_best_predictions",
         fig_for(order[:4], "Best predictions (smallest |error|)")),
        ("07_worst_predictions",
         fig_for(order[::-1][:6],
                 "Worst predictions (largest |error|) — inspect label and SNR")),
    ]


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def _row(split: str, method: str, pred, true) -> dict:
    return {"split": split, "method": method, "n": int(len(true)),
            **pick_metrics(pred, true)}


def evaluate_runs(run_ids: list[str], plots: bool = True, verbose: bool = True):
    """Evaluate the given runs on train/test/external. Returns (table, folder).

    All runs must share the same split (seed, fractions) and the same classical
    parameters: comparing models on different test sets would be meaningless,
    and the classical pickers are computed once and shared by every model.
    """
    runs = load_runs(only=run_ids)
    PAR_KEYS = ("par_sta_us", "par_lta_us", "par_threshold", "par_refine_us")
    signature = {(r["data"].get("seed"), str(r["data"].get("fractions")),
                  tuple(r["baselines"][k] for k in PAR_KEYS)) for r in runs}
    if len(signature) != 1:
        raise SystemExit("the selected runs use different splits or classical "
                         f"parameters, so they cannot share one table: {signature}")
    par = runs[0]["baselines"]
    splits = split_indices(runs[0])

    waves, picks = load_cache()
    base = ext.load("dataset_2", verbose=False)
    delta = delay_correction(base.picks)
    shifted = ext.load("dataset_2", verbose=False, shift_us=delta)

    # classical pickers: model-independent, computed once per split
    cls = {}
    for split in ("train", "test"):
        if verbose:
            print(f"classical pickers on {split} ({len(splits[split])} traces)...")
        cls[split] = classical_on_split(waves, splits[split], par)
    cls["external"] = classical_on_external(base, par)

    rows = []
    for run in runs:
        mdl = keras.models.load_model(run["path"])
        if verbose:
            print(f"\n{run['label']}")
        for split in ("train", "test"):
            idx = splits[split]
            if verbose:
                print(f"  CNN on {split} ({len(idx)} traces)...")
            pred = cnn_on_split(mdl, run, waves, picks, idx)
            true = picks[idx].astype(np.float64)
            rows.append(_row(split, f"CNN {run['label']}", pred, true))
            if split == "test":
                test_pred, test_true = pred, true

        # external: CNN in both configurations (classical ones are added below)
        for lbl, data in (("A direct", base), ("B corrected", shifted)):
            pred = ext.predict(mdl, data, run["crop_start_us"], run["crop_end_us"],
                               run["normalization"])
            rows.append(_row("external", f"CNN {run['label']} — {lbl}", pred,
                             base.picks))

        if plots:
            import matplotlib.pyplot as plt
            figdir = os.path.join(os.path.dirname(run["path"]), "figures")
            os.makedirs(figdir, exist_ok=True)
            for name, fig in trace_figures(waves, splits["test"], test_true,
                                           test_pred, cls["test"]):
                for fmt in ("png", "pdf"):
                    fig.savefig(os.path.join(figdir, f"{name}.{fmt}"), dpi=300,
                                format=fmt, bbox_inches="tight", facecolor="white")
                plt.close(fig)
            if verbose:
                print(f"  figures 05/06/07 rewritten in {figdir}")

    # classical rows, once per split (they do not depend on the model)
    for split in ("train", "test", "external"):
        true = base.picks if split == "external" else picks[splits[split]].astype(np.float64)
        for name, label in CLASSICAL.items():
            rows.append(_row(split, label, cls[split][name], true))

    order = {"train": 0, "test": 1, "external": 2}
    table = (pd.DataFrame(rows)
             .assign(_s=lambda d: d["split"].map(order),
                     _c=lambda d: ~d["method"].str.startswith("CNN"))
             .sort_values(["_s", "_c"], kind="stable")
             .drop(columns=["_s", "_c"])
             .reset_index(drop=True)[["split", "method"] + METRICS])
    folder = _write_record(table, runs, delta)
    return table, folder


def _write_record(table: pd.DataFrame, runs: list, delta: float) -> str:
    run = Run("all_splits", base=OUTPUT_BASE, verbose=False)
    table.to_csv(run.path("metrics.csv"), index=False)

    fmt = {"n": "{:.0f}", "r2": "{:.3f}", "mse_us2": "{:.3f}"}
    lines = ["Metrics on every split — CNN vs. classical pickers",
             "units: us (MSE in us^2); r2 is relative to each split's own label "
             "spread, NOT comparable across splits", ""]
    for split in ("train", "test", "external"):
        sub = table[table["split"] == split].drop(columns="split").set_index("method")
        lines += [f"=== {split.upper()} " + "=" * 60,
                  sub.to_string(formatters={c: (lambda v, f=fmt.get(c, "{:.3f}"):
                                                f.format(v)) for c in sub.columns}),
                  ""]
    lines += ["Notes:",
              "- train: no augmentation, no shuffling. For the CNN it measures "
              "overfitting (compare with test), not generalization.",
              f"- external: CNN in configuration A (direct) and B (delay-corrected, "
              f"delta = {delta:.2f} us); classical pickers on the raw trace.",
              "- r2 < 0 means worse than always predicting the mean of that split."]
    with open(run.path("metrics_tables.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    run.section("SETUP", {
        "runs": ", ".join(r["id"] for r in runs),
        "splits": "train (no augmentation), test, external (dataset_2)",
        "classical_parameters": "calibrated on validation during training: " +
            ", ".join(f"{k}={runs[0]['baselines'][k]}" for k in
                      ("par_sta_us", "par_lta_us", "par_threshold", "par_refine_us")),
        "external_delta_us": delta,
        "files": "metrics.csv (all numbers), metrics_tables.txt (readable)",
    })
    for split in ("train", "test", "external"):
        sec = {}
        for _, r in table[table["split"] == split].iterrows():
            slug = (r["method"].replace("CNN ", "cnn_").replace(" — ", "_")
                    .replace(" ", "_").replace("[", "").replace("]", "")
                    .replace("/", "").replace("(", "").replace(")", "")
                    .replace("->", "_").lower())
            for m in ("mae_us", "rmse_us", "r2", "acc_1us"):
                sec[f"{slug}_{m}"] = float(r[m])
        run.section(split.upper(), sec)
    run.save(status="completed")
    return run.dir


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Train/test/external evaluation, "
                                             "CNN vs. classical pickers.")
    ap.add_argument("--runs", nargs="+", required=True, metavar="RUN_ID",
                    help="run folders under runs/ to evaluate")
    ap.add_argument("--no-plots", action="store_true",
                    help="do not rewrite figures 05/06/07 of the runs")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")                    # script: write files, no windows
    table, folder = evaluate_runs(args.runs, plots=not args.no_plots)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    for split in ("train", "test", "external"):
        sub = table[table["split"] == split].drop(columns="split").set_index("method")
        print(f"\n=== {split.upper()} ===")
        print(sub.to_string(float_format=lambda v: f"{v:.4g}"))
    print(f"\nresults saved to {os.path.abspath(folder)}")


if __name__ == "__main__":
    main()
