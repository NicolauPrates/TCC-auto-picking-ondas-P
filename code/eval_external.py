"""
eval_external.py
================
Evaluates the already-trained models on an EXTERNAL dataset (`dataset_2/`),
measuring generalization to material and acquisition different from training.

Run with:
    & "C:\\Users\\Pinguim\\anaconda3\\python.exe" eval_external.py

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


# --------------------------------------------------------------------------- #
def load_runs(base: str = RUNS) -> list[dict]:
    """Read the summary.json files and return each trained model's real config."""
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
        runs.append({
            "id": d["id"],
            "path": mk,
            "crop_start_us": data.get("crop_start_us"),
            "crop_end_us": data.get("crop_end_us"),
            "normalization": data.get("normalization"),
            "input_length": data.get("input_length"),
            "source_mae": test.get("mae_us"),
        })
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


def evaluate_models(runs, delta: float, fill: str = "noise") -> dict:
    """Predict with each trained model, at a given shift delta."""
    data = ext.load("dataset_2", fill=fill, verbose=False, shift_us=delta)
    out = {}
    for r in runs:
        mdl = keras.models.load_model(r["path"])
        pred = ext.predict(mdl, data, r["crop_start_us"], r["crop_end_us"],
                           r["normalization"])
        out[r["id"]] = pred
    return out, data


# --------------------------------------------------------------------------- #
def main():
    os.makedirs(OUTPUT, exist_ok=True)
    runs = load_runs()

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

    base = ext.load("dataset_2", verbose=True)
    true = base.picks

    # ---------------- classical methods (raw trace, no fabrication) ---------
    print("\n" + "=" * 80)
    print("CLASSICAL METHODS on the raw trace")
    print("=" * 80)
    with open(os.path.join(RUNS, runs[0]["id"], "summary.json"),
              encoding="utf-8") as f:
        par = json.load(f)["sections"]["BASELINES"]
    print(f"  parameters calibrated during training: sta={par['par_sta_us']} "
          f"lta={par['par_lta_us']} thr={par['par_threshold']} "
          f"refine={par['par_refine_us']}")
    print(f"  {GUARD_US:g} us guard to ignore the electrical transient at t~0")

    cls = {}
    for name, fn in [("STA/LTA", "sl"), ("AIC", "aic"), ("Hybrid", "hyb")]:
        picks = []
        for i in range(len(base)):
            x = base.raw[i][None, :]
            t0 = float(base.times[i][0])
            if fn == "sl":
                p = sta_lta_pick(x, par["par_sta_us"], par["par_lta_us"],
                                 par["par_threshold"], t0=t0, guard_us=GUARD_US)
            elif fn == "aic":
                p = aic_pick(x, t0=t0)
            else:
                p = hybrid_pick(x, par["par_sta_us"], par["par_lta_us"],
                                par["par_threshold"], par["par_refine_us"],
                                t0=t0, guard_us=GUARD_US)
            picks.append(float(np.ravel(p)[0]))
        cls[name] = np.asarray(picks)

    # ---------------- CNN in both configurations ----------------------------
    # Delta that moves the median arrival (19.22 us) to the training median
    # (1.4 us). It is a single value for all 16 traces — a delay calibration,
    # not a per-trace fit.
    DELTA = float(np.median(true) - 1.4)

    print("\n" + "=" * 80)
    print(f"CONFIGURATION A — DIRECT (delta = 0)")
    print("=" * 80)
    predA, _ = evaluate_models(runs, 0.0)

    print(f"CONFIGURATION B — DELAY-CORRECTED (delta = {DELTA:.2f} us)")
    predB, _ = evaluate_models(runs, DELTA)

    # ---------------- consolidated table ------------------------------------
    rows = []
    for name, p in cls.items():
        rows.append({"method": f"{name} (classical)", **metrics_with_scatter(p, true)})
    for r in runs:
        short = "window" if r["crop_start_us"] is not None else "whole trace"
        rows.append({"method": f"CNN {short} — A direct",
                     **metrics_with_scatter(predA[r["id"]], true)})
    for r in runs:
        short = "window" if r["crop_start_us"] is not None else "whole trace"
        rows.append({"method": f"CNN {short} — B corrected",
                     **metrics_with_scatter(predB[r["id"]], true)})

    tab = pd.DataFrame(rows).set_index("method")
    cols = ["mae_us", "rmse_us", "medae_us", "bias_us", "std_us",
            "mae_debiased_us", "acc_1us", "acc_2us", "acc_5us"]
    print("\n" + "=" * 80)
    print("RESULTS — 16 external traces")
    print("=" * 80)
    print(tab[cols].to_string(float_format=lambda v: f"{v:.3f}"))

    print("\n95% CI of the MAE (bootstrap; n=16 is small, uncertainty is large):")
    for k, r in tab.iterrows():
        print(f"  {k:<34} MAE {r['mae_us']:7.3f} "
              f"[{r['mae_ci95_low']:.3f}, {r['mae_ci95_high']:.3f}] us")

    tab.to_csv(os.path.join(OUTPUT, "method_comparison.csv"))

    # ---------------- per-trace table ---------------------------------------
    det = {"file": base.names, "manual_pick_us": true}
    for name, p in cls.items():
        det[f"{name}_us"] = p
        det[f"error_{name}_us"] = p - true
    for lbl, pr in (("A", predA), ("B", predB)):
        for r in runs:
            short = "window" if r["crop_start_us"] is not None else "whole"
            det[f"CNN_{short}_{lbl}_us"] = pr[r["id"]]
            det[f"error_CNN_{short}_{lbl}_us"] = pr[r["id"]] - true
    pd.DataFrame(det).to_csv(os.path.join(OUTPUT, "predictions_per_trace.csv"),
                             index=False)

    # ---------------- sensitivity to delta ----------------------------------
    print("\n" + "=" * 80)
    print("SENSITIVITY TO DELTA  (transparency: result B depends on this choice)")
    print("=" * 80)
    sens = []
    for d in [0, 5, 10, 14, 17.8, 20, 25, 30, 35]:
        pr, _ = evaluate_models(runs, float(d))
        row = {"delta_us": d}
        for r in runs:
            short = "window" if r["crop_start_us"] is not None else "whole"
            m = pick_metrics(pr[r["id"]], true)
            row[f"MAE_{short}"] = m["mae_us"]
        sens.append(row)
    sdf = pd.DataFrame(sens).set_index("delta_us")
    print(sdf.to_string(float_format=lambda v: f"{v:.3f}"))
    sdf.to_csv(os.path.join(OUTPUT, "delta_sensitivity.csv"))

    # ---------------- sensitivity to the fill -------------------------------
    print("\n" + "=" * 80)
    print("SENSITIVITY TO THE FILL of the (fabricated) t<0 region")
    print("=" * 80)
    for fill in ("noise", "zeros"):
        pr, _ = evaluate_models(runs, DELTA, fill)
        for r in runs:
            short = "window" if r["crop_start_us"] is not None else "whole"
            m = pick_metrics(pr[r["id"]], true)
            print(f"  fill={fill:<6} CNN {short:<8} "
                  f"MAE={m['mae_us']:7.3f} us")

    print(f"\nresults saved to {os.path.abspath(OUTPUT)}")
    return tab, base, cls, predA, predB, DELTA


if __name__ == "__main__":
    main()
