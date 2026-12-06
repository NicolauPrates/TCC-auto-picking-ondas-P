"""Checks requested by the examining committee (December 2026).

Four questions raised in the committee's review of the thesis, answered from
data that already exist (no model is trained or loaded):

1. DUPLICATES. "Why is the dataset one waveform larger than the paper says?
   Is a waveform duplicated?" Every waveform of the cache is hashed and exact
   copies are listed with their split and manual pick.

2. PICKS INSIDE THE NOISE RESERVOIR. "Are there picks in the negative-time
   region used for augmentation?" The whole-trace augmentation fills the edge
   vacated by a time shift with values drawn from the first 300 samples of the
   same waveform (t < -20 us), assumed to be noise. Waveforms whose manual pick
   lies in that region are counted, overall and per split.

3. NAIVE BASELINES. "Did the network learn from the picks or from the
   acquisition setup? A naive baseline is missing." On the test set, a constant
   predictor equal to the median (and the mean) of the training labels; on
   dataset_3 (Berea sandstone, 70 mm, same setup as dataset_2), a constant
   equal to the median of the dataset_2 picks, i.e. what a picker that only
   learned the setup would answer. CNN errors come from the saved predictions.

4. AUGMENTATION FIGURE. One training waveform shown as the network receives
   it: unchanged, shifted by +8 and -8 us with the vacated edge filled from the
   noise reservoir (whole trace), and two positions of the sliding window
   (cropped configuration). The shifts mirror `WaveformDataset._augment` and
   `WaveformDataset._crop` in data_loader.py, with fixed offsets for display.

Usage:  python committee_checks.py
Output: evaluation/<date>__committee_checks/ (summary, CSVs, figure)
"""
from __future__ import annotations

import hashlib
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from baselines import pick_metrics
from data_loader import DT, N_SAMPLES, T_START, load_cache, make_splits, time_axis
from run_logger import Run

RESERVOIR = 300                       # samples used as noise by the augmentation
RESERVOIR_END_US = T_START + RESERVOIR * DT          # -20.0 us
WHOLE = "2026-07-30_1936__full_trace"
DATASET2_LABELS = os.path.join("dataset_2", "labels.csv")
DATASET3_PRED = os.path.join("external_evaluation", "dataset_3",
                             "predictions_per_trace.csv")
TEXT_WIDTH_IN = 160 / 25.4


def split_names(n: int) -> np.ndarray:
    tr, va, te = make_splits(n)
    name = np.empty(n, dtype=object)
    name[tr], name[va], name[te] = "train", "validation", "test"
    return name


# --------------------------------------------------------------------------- #
def duplicates(waves, picks, split) -> pd.DataFrame:
    groups = defaultdict(list)
    for start in range(0, len(picks), 2000):
        block = np.asarray(waves[start:start + 2000])
        for k, row in enumerate(block):
            groups[hashlib.blake2b(row.tobytes(), digest_size=16).digest()].append(start + k)
    rows = []
    for g, members in enumerate(m for m in groups.values() if len(m) > 1):
        for i in members:
            rows.append({"group": g + 1, "waveform_id": i + 1, "split": split[i],
                         "manual_pick_us": round(float(picks[i]), 2)})
    return pd.DataFrame(rows)


def reservoir_picks(picks, split) -> dict:
    inside = picks < RESERVOIR_END_US
    out = {"reservoir_samples": RESERVOIR, "reservoir_end_us": RESERVOIR_END_US,
           "n_picks_in_reservoir": int(inside.sum()),
           "frac_picks_in_reservoir": float(inside.mean())}
    for s in ("train", "validation", "test"):
        m = split == s
        out[f"n_in_reservoir_{s}"] = int((inside & m).sum())
        out[f"frac_in_reservoir_{s}"] = float(inside[m].mean())
    return out


# --------------------------------------------------------------------------- #
def naive_test(picks, split) -> pd.DataFrame:
    p = pd.read_csv(os.path.join("runs", WHOLE, "test_predictions.csv"))
    ids = p["Waveform ID"].to_numpy() - 1
    assert np.array_equal(np.sort(ids), np.flatnonzero(split == "test"))
    y = picks[ids].astype(np.float64)
    assert np.allclose(y, p["manual_pick_us"].to_numpy(), atol=1e-6)
    train = picks[split == "train"].astype(np.float64)
    rows = {
        "CNN whole trace": pick_metrics(p["cnn_pick_us"].to_numpy(), y),
        f"constant = training median ({np.median(train):.2f} us)":
            pick_metrics(np.full_like(y, np.median(train)), y),
        f"constant = training mean ({train.mean():.2f} us)":
            pick_metrics(np.full_like(y, train.mean()), y),
        "Hybrid STA/LTA->AIC": pick_metrics(p["hybrid_pick_us"].to_numpy(), y),
    }
    return pd.DataFrame(rows).T


def naive_dataset3() -> tuple[pd.DataFrame, float]:
    d2 = pd.read_csv(DATASET2_LABELS)
    const = float(np.median(d2["pick_P_us"]))
    d3 = pd.read_csv(DATASET3_PRED)
    y = d3["manual_pick_us"].to_numpy()
    out = pd.DataFrame({"file": d3["file"], "manual_pick_us": y,
                        "constant_dataset2_median_us": const,
                        "error_constant_us": const - y,
                        "error_CNN_A_us": d3["error_CNN A (direct)_us"],
                        "error_CNN_B_us": d3["error_CNN B (corrected)_us"]})
    return out, const


# --------------------------------------------------------------------------- #
def pick_example(waves, picks, split) -> int:
    """First training waveform with a clear arrival near the trigger."""
    for i in np.flatnonzero((split == "train") & (picks >= 1.0) & (picks <= 3.0)):
        x = np.asarray(waves[i], np.float64)
        k = int(round((picks[i] - T_START) / DT))
        snr = x[k:k + 200].std() / max(x[:RESERVOIR].std(), 1e-12)
        if snr > 20:
            return int(i)
    raise RuntimeError("no example found")


def augmentation_figure(waves, picks, i: int, path: str) -> None:
    rng = np.random.default_rng(42)
    t = time_axis()
    x = np.asarray(waves[i], np.float64)
    x = x / np.abs(x).max()
    y = float(picks[i])
    pool = x[:RESERVOIR]

    def shifted(s):
        fill = rng.choice(pool, size=abs(s), replace=True)
        if s > 0:
            return np.concatenate([fill, x[:-s]]), (0, s)
        return np.concatenate([x[-s:], fill]), (N_SAMPLES + s, N_SAMPLES)

    fig, ax = plt.subplots(4, 1, figsize=(TEXT_WIDTH_IN, 8.4))
    tr_kw = dict(color="#334155", lw=0.5)
    pick_kw = dict(color="crimson", lw=1.3)

    ax[0].axvspan(t[0], RESERVOIR_END_US, color="#94a3b8", alpha=0.3, lw=0,
                  label="noise reservoir (t < −20 µs)")
    ax[0].plot(t, x, **tr_kw)
    ax[0].axvline(y, **pick_kw, label=f"manual pick ({y:.1f} µs)")
    ax[0].set_title(f"(a) Original waveform (ID {i + 1}, training set)")
    ax[0].legend(loc="upper right", framealpha=1)

    for a, s, letter in ((ax[1], 80, "b"), (ax[2], -80, "c")):
        xs, (f0, f1) = shifted(s)
        a.axvspan(t[f0], t[f1 - 1], color="#f6ad55", alpha=0.35, lw=0,
                  label="filled from the reservoir")
        a.plot(t, xs, **tr_kw)
        a.axvline(y, color="crimson", lw=1.0, ls=":", label="original pick")
        a.axvline(y + s * DT, **pick_kw,
                  label=f"shifted pick ({y + s * DT:.1f} µs)".replace("-", "−"))
        a.set_title((f"({letter}) Whole trace, shifted by {s * DT:+.0f} µs "
                     f"({s:+d} samples)").replace("-", "−"))
        a.legend(loc="upper right", framealpha=1)
    for a in ax[:3]:
        a.set(xlim=(t[0], t[-1]), ylim=(-1.15, 1.15), ylabel="Norm. amplitude")
    ax[2].set_xlabel("Time relative to the trigger (µs)")

    # cropped configuration: two positions of the [-30, 60] us window
    i0 = int(round((-30.0 - T_START) / DT))
    width = 900
    for off, dy, col in ((-100, 1.3, "#2b6cb0"), (100, -1.3, "#2f855a")):
        seg = x[i0 + off:i0 + off + width]
        tw = np.arange(width) * DT
        start = T_START + (i0 + off) * DT
        ax[3].plot(tw, seg + dy, color=col, lw=0.5,
                   label=f"window [{start:.0f}, {start + 90:.0f}] µs"
                   .replace("-", "−"))
        ax[3].plot([y - start] * 2, [dy - 1.1, dy + 1.1], **pick_kw)
    ax[3].set(xlim=(0, 90), ylim=(-2.6, 3.5), yticks=[],
              xlabel="Time from the start of the window (µs)",
              title="(d) Cropped configuration, window slid by −10 and +10 µs")
    ax[3].legend(loc="upper left", framealpha=1)
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout(h_pad=0.8)
    for fmt in ("png", "pdf"):
        fig.savefig(f"{path}.{fmt}", dpi=300, bbox_inches="tight",
                    facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5,
                         "legend.fontsize": 7.5, "xtick.labelsize": 8,
                         "ytick.labelsize": 8})
    waves, picks = load_cache()
    picks = np.asarray(picks, np.float64)
    split = split_names(len(picks))
    run = Run("committee_checks", base="evaluation")

    dup = duplicates(waves, picks, split)
    dup.to_csv(run.path("duplicates.csv"), index=False)
    n_groups = int(dup["group"].nunique()) if len(dup) else 0
    run.section("DUPLICATES", {
        "n_waveforms": int(len(picks)),
        "n_duplicate_groups": n_groups,
        "n_waveforms_in_groups": int(len(dup)),
        "n_unique_waveforms": int(len(picks) - len(dup) + n_groups),
        "duplicate_ids": "; ".join(
            "=".join(str(v) for v in g["waveform_id"]) for _, g in dup.groupby("group")),
        "duplicates_in_test": int((dup["split"] == "test").sum()),
        "groups_across_splits": int(sum(g["split"].nunique() > 1
                                        for _, g in dup.groupby("group"))),
    })

    run.section("PICKS IN THE NOISE RESERVOIR", reservoir_picks(picks, split))

    test = naive_test(picks, split)
    test.to_csv(run.path("naive_baselines_test.csv"))
    run.section("NAIVE BASELINES, TEST SET", {
        f"{name} | {m}": float(v)
        for name, row in test.iterrows()
        for m, v in row.items() if m in ("mae_us", "rmse_us", "medae_us", "acc_1us")
    })

    d3, const = naive_dataset3()
    d3.to_csv(run.path("naive_baseline_dataset3.csv"), index=False)
    run.section("NAIVE BASELINE, DATASET_3", {
        "constant_us (median of dataset_2 picks)": const,
        "mae_constant_us": float(d3["error_constant_us"].abs().mean()),
        "mae_cnn_A_us": float(d3["error_CNN_A_us"].abs().mean()),
        "mae_cnn_B_us": float(d3["error_CNN_B_us"].abs().mean()),
        "errors_constant_us": "; ".join(f"{v:+.2f}" for v in d3["error_constant_us"]),
    })

    ex = pick_example(waves, picks, split)
    augmentation_figure(waves, picks, ex,
                        os.path.join(run.figdir, "augmentation_example"))
    run.section("AUGMENTATION FIGURE", {"example_waveform_id": ex + 1,
                                         "example_pick_us": float(picks[ex]),
                                         "shifts_samples": "+80, -80 (whole); "
                                                           "-100, +100 (window)"})
    run.save(status="completed")
    print(open(run.path("summary.txt"), encoding="utf-8").read())
