# -*- coding: utf-8 -*-
"""
feature_correlation.py — Pearson correlation matrix of waveform attributes.

Why this exists
---------------
The network receives only the raw waveform, but a few simple attributes of each
waveform say how hard it is to pick and where its energy lies. Correlating them
with the manual pick, over the whole training dataset (49,213 waveforms),
shows which of them carry information about the arrival time and which are
redundant with each other.

Attributes (one value per waveform)
-----------------------------------
* `pick_us`          manual P-wave pick (us, relative to the trigger);
* `log10_peak_v`     log10 of the peak absolute amplitude of the whole trace (V);
* `log10_noise_v`    log10 of the RMS of the first 300 samples (t < -20 us), the
                     background-noise region also used by the data augmentation;
* `snr_db`           20 log10(peak / noise RMS); derived from the two above;
* `dom_freq_mhz`     dominant frequency of a 25.6 us window (256 samples, Hann
                     taper) starting at the manual pick, as in Section 4.2.2;
* `peak_time_us`     time of the peak absolute amplitude (us);
* `trigger_channel`  1 if the waveform crosses +0.5 V with positive slope within
                     +-0.2 us of t = 0 (the channel that triggered the recording,
                     see `label_checks.py`), else 0.

The amplitudes are log-transformed because they span several orders of
magnitude: on the raw scale a few large waveforms would dominate the Pearson
coefficient. The Spearman (rank) matrix is saved alongside, to show where the
linear coefficient is driven by the heavy tails.

Usage
-----
    python feature_correlation.py
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from data_loader import DT, N_SAMPLES, T_START, load_cache
from run_logger import Run

OUTPUT_BASE = "evaluation"
CHUNK = 4000
NOISE_SAMPLES = 300               # t from -50.0 to -20.1 us
SPEC_SAMPLES = 256                # 25.6 us window for the dominant frequency
TRIGGER_LEVEL_V = 0.5
TRIGGER_TOL = 2                   # samples, +-0.2 us around t = 0
I0 = int(round(-T_START / DT))    # index of t = 0

LABELS = {
    "pick_us": "Manual pick",
    "log10_peak_v": "Peak amplitude (log)",
    "log10_noise_v": "Noise RMS (log)",
    "snr_db": "SNR (dB)",
    "dom_freq_mhz": "Dominant frequency",
    "peak_time_us": "Time of the peak",
    "trigger_channel": "Triggering channel",
}


def attributes(waves: np.ndarray, picks: np.ndarray) -> pd.DataFrame:
    n = waves.shape[0]
    out = {k: np.zeros(n) for k in LABELS}
    out["pick_us"] = picks.astype(np.float64)
    hann = np.hanning(SPEC_SAMPLES)
    freqs = np.fft.rfftfreq(SPEC_SAMPLES, d=DT)            # MHz, since DT is in us
    start = np.clip(np.round((picks - T_START) / DT).astype(int),
                    0, N_SAMPLES - SPEC_SAMPLES)
    for s in range(0, n, CHUNK):
        x = np.asarray(waves[s:s + CHUNK], dtype=np.float64)
        sl = slice(s, s + x.shape[0])
        ax = np.abs(x)
        peak = ax.max(axis=1)
        noise = np.sqrt((x[:, :NOISE_SAMPLES] ** 2).mean(axis=1))
        out["log10_peak_v"][sl] = np.log10(peak)
        out["log10_noise_v"][sl] = np.log10(noise)
        out["snr_db"][sl] = 20 * np.log10(peak / noise)
        out["peak_time_us"][sl] = T_START + ax.argmax(axis=1) * DT

        idx = start[sl][:, None] + np.arange(SPEC_SAMPLES)[None, :]
        seg = np.take_along_axis(x, idx, axis=1)
        seg = (seg - seg.mean(axis=1, keepdims=True)) * hann
        power = np.abs(np.fft.rfft(seg, axis=1)) ** 2
        power[:, 0] = 0.0                                  # ignore DC
        out["dom_freq_mhz"][sl] = freqs[power.argmax(axis=1)]

        up = (x[:, :-1] < TRIGGER_LEVEL_V) & (x[:, 1:] >= TRIGGER_LEVEL_V)
        # up[:, k-1] is the crossing at sample k
        win = up[:, I0 - TRIGGER_TOL - 1:I0 + TRIGGER_TOL]
        out["trigger_channel"][sl] = win.any(axis=1).astype(float)
    return pd.DataFrame(out)


def heatmap(corr: pd.DataFrame, path_base: str, n: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    # diverging pair of the project palette: blue (negative) / gray / red (positive)
    cmap = LinearSegmentedColormap.from_list(
        "div", ["#1d5fae", "#257de0", "#efefef", "#ec4647", "#b3282a"])
    labels = [LABELS[c] for c in corr.columns]
    k = len(labels)
    fig, ax = plt.subplots(figsize=(7.6, 6.4))
    im = ax.imshow(corr.to_numpy(), cmap=cmap, vmin=-1, vmax=1)
    for i in range(k):
        for j in range(k):
            v = corr.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if abs(v) > 0.6 else "#1f2937")
    ax.set_xticks(range(k), labels, rotation=40, ha="right", fontsize=9.5)
    ax.set_yticks(range(k), labels, fontsize=9.5)
    ax.set_xticks(np.arange(-0.5, k), minor=True)
    ax.set_yticks(np.arange(-0.5, k), minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.grid(which="major", visible=False)
    ax.tick_params(which="minor", length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Pearson correlation coefficient")
    cb.outline.set_visible(False)
    ax.set_title(f"Pearson correlation of waveform attributes ({n:,} waveforms)",
                 fontsize=10.5)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{path_base}.{ext}", dpi=300, bbox_inches="tight",
                    facecolor="white")
    plt.close(fig)


def main():
    waves, picks = load_cache()
    run = Run("feature_correlation", base=OUTPUT_BASE)
    feats = attributes(waves, picks)
    feats.to_csv(run.path("attributes.csv.gz"), index=False,
                 float_format="%.6g", compression="gzip")

    pearson = feats.corr(method="pearson")
    spearman = feats.corr(method="spearman")
    pearson.to_csv(run.path("pearson.csv"), float_format="%.4f")
    spearman.to_csv(run.path("spearman.csv"), float_format="%.4f")

    pd.set_option("display.width", 200)
    print("\nPEARSON")
    print(pearson.to_string(float_format=lambda v: f"{v:+.3f}"))
    print("\nSPEARMAN")
    print(spearman.to_string(float_format=lambda v: f"{v:+.3f}"))
    print("\nATTRIBUTES (describe)")
    print(feats.describe(percentiles=[0.01, 0.25, 0.5, 0.75, 0.99]).T
          .to_string(float_format=lambda v: f"{v:.4g}"))

    heatmap(pearson, os.path.join(run.figdir, "pearson_matrix"), len(feats))

    run.section("DATA", {
        "n_waveforms": int(len(feats)),
        "noise_window": f"first {NOISE_SAMPLES} samples (t < {T_START + NOISE_SAMPLES * DT:.1f} us)",
        "spectrum_window": f"{SPEC_SAMPLES} samples from the manual pick, Hann taper",
        "trigger_channel_rule": f"+{TRIGGER_LEVEL_V} V up-crossing within +-{TRIGGER_TOL * DT:.1f} us of t = 0",
        "frac_trigger_channel": float(feats["trigger_channel"].mean()),
        "median_dom_freq_mhz": float(feats["dom_freq_mhz"].median()),
        "median_snr_db": float(feats["snr_db"].median()),
    })
    run.section("PEARSON WITH THE PICK", {
        c: float(pearson.at["pick_us", c]) for c in LABELS if c != "pick_us"})
    run.section("SPEARMAN WITH THE PICK", {
        c: float(spearman.at["pick_us", c]) for c in LABELS if c != "pick_us"})
    run.save(status="completed")
    print(f"\nrecord written to {run.path('summary.txt')}")


if __name__ == "__main__":
    main()
