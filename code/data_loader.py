"""
data_loader.py
==============
Data pipeline for P-wave auto-picking on high-frequency acoustic traces
(10 MHz, 2500 samples, window from -50 us to +199.9 us).

Engineering problem
-------------------
The dataset holds ~49k independent CSV files. Reading CSVs on every batch, on
every epoch, is not viable: text parsing dominates training time (disk/CPU
become the bottleneck and the GPU sits idle). The strategy adopted here is:

    1) ONE-TIME CONVERSION : every CSV is read once and written to a single
                             contiguous .npy file (float32).
    2) MEMMAP ACCESS       : training reads slices of the .npy through
                             np.memmap. The OS pages on demand, so RAM never
                             blows up even if the array exceeds physical memory.
    3) LAZY BATCHING       : a keras.utils.PyDataset subclass yields batches
                             already normalized (and augmented, during training).

Cache cost: 49213 x 2500 x 4 bytes ~ 492 MB on disk. The conversion runs once
(a few minutes); every following epoch reads from the memmap.

Target convention
-----------------
The target `y` is the P-wave arrival time in MICROSECONDS, exactly as in the
labels CSV. The target is deliberately NOT normalized to [0, 1] because:
  * every reported metric (MAE, RMSE) then comes out in physical units,
    directly comparable to the sampling period (0.1 us) and to manual picking
    error;
  * the Huber loss `delta` gains physical meaning ("beyond how many
    microseconds of error do I treat the example as an outlier?");
  * the value range (median 1.4, std 6.0 us) is already numerically
    well-conditioned for a linear network output — rescaling buys nothing.

Typical use
-----------
    from data_loader import build_cache, get_datasets, DatasetConfig

    build_cache()                       # runs once; no-op if the cache exists
    cfg = DatasetConfig(batch_size=64)
    train, val, test = get_datasets(cfg)
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Sequence as _Seq

import keras
import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Domain constants (derived by direct inspection of the files)
# --------------------------------------------------------------------------- #
LABELS_CSV = "Manual_pickings.csv"
WAVEFORM_DIR = "dataset"
CACHE_DIR = "cache"

N_SAMPLES = 2500          # samples per trace
T_START = -50.0           # us (first sample)
DT = 0.1                  # us (10 MHz)
T_END = T_START + (N_SAMPLES - 1) * DT   # 199.9 us

VOLTAGE_COL = "Voltage (V)"
TIME_COL = "Time (Microsecond)"
ID_COL = "Waveform ID"

_WAVE_NPY = os.path.join(CACHE_DIR, "waveforms_f32.npy")
_LABEL_NPY = os.path.join(CACHE_DIR, "labels_f32.npy")
_META_JSON = os.path.join(CACHE_DIR, "meta.json")


# --------------------------------------------------------------------------- #
# Label reading
# --------------------------------------------------------------------------- #
def _find_pick_column(df: pd.DataFrame) -> str:
    """Locate the pick column tolerantly.

    WARNING: in the supplied file the header contains a typo —
    'P-wave arrrival relative to trigger time (microsecond)' (three 'r').
    Matching the name literally would break if the typo were ever fixed, so the
    lookup is done by substring.
    """
    for col in df.columns:
        low = col.lower()
        if "arr" in low and "microsecond" in low:
            return col
    raise KeyError(
        f"Pick column not found. Available columns: {list(df.columns)}"
    )


def load_labels(labels_csv: str = LABELS_CSV) -> tuple[np.ndarray, np.ndarray]:
    """Return (waveform_ids, picks_in_us), sorted by Waveform ID."""
    df = pd.read_csv(labels_csv)
    pick_col = _find_pick_column(df)
    df = df[[ID_COL, pick_col]].dropna().sort_values(ID_COL).reset_index(drop=True)
    return df[ID_COL].to_numpy(np.int64), df[pick_col].to_numpy(np.float32)


# --------------------------------------------------------------------------- #
# Cache construction (CSV -> .npy)
# --------------------------------------------------------------------------- #
def _read_one(path: str) -> np.ndarray:
    """Read only the voltage column of a CSV, as float32."""
    arr = pd.read_csv(path, usecols=[VOLTAGE_COL], dtype=np.float32).to_numpy(
        np.float32
    ).ravel()
    if arr.shape[0] != N_SAMPLES:
        # Traces of divergent length are standardized (truncate or zero-pad)
        out = np.zeros(N_SAMPLES, dtype=np.float32)
        n = min(N_SAMPLES, arr.shape[0])
        out[:n] = arr[:n]
        return out
    return arr


def build_cache(
    labels_csv: str = LABELS_CSV,
    waveform_dir: str = WAVEFORM_DIR,
    cache_dir: str = CACHE_DIR,
    force: bool = False,
    workers: int = 8,
    verbose: bool = True,
) -> dict:
    """Convert the CSVs into a single .npy (memmap-friendly). Idempotent.

    Threads (not processes) because pandas' C parser releases the GIL while
    reading — the bottleneck here is I/O + C parsing, not Python bytecode.
    """
    os.makedirs(cache_dir, exist_ok=True)

    if os.path.exists(_META_JSON) and not force:
        with open(_META_JSON) as f:
            meta = json.load(f)
        if verbose:
            print(f"[cache] already exists ({meta['n_traces']} traces). "
                  f"Use force=True to rebuild.")
        return meta

    ids, picks = load_labels(labels_csv)
    n = len(ids)
    if verbose:
        print(f"[cache] converting {n} traces -> {_WAVE_NPY} ...")

    waves = np.lib.format.open_memmap(
        _WAVE_NPY, mode="w+", dtype=np.float32, shape=(n, N_SAMPLES)
    )

    paths = [os.path.join(waveform_dir, f"Waveform_{i}.csv") for i in ids]
    missing: list[int] = []

    def _job(k: int) -> int:
        try:
            waves[k] = _read_one(paths[k])
        except Exception:
            waves[k] = 0.0
            return k
        return -1

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for done, res in enumerate(ex.map(_job, range(n)), start=1):
            if res >= 0:
                missing.append(res)
            if verbose and done % 5000 == 0:
                print(f"  {done}/{n} ({100 * done / n:5.1f}%)")

    waves.flush()
    np.save(_LABEL_NPY, picks.astype(np.float32))

    meta = {
        "n_traces": int(n),
        "n_samples": N_SAMPLES,
        "t_start": T_START,
        "dt": DT,
        "missing_count": len(missing),
        "missing_ids": [int(ids[k]) for k in missing[:50]],
    }
    with open(_META_JSON, "w") as f:
        json.dump(meta, f, indent=2)

    if verbose:
        print(f"[cache] done. {n} traces, {len(missing)} read failures.")
    return meta


def load_cache() -> tuple[np.ndarray, np.ndarray]:
    """Open the cache read-only in memmap mode (does not load it all into RAM)."""
    if not os.path.exists(_WAVE_NPY):
        raise FileNotFoundError("Cache missing. Run build_cache() first.")
    waves = np.load(_WAVE_NPY, mmap_mode="r")
    picks = np.load(_LABEL_NPY)
    return waves, picks


# --------------------------------------------------------------------------- #
# Splits
# --------------------------------------------------------------------------- #
def make_splits(
    n: int,
    fractions: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Random, deterministic (fixed seed) and mutually exclusive partition.

    Shuffling is essential: the files are numbered sequentially and acquisition
    order tends to correlate with experimental conditions (depth, rock sample,
    test session). A sequential-cut split would leak that structure and
    artificially inflate the validation metric.
    """
    assert abs(sum(fractions) - 1.0) < 1e-6, "Fractions must sum to 1.0"
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_train = int(fractions[0] * n)
    n_val = int(fractions[1] * n)
    return (
        np.sort(idx[:n_train]),
        np.sort(idx[n_train:n_train + n_val]),
        np.sort(idx[n_train + n_val:]),
    )


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass
class DatasetConfig:
    """Data pipeline hyperparameters."""

    batch_size: int = 64
    normalization: str = "peak"      # 'peak' | 'std' | 'none'
    seed: int = 42
    fractions: tuple[float, float, float] = (0.70, 0.15, 0.15)

    # --- Input window crop (None, None = whole trace) ---
    # See the WaveformDataset docstring, section "Window crop".
    crop_start_us: float | None = None
    crop_end_us: float | None = None
    crop_margin_us: float = 2.0      # minimum clearance between pick and edge

    # --- Data augmentation (applied ONLY to the training split) ---
    aug_shift_samples: int = 100     # max time shift, in samples (+-10 us)
    aug_noise_std: float = 0.0       # gaussian noise, as a fraction of the peak
    aug_polarity_flip: bool = False  # flips the sign (see dataset docstring)

    shuffle: bool = True


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
class WaveformDataset(keras.utils.PyDataset):
    """Batch generator over the memmapped cache.

    Amplitude normalization
    -----------------------
    'peak' (default): each trace is divided by its own absolute maximum.
        The absolute amplitude of an acoustic trace depends on amplifier gain,
        transducer-sample coupling and medium attenuation — experimental
        variables that carry NO information about the *instant* of first
        arrival. Per-trace normalization removes that nuisance variance and
        preserves the waveform shape, which is what determines the onset.
        (In the inspected data the peak varies ~3x across traces: 0.16 to
        0.45 V.)

    'std': standardizes to zero mean / unit std. More robust to a single
        anomalous spike, but compresses the signal-to-noise ratio when the
        trace is noise-dominated. Available for ablation.

    Data augmentation (training only)
    ---------------------------------
    * Time shift: the trace is shifted by s samples and the label is corrected
      by s*DT. This is the most valuable augmentation here — it teaches the
      network the equivariant relation "signal shifts => pick shifts", which is
      exactly the physics of the problem, and multiplies the effective diversity
      of the set. The edges created by the shift are filled with noise resampled
      from the trace's own pre-trigger window (not with zeros, which would
      introduce an artificial DC step — a false onset).
    * Polarity flip: valid when source/receiver polarity is not standardized;
      the arrival instant does not change. Off by default because in
      single-source laboratory tests polarity is usually consistent, and
      flipping would destroy that legitimate cue.

    Window crop (`crop_start_us` / `crop_end_us`)
    --------------------------------------------
    98% of the picks lie in [-14, +14] us, but the trace spans 250 us. The
    network spends most of its computation on samples that never contain the
    first arrival. Cropping to [-30, +60] us keeps 99.8% of the picks and
    reduces the input to 900 samples (36% of the cost), shrinking the dense
    head's flattened vector from 2496 to 896.

    TWO IMPORTANT CONSEQUENCES, both handled here:

    1. THE TARGET BECOMES RELATIVE TO THE WINDOW START. With a randomly placed
       crop the network has no way to know where the window begins on the
       absolute axis — it only sees the cropped content. Asking for an absolute
       time would be asking for the impossible. The delivered target is
       `y_abs - t(window start)`; use `to_absolute_us()` to return to the
       physical axis. MAE, RMSE and the hit rates are invariant to that constant
       offset, so the metrics remain directly comparable to the whole-trace
       model's.

    2. AUGMENTATION GETS BETTER, NOT WORSE. With cropping, the time shift is
       performed by SLIDING THE WINDOW over the complete trace instead of
       filling the edge with synthetic noise. Every delivered sample is real
       data. The shift is drawn within the range that keeps the pick at least
       `crop_margin_us` away from the edge.

    The few traces (~0.2%) whose pick falls outside the window become impossible
    examples. They are not discarded — removing hard examples would inflate the
    metric artificially. The Huber loss bounds the damage they cause, and
    `get_datasets()` reports how many there are.
    """

    def __init__(
        self,
        waves: np.ndarray,
        picks: np.ndarray,
        indices: _Seq[int],
        cfg: DatasetConfig,
        training: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.waves = waves
        self.picks = picks
        self.indices = np.asarray(indices, dtype=np.int64)
        self.cfg = cfg
        self.training = training
        self._rng = np.random.default_rng(cfg.seed + (1 if training else 0))
        self._order = self.indices.copy()
        if self.training and cfg.shuffle:
            self._rng.shuffle(self._order)

        # -- input window geometry --
        self.cropped = (cfg.crop_start_us is not None
                        and cfg.crop_end_us is not None)
        if self.cropped:
            i0 = int(round((cfg.crop_start_us - T_START) / DT))
            i1 = int(round((cfg.crop_end_us - T_START) / DT))
            self.i0 = int(np.clip(i0, 0, N_SAMPLES - 2))
            self.i1 = int(np.clip(i1, self.i0 + 2, N_SAMPLES))
        else:
            self.i0, self.i1 = 0, N_SAMPLES
        self.width = self.i1 - self.i0

    # -- Geometry / axis conversion ------------------------------------------ #
    @property
    def input_length(self) -> int:
        """Network input length — pass this to `build_model`."""
        return self.width

    @property
    def window_start_us(self) -> float:
        """Absolute time of the window's first sample (offset=0)."""
        return T_START + self.i0 * DT

    @property
    def target_offset_us(self) -> float:
        """Constant to add to predictions to return to the absolute axis."""
        return self.window_start_us if self.cropped else 0.0

    def to_absolute_us(self, y) -> np.ndarray:
        """Convert a window target/prediction to the absolute time axis."""
        return np.asarray(y, dtype=np.float64) + self.target_offset_us

    def true_targets(self) -> np.ndarray:
        """Labels in the SAME convention the generator delivers, in emitted order.

        Use this (and not `picks[indices]`) when comparing against
        `model.predict`, so the relative/absolute convention can never fall out
        of sync.
        """
        return self.picks[self._order].astype(np.float64) - self.target_offset_us

    # -- PyDataset API -------------------------------------------------------- #
    def __len__(self) -> int:
        return int(np.ceil(len(self._order) / self.cfg.batch_size))

    def __getitem__(self, i: int):
        bs = self.cfg.batch_size
        sel = self._order[i * bs:(i + 1) * bs]

        # np.sort speeds up the memmap read (more sequential disk access)
        order = np.argsort(sel)
        sel_sorted = sel[order]
        x = np.asarray(self.waves[sel_sorted], dtype=np.float32).copy()
        y = self.picks[sel_sorted].astype(np.float32).copy()
        # undo the sorting so batch position does not correlate with ID
        inv = np.argsort(order)
        x, y = x[inv], y[inv]

        if self.cropped:
            # sliding window over the complete trace (no synthetic padding) and
            # target relative to the window start
            x, y = self._crop(x, y)
            if self.training:
                x, y = self._augment_amplitude(x, y)
        elif self.training:
            x, y = self._augment(x, y)

        x = self._normalize(x)
        return x[..., np.newaxis], y[:, np.newaxis]

    def on_epoch_end(self):
        if self.training and self.cfg.shuffle:
            self._rng.shuffle(self._order)

    # -- Internals ------------------------------------------------------------ #
    def _normalize(self, x: np.ndarray) -> np.ndarray:
        mode = self.cfg.normalization
        if mode == "peak":
            scale = np.max(np.abs(x), axis=1, keepdims=True)
            return x / np.maximum(scale, 1e-8)
        if mode == "std":
            mu = x.mean(axis=1, keepdims=True)
            sd = x.std(axis=1, keepdims=True)
            return (x - mu) / np.maximum(sd, 1e-8)
        if mode == "none":
            return x
        raise ValueError(f"invalid normalization: {mode!r}")

    def _crop(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Crop the window and convert the target to window-relative time.

        During training the window slides randomly (shift augmentation, but with
        real data instead of synthetic padding). The shift is constrained to
        keep (a) the window inside the trace and (b) the pick at least
        `crop_margin_us` away from each edge.
        """
        b = x.shape[0]
        off = np.zeros(b, dtype=np.int64)

        if self.training and self.cfg.aug_shift_samples > 0:
            m = int(self.cfg.aug_shift_samples)
            margin = int(round(self.cfg.crop_margin_us / DT))
            pick_idx = (y.astype(np.float64) - T_START) / DT

            # range of offsets that keeps the window inside the trace
            lo = np.full(b, max(-m, -self.i0), dtype=np.float64)
            hi = np.full(b, min(m, N_SAMPLES - self.i1), dtype=np.float64)
            # ... and the pick inside the window, with clearance
            lo = np.maximum(lo, np.ceil(pick_idx - self.i1 + margin))
            hi = np.minimum(hi, np.floor(pick_idx - self.i0 - margin))

            ok = lo <= hi          # empty => pick outside the window: keep offset 0
            u = self._rng.random(b)
            cand = np.floor(lo + u * (hi - lo + 1))
            off = np.where(ok, np.clip(cand, lo, hi), 0).astype(np.int64)

        rows = np.arange(b)[:, None]
        cols = (self.i0 + off)[:, None] + np.arange(self.width)[None, :]
        x_out = x[rows, cols]
        y_out = y - (T_START + (self.i0 + off) * DT).astype(np.float32)
        return x_out, y_out.astype(np.float32)

    def _augment_amplitude(self, x: np.ndarray, y: np.ndarray):
        """Augmentations that leave the time axis alone (used in crop mode)."""
        cfg = self.cfg
        if cfg.aug_polarity_flip:
            flip = self._rng.random(x.shape[0]) < 0.5
            x[flip] *= -1.0
        if cfg.aug_noise_std > 0:
            peak = np.max(np.abs(x), axis=1, keepdims=True)
            x = x + self._rng.normal(
                0.0, cfg.aug_noise_std, size=x.shape
            ).astype(np.float32) * peak
        return x, y

    def _augment(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cfg = self.cfg
        b, n = x.shape

        if cfg.aug_shift_samples > 0:
            m = cfg.aug_shift_samples
            shifts = self._rng.integers(-m, m + 1, size=b)
            # pre-trigger window (t < -20 us) used as a noise reservoir
            noise_pool = x[:, :300]
            for k in range(b):
                s = int(shifts[k])
                if s == 0:
                    continue
                new_pick = y[k] + s * DT
                # drop the shift if it would push the pick off the axis
                if not (T_START + 5 * DT <= new_pick <= T_END - 5 * DT):
                    continue
                fill = self._rng.choice(noise_pool[k], size=abs(s), replace=True)
                if s > 0:
                    x[k] = np.concatenate([fill, x[k, :-s]])
                else:
                    x[k] = np.concatenate([x[k, -s:], fill])
                y[k] = new_pick

        if cfg.aug_polarity_flip:
            flip = self._rng.random(b) < 0.5
            x[flip] *= -1.0

        if cfg.aug_noise_std > 0:
            peak = np.max(np.abs(x), axis=1, keepdims=True)
            x += self._rng.normal(
                0.0, cfg.aug_noise_std, size=x.shape
            ).astype(np.float32) * peak

        return x, y


# --------------------------------------------------------------------------- #
# Factory
# --------------------------------------------------------------------------- #
def get_datasets(
    cfg: DatasetConfig | None = None,
    verbose: bool = True,
) -> tuple[WaveformDataset, WaveformDataset, WaveformDataset]:
    """Return (train, val, test). Requires build_cache() to have been run."""
    cfg = cfg or DatasetConfig()
    waves, picks = load_cache()
    tr, va, te = make_splits(len(picks), cfg.fractions, cfg.seed)

    train = WaveformDataset(waves, picks, tr, cfg, training=True)
    # validation/test: no shuffle and no augmentation — reproducible metrics
    val = WaveformDataset(waves, picks, va, cfg, training=False)
    test = WaveformDataset(waves, picks, te, cfg, training=False)

    if verbose:
        print(f"train={len(tr)}  validation={len(va)}  test={len(te)}  "
              f"(batches: {len(train)}/{len(val)}/{len(test)})")
        if train.cropped:
            a = train.window_start_us
            b = T_START + train.i1 * DT
            mg = cfg.crop_margin_us
            inside = (picks >= a + mg) & (picks <= b - mg)
            n_out = int((~inside).sum())
            print(f"window [{a:g}, {b:g}] us -> {train.width} samples "
                  f"({train.width / N_SAMPLES:.0%} of the trace)")
            print(f"picks inside the window (clearance {mg:g} us): "
                  f"{inside.mean():.3%}  |  outside: {n_out} traces "
                  f"-> unrecoverable error floor")
            print(f"target = time RELATIVE to the window start "
                  f"(add {train.target_offset_us:+g} us for the absolute axis)")
        else:
            print(f"window: whole trace ({train.width} samples), "
                  f"target in absolute time")
    return train, val, test


def time_axis() -> np.ndarray:
    """Time axis in us, for plotting."""
    return T_START + np.arange(N_SAMPLES, dtype=np.float32) * DT


def get_raw_split(split: str = "test", cfg: DatasetConfig | None = None):
    """Direct access to a split's indices (useful for inspection/plots)."""
    cfg = cfg or DatasetConfig()
    waves, picks = load_cache()
    tr, va, te = make_splits(len(picks), cfg.fractions, cfg.seed)
    idx = {"train": tr, "val": va, "test": te}[split]
    return waves, picks, idx


if __name__ == "__main__":
    build_cache()
    c = DatasetConfig(batch_size=8)
    tr, va, te = get_datasets(c)
    xb, yb = tr[0]
    print("batch X:", xb.shape, xb.dtype, "| min/max:", xb.min(), xb.max())
    print("batch y:", yb.shape, yb.ravel()[:8])
