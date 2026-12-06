"""
external_data.py
================
Reading and alignment of EXTERNAL datasets (not used in training), to evaluate
the model's generalization.

Motivation
----------
`dataset_2/` was acquired with a different experimental setup and on different
material (a calibration aluminium standard and a carbonate rock sample); `dataset_3/` holds
two more records from the same acquisition system, on a Berea sandstone sample
under two stress states (`.psdata` files, see `read_psdata()`). Testing the model
on it measures **generalization**, not performance on the source distribution —
which is stronger evidence for the defence precisely because it is harder.

Sample codes
------------
The samples are identified **only by an anonymous code** — the data supplier is
confidential and must not be named anywhere in the repository, in results or in
the thesis.

| code | sample | records |
|---|---|---|
| `A01` | aluminium calibration standard, 75 mm | 4 |
| `R01` | carbonate rock sample, length 50.22 mm, diameter 37.59 mm | 12 |
| `R02` | Berea sandstone, length 70.0 mm, diameter 38.06 mm (`dataset_3/`) | 2 |

File names follow `<code>_axial_<MPa>_conf_<MPa>_MPa.csv` (`.psdata` in
`dataset_3/`; stresses zero-padded so the files sort in loading order);
`parse_sample_name()` decodes them. The `dataset_3/` files were copied from the
originals under the coded names; the originals stay in the folder untouched.

Format differences with respect to the training dataset
-------------------------------------------------------
| | training | dataset_2 |
|---|---|---|
| header | 1 line | 3 lines (names + units + blank) |
| columns | `Time (Microsecond)`, `Voltage (V)` | `Time`, `Channel A`, `Channel B` |
| samples | 2,500 | 2,006 |
| time axis | -50.0 to 199.9 us | ~0 to 200.45 us |
| dt | 0.1 us | 0.1 us (same) |

`Channel A` is the acoustic trace and `Channel B` is the trigger pulse — checked
empirically: the RMS of channel A jumps ~19x after the arrival, while channel B
stays constant at ~4.99 V.

THE CENTRAL PROBLEM: TIME ALIGNMENT
-----------------------------------
The architecture uses `Flatten` (and not Global Average Pooling) because picking
is LOCALIZATION — see the `model.py` docstring. The practical consequence is
that the network is **position-sensitive**: it associates an input index with an
output instant. Feeding it a trace on a different time axis produces a
systematically wrong result, and that is not a defect of the model, it is
incorrect usage.

For that reason each external trace is **resampled onto the exact training
grid** (t = -50.0 + 0.1*k, k = 0...2499) by linear interpolation. The label
remains valid without conversion: both the network output and `pick_P_us` refer
to the time axis of the file itself.

THE PRE-TRIGGER REGION DOES NOT EXIST IN THE EXTERNAL DATA
----------------------------------------------------------
Training covers 50 us before t=0; `dataset_2` starts at ~0. When placed on the
grid, indices 0-499 (t from -50 to 0 us) have no data and must be filled — 20%
of the input for the whole-trace model, 33% for the [-30, 60] window model.

`fill="noise"` (default) resamples noise from the trace's own pre-arrival
region. It is the defensible choice: filling with **zeros** would create a DC
step at t=0, i.e. a false onset exactly in the region where the model learned to
look for the arrival — the worst possible artefact for this task. The `"zeros"`
option exists only to measure the sensitivity to that decision.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from data_loader import DT, N_SAMPLES, T_START

TIME_COL = "Time"
SIGNAL_COL = "Channel A"        # acoustic trace (channel B is the trigger)
TRIGGER_COL = "Channel B"
LABELS_CSV = "labels.csv"
FILE_COL = "file_path"
PICK_COL = "pick_P_us"

SAMPLES = {
    "A01": "aluminium calibration standard (75 mm)",
    "R01": "carbonate rock sample (L 50.22 mm, D 37.59 mm)",
    "R02": "Berea sandstone (L 70.0 mm, D 38.06 mm)",
}
_NAME_RE = re.compile(
    r"^(?P<code>[A-Z]\d{2})_axial_(?P<axial>[\d.]+)_conf_(?P<conf>[\d.]+)_MPa"
    r"\.(?:csv|psdata)$"
)


def parse_sample_name(name: str) -> dict:
    """Decode `<code>_axial_<MPa>_conf_<MPa>_MPa.csv` into its fields.

    >>> parse_sample_name("R01_axial_06.0_conf_05.0_MPa.csv")
    {'code': 'R01', 'axial_MPa': 6.0, 'confining_MPa': 5.0}
    """
    m = _NAME_RE.match(os.path.basename(name))
    if not m:
        raise ValueError(f"file name does not follow the sample-code scheme: {name!r}")
    return {"code": m["code"], "axial_MPa": float(m["axial"]),
            "confining_MPa": float(m["conf"])}


def short_label(name: str) -> str:
    """Compact label for plot titles, e.g. 'R01 ax 6.0 / cf 5.0 MPa'."""
    p = parse_sample_name(name)
    return f"{p['code']} ax {p['axial_MPa']:g} / cf {p['confining_MPa']:g} MPa"


@dataclass
class ExternalData:
    """External dataset already aligned to the training time grid."""

    names: list[str]
    grid: np.ndarray           # (N, 2500) resampled onto the training grid
    picks: np.ndarray          # (N,) arrival time in us, file axis
    raw: list[np.ndarray]      # original traces, without resampling
    times: list[np.ndarray]    # original time axis of each trace
    filled_fraction: float     # fraction of the grid that was fabricated
    shift_us: float = 0.0      # applied delta (t_grid = t_file - delta)

    def __len__(self) -> int:
        return len(self.names)


def read_trace(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Read one external trace (dataset_2 CSV or dataset_3 .psdata).
    Returns (time_us, signal) for the acoustic channel (channel A).

    CSV: `skiprows=[1]` discards the units line `(us),(V),(V)`; the blank line
    that follows becomes an all-NaN row and is dropped next.
    """
    if path.lower().endswith(".psdata"):
        return read_psdata(path)[SIGNAL_COL]
    df = pd.read_csv(path, skiprows=[1]).dropna(how="all")
    t = df[TIME_COL].astype(np.float64).to_numpy()
    a = df[SIGNAL_COL].astype(np.float64).to_numpy()
    ok = np.isfinite(t) & np.isfinite(a)
    return t[ok], a[ok]


def read_psdata(path: str) -> dict:
    """Read a PicoScope 6 `.psdata` file (the format of `dataset_3/`).

    Layout, decoded from the files themselves: a 84-byte header (magic `JWWD`),
    then one gzip member per enabled channel with the raw ADC counts
    (little-endian int16), then 88 bytes and a final gzip member with the
    acquisition settings as UTF-8 XML. The XML gives, for each channel, the time
    axis (`start`, `interval`, `count`), the byte offset and compressed length of
    its data (offsets count from the end of the header), and the input range
    (`inputrange`, in volts) that maps +-`maxadccounts` to volts.

    Returns {"Channel A": (t_us, v), "Channel B": (t_us, v), "range_V": {...}}:
    the same channel names as the dataset_2 CSVs (2,006 samples at 0.1 us), plus
    the full-scale input range of each channel, in volts.
    """
    import gzip
    import xml.etree.ElementTree as ET

    raw = open(path, "rb").read()
    if raw[:4] != b"JWWD":
        raise ValueError(f"not a PicoScope .psdata file: {path!r}")
    header = 0x54
    xml_at = raw.rfind(b"\x1f\x8b\x08")              # last gzip member = settings
    text = gzip.decompress(raw[xml_at:]).rstrip(b"\x00")   # XML is NUL-padded
    root = ET.fromstring(text.decode("utf-8-sig"))

    buf = root.find(".//buffers/buffer")
    ranges = {}                                      # channel index -> volts at full scale
    max_counts = {}
    for i, ch in enumerate(buf.find(".//channelconfig/channels")):
        hi = float(ch.find("probesettings/range/inputrange/max/value").get("value"))
        ranges[i] = hi
        max_counts[i] = float(ch.find("maxadccounts").get("value"))

    out = {}
    for en in buf.find("enabledchannels"):
        ch = int(en.find("channel").get("value"))
        chunk = en.find("collectiontimearray/timechunk")
        start_s = float(chunk.find("start").get("value"))
        dt_s = float(chunk.find("interval").get("value"))
        count = int(chunk.find("count").get("value"))
        b = en.find("values/valuechunk/binary")
        off = header + int(b.find("offset").get("value"))
        n = int(b.find("compressedlength").get("value"))
        counts = np.frombuffer(gzip.decompress(raw[off:off + n]), dtype="<i2")
        if counts.size != count:
            raise ValueError(f"{path}: channel {ch} has {counts.size} samples, "
                             f"XML says {count}")
        t_us = (start_s + np.arange(count) * dt_s) * 1e6
        volts = counts.astype(np.float64) / max_counts[ch] * ranges[ch]
        out[f"Channel {'AB'[ch]}"] = (t_us, volts)
    out["range_V"] = {f"Channel {'AB'[i]}": v for i, v in ranges.items()}
    return out


def to_training_grid(
    t: np.ndarray,
    a: np.ndarray,
    pick_us: float,
    fill: str = "noise",
    rng: np.random.Generator | None = None,
    shift_us: float = 0.0,
) -> tuple[np.ndarray, float]:
    """Resample the trace onto the training grid. Returns (grid, filled fraction).

    The grid is t = T_START + k*DT, k = 0...N_SAMPLES-1, exactly as in training.
    Where the external trace has no data (typically t < 0), the value is
    fabricated according to `fill` — see the module docstring.

    `shift_us` (delta) repositions the trace on the grid: t_grid = t_file -
    delta. It serves to correct the system delay, moving the arrival into the
    range the model was actually trained on. The network's prediction comes out
    on the grid axis; adding delta back returns it to the file axis (see
    `predict`).
    """
    rng = rng or np.random.default_rng(42)
    grid_t = T_START + np.arange(N_SAMPLES, dtype=np.float64) * DT
    t = t - shift_us
    pick_us = pick_us - shift_us

    inside = (grid_t >= t[0]) & (grid_t <= t[-1])
    out = np.empty(N_SAMPLES, dtype=np.float64)
    out[inside] = np.interp(grid_t[inside], t, a)

    n_out = int((~inside).sum())
    if n_out:
        if fill == "zeros":
            out[~inside] = 0.0
        elif fill == "noise":
            # reservoir: the trace's own region before the arrival, with 2 us of
            # clearance so the start of the wavelet is not captured
            quiet = a[t < (pick_us - 2.0)]
            if quiet.size < 20:                  # trace with no usable quiet region
                quiet = a[: max(20, a.size // 20)]
            out[~inside] = rng.choice(quiet, size=n_out, replace=True)
        else:
            raise ValueError(f"invalid fill: {fill!r}")

    return out.astype(np.float32), n_out / N_SAMPLES


def load(
    directory: str = "dataset_2",
    fill: str = "noise",
    seed: int = 42,
    verbose: bool = True,
    shift_us: float = 0.0,
) -> ExternalData:
    """Load the whole external set, already aligned to the training grid."""
    lab = pd.read_csv(os.path.join(directory, LABELS_CSV))
    rng = np.random.default_rng(seed)

    names, grids, picks, raw, times, fracs = [], [], [], [], [], []
    for _, row in lab.iterrows():
        name = str(row[FILE_COL])
        pick = float(row[PICK_COL])
        t, a = read_trace(os.path.join(directory, name))
        g, frac = to_training_grid(t, a, pick, fill, rng, shift_us)
        names.append(name)
        grids.append(g)
        picks.append(pick)
        raw.append(a)
        times.append(t)
        fracs.append(frac)

    data = ExternalData(
        names=names,
        grid=np.stack(grids),
        picks=np.asarray(picks, dtype=np.float64),
        raw=raw,
        times=times,
        filled_fraction=float(np.mean(fracs)),
        shift_us=float(shift_us),
    )

    if verbose:
        print(f"{len(data)} external traces loaded from {directory}/")
        print(f"  picks: {data.picks.min():.2f} to {data.picks.max():.2f} us "
              f"(median {np.median(data.picks):.2f})")
        if shift_us:
            print(f"  shift delta = {shift_us:+.2f} us -> on the grid, the "
                  f"arrival sits at {np.median(data.picks) - shift_us:.2f} us")
        print(f"  fill='{fill}' -> {data.filled_fraction:.1%} of the grid "
              f"fabricated")
    return data


# --------------------------------------------------------------------------- #
# Prediction with a trained model
# --------------------------------------------------------------------------- #
def _normalize(x: np.ndarray, mode: str) -> np.ndarray:
    """Same normalization as `WaveformDataset._normalize`, applied after cropping."""
    if mode == "peak":
        return x / np.maximum(np.max(np.abs(x), axis=1, keepdims=True), 1e-8)
    if mode == "std":
        mu = x.mean(axis=1, keepdims=True)
        sd = x.std(axis=1, keepdims=True)
        return (x - mu) / np.maximum(sd, 1e-8)
    if mode == "none":
        return x
    raise ValueError(f"invalid normalization: {mode!r}")


def predict(
    model,
    data: ExternalData,
    crop_start_us: float | None,
    crop_end_us: float | None,
    normalization: str = "peak",
) -> np.ndarray:
    """Apply the model to the external traces. Returns picks in us, file axis.

    The window and normalization parameters must be **the same used in
    training** — read them from the run's `summary.json`, never from the folder
    name. A normalization different from the training one produces meaningless
    predictions.
    """
    x = data.grid.astype(np.float32)

    if crop_start_us is not None and crop_end_us is not None:
        i0 = int(round((crop_start_us - T_START) / DT))
        i1 = int(round((crop_end_us - T_START) / DT))
        i0 = int(np.clip(i0, 0, N_SAMPLES - 2))
        i1 = int(np.clip(i1, i0 + 2, N_SAMPLES))
        x = x[:, i0:i1]
        offset = T_START + i0 * DT       # target is relative to the window start
    else:
        offset = 0.0

    x = _normalize(x, normalization)
    pred = model.predict(x[..., np.newaxis], verbose=0).ravel()
    # + offset: from the window to the grid axis
    # + data.shift_us: from the grid back to the file axis
    return pred.astype(np.float64) + offset + data.shift_us
