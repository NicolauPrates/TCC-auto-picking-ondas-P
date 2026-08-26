"""
run_logger.py
=============
Self-describing record of each run (training + evaluation), so that ablations
remain comparable months later without relying on memory.

The problem this solves
-----------------------
Running the notebook twice with different configurations overwrites the
checkpoint, the history, the CSVs and the figures — and the comparison between
the two configurations, which was the whole point, is silently lost. Here every
run gets its own folder, stamped with date/time and a descriptive tag:

    runs/
      2026-07-21_1945__window_m30_60/
          summary.txt             (human-readable)
          summary.json            (same content, machine-readable)
          model.keras
          history.csv
          training_log.csv
          test_predictions.csv
          method_comparison.csv
          figures/*.png|.pdf

Design principle: NOTHING IS TYPED BY HAND
------------------------------------------
The report is generated from the configuration objects themselves
(`dataclasses.asdict(cfg)`). When a new hyperparameter is added to
`DatasetConfig`, it starts appearing in the report automatically. A hand-kept
list goes stale without warning, and the result is a run whose configuration can
no longer be reconstructed — precisely the failure this module exists to
prevent.

Why ONE json and not two
------------------------
`summary.txt` and `summary.json` come from the same call and the same data
structure. Splitting "config" and "metrics" into files written at different
moments would open the door to their diverging, which is the same kind of
inconsistency this module fights.
"""

from __future__ import annotations

import json
import os
import platform
from dataclasses import asdict, is_dataclass
from datetime import datetime

import pandas as pd

RUNS_DIR = "runs"


# --------------------------------------------------------------------------- #
# Descriptive tag
# --------------------------------------------------------------------------- #
def _fmt_us(v: float) -> str:
    """-30.0 -> 'm30' ; 60.0 -> '60' (folder names dislike signs)."""
    s = f"{v:g}".replace("-", "m").replace(".", "p")
    return s


def tag_from_config(cfg, extra: str = "") -> str:
    """Short, readable tag derived from the configuration.

    The input window goes into the name because it is the ablation currently
    under way. To distinguish other variations (normalization, network width,
    ...), pass `extra` — for example `tag_from_config(cfg, extra="norm_std")`.
    """
    if getattr(cfg, "crop_start_us", None) is None or \
       getattr(cfg, "crop_end_us", None) is None:
        base = "full_trace"
    else:
        base = f"window_{_fmt_us(cfg.crop_start_us)}_{_fmt_us(cfg.crop_end_us)}"
    return f"{base}__{extra}" if extra else base


# --------------------------------------------------------------------------- #
# Run
# --------------------------------------------------------------------------- #
class Run:
    """One run: its own folder, metadata sections and a final report.

    Typical use:

        run = Run(tag_from_config(cfg))
        run.section("DATA", cfg)              # a dataclass goes straight in
        run.save(status="in progress")        # before training
        ...
        run.section("TEST", metrics)
        run.save(status="completed")          # afterwards

    `save()` may be called as many times as wanted; it always rewrites the whole
    report from the current state.
    """

    def __init__(self, tag: str, base: str = RUNS_DIR, verbose: bool = True):
        self.started = datetime.now()
        self.tag = tag
        self.id = f"{self.started:%Y-%m-%d_%H%M}__{tag}"
        self.dir = os.path.join(base, self.id)
        self.figdir = os.path.join(self.dir, "figures")
        os.makedirs(self.figdir, exist_ok=True)
        self._sections: dict[str, dict] = {}

        self.section("ENVIRONMENT", {
            "python": platform.python_version(),
            "system": f"{platform.system()} {platform.release()}",
        })
        if verbose:
            print(f"Run: {self.id}")
            print(f"  folder  : {os.path.abspath(self.dir)}")
            print(f"  figures : {self.figdir}")

    # -- paths --------------------------------------------------------------- #
    def path(self, name: str) -> str:
        """Path of a file inside this run's folder."""
        return os.path.join(self.dir, name)

    # -- metadata ------------------------------------------------------------ #
    def section(self, name: str, data) -> "Run":
        """Add to (or complete) a section. Accepts a dataclass or a dict.

        Keys must be unique across sections — `collect_runs()` flattens
        everything by key name to build the comparison table. When recording
        metrics from different methods, prefix them ('hybrid_mae_us').
        """
        if is_dataclass(data) and not isinstance(data, type):
            data = asdict(data)
        self._sections.setdefault(name, {}).update(dict(data))
        return self

    # -- report -------------------------------------------------------------- #
    def _render_txt(self, status: str) -> str:
        end = datetime.now()
        dur = end - self.started
        sec = int(dur.total_seconds())
        dur_txt = f"{sec // 3600}h{(sec % 3600) // 60:02d}m{sec % 60:02d}s" \
            if sec >= 3600 else f"{sec // 60}m{sec % 60:02d}s"

        width = 78
        lines = [
            f"RUN  {self.id}",
            "=" * width,
            f"{'start':<30} {self.started:%Y-%m-%d %H:%M:%S}",
            f"{'end':<30} {end:%Y-%m-%d %H:%M:%S}",
            f"{'duration':<30} {dur_txt}",
            f"{'status':<30} {status}",
            "",
        ]
        for name, data in self._sections.items():
            lines.append(f"--- {name} " + "-" * max(0, width - len(name) - 5))
            for k, v in data.items():
                lines.append(f"{k:<30} {_fmt_value(v)}")
            lines.append("")
        return "\n".join(lines)

    def save(self, status: str = "completed", verbose: bool = False) -> str:
        """Write summary.txt and summary.json. Idempotent."""
        end = datetime.now()
        payload = {
            "id": self.id,
            "tag": self.tag,
            "start": self.started.isoformat(timespec="seconds"),
            "end": end.isoformat(timespec="seconds"),
            "duration_s": int((end - self.started).total_seconds()),
            "status": status,
            "sections": self._sections,
        }
        with open(self.path("summary.json"), "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False, default=str)
        txt = self._render_txt(status)
        with open(self.path("summary.txt"), "w", encoding="utf-8") as f:
            f.write(txt)
        if verbose:
            print(txt)
        return self.dir


def _fmt_value(v) -> str:
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:.6g}"
    if isinstance(v, (list, tuple)):
        return ", ".join(_fmt_value(x) for x in v)
    return str(v)


# --------------------------------------------------------------------------- #
# Comparison across runs
# --------------------------------------------------------------------------- #
# The most useful columns for the ablation table, in the order they make sense
# to read. Keys missing from a run become NaN (old or interrupted run) instead
# of breaking the table.
ABLATION_COLUMNS = [
    "status", "window", "input_length", "normalization",
    "aug_shift_samples", "huber_delta", "parameters", "epochs_requested",
    "epochs_run", "best_epoch", "val_mae_us",
    "mae_us", "rmse_us", "medae_us", "acc_0p5us", "acc_1us", "acc_2us",
    "duration_s",
]


def _describe_window(row: dict) -> str:
    """Readable column for the input window.

    `crop_start_us=None` becomes `null` in JSON and NaN in the DataFrame, which
    is visually confusable with "missing key". A textual column removes the
    ambiguity in the ablation table.
    """
    a, b = row.get("crop_start_us"), row.get("crop_end_us")
    if a is None or b is None:
        return "whole trace"
    return f"[{a:g}, {b:g}] us"


def collect_runs(base: str = RUNS_DIR, full: bool = False) -> pd.DataFrame:
    """Scan `runs/` and build the comparison table of every run.

    This table is the thesis's ablation table — it fills itself in as runs
    accumulate.

    `full=True` returns every recorded key, not only `ABLATION_COLUMNS`.
    """
    if not os.path.isdir(base):
        return pd.DataFrame()

    rows = []
    for name in sorted(os.listdir(base)):
        p = os.path.join(base, name, "summary.json")
        if not os.path.isfile(p):
            continue
        try:
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
        except (json.JSONDecodeError, OSError):
            continue                       # run interrupted mid-write
        flat = {"id": d.get("id", name), "status": d.get("status"),
                "duration_s": d.get("duration_s")}
        for sec in d.get("sections", {}).values():
            flat.update(sec)
        rows.append(flat)

    if not rows:
        return pd.DataFrame()

    for row in rows:
        row["window"] = _describe_window(row)

    df = pd.DataFrame(rows).set_index("id")
    if full:
        return df
    cols = [c for c in ABLATION_COLUMNS if c in df.columns]
    return df[cols]


if __name__ == "__main__":
    df = collect_runs()
    if df.empty:
        print("No runs recorded in runs/ yet.")
    else:
        print(df.to_string())
