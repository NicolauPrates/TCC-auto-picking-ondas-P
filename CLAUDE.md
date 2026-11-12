# Automatic Travel-Time Picking Using Convolutional Neural Networks

Undergraduate thesis in **Petroleum Engineering**. Goal: train a 1-D CNN that
automatically marks the compressional-wave (P-wave) arrival time on laboratory
acoustic traces, replacing manual picking.

**Official title** (use it verbatim on covers, slides and any document produced
for the advisor): *AUTOMATIC TRAVEL-TIME PICKING USING CONVOLUTIONAL NEURAL
NETWORKS*.

---

## Environment — read before running anything

**The official environment is the conda env `ia_petroleo`** — the one VS Code
uses as the notebook kernel since 2026-11. Its interpreter is
`C:\Users\Pinguim\anaconda3\envs\ia_petroleo\python.exe`. Calling `python`
directly **fails**: PATH resolves to the Microsoft Store stub, which exits with
an error asking for installation. `conda` is not on PATH either (it lives at
`C:\Users\Pinguim\anaconda3\Scripts\conda.exe`).

```powershell
& "C:\Users\Pinguim\anaconda3\envs\ia_petroleo\python.exe" script.py
```

Python 3.11.16 · TensorFlow 2.21.0 · Keras 3.15.1 · NumPy 2.4.6 · pandas 3.0.5 ·
matplotlib 3.11.0 · CPU training (no GPU). Scripts outside `code/` need
`sys.path.insert(0, r"C:\TCC\code")`.

The Anaconda **base** env (`anaconda3\python.exe`, Keras 3.10) is legacy: it
trained the July runs but cannot load checkpoints saved by Keras 3.15 (pitfall 8).
Moving to `ia_petroleo` was verified to change nothing: the train/val/test split
is bit-identical under NumPy 1.26 and 2.4, CNN predictions agree to < 1e-5 µs and
the classical picks are identical.

The **GitHub CLI** is at `C:\Program Files\GitHub CLI\gh.exe` and is **not on
PATH** in tool shells — call it by its full path.

---

## Language convention

**Everything in the repository is written in English** — code, comments,
docstrings, figure labels, documentation, commit messages and run records.
Only the live conversation with the user is in Portuguese.

---

## Structure

```
C:\TCC\
  CLAUDE.md              this file
  README.md              entry point for outsiders (the advisor)
  requirements.txt       exact package versions
  code/
    data_loader.py       pipeline (.npy cache + memmap + generator + cropping)
    model.py             1-D CNN architecture + HuberUs + metrics
    baselines.py         classical pickers (STA/LTA, AIC, hybrid)
    run_logger.py        self-describing record of each run
    external_data.py     reading/alignment of external datasets
    eval_external.py     generalization evaluation on dataset_2
    evaluate_splits.py   every metric on train/test/external, CNN vs classical
    label_checks.py      trigger-level test, geometric bound, window-vs-whole subset
    TCC_Training.ipynb   main control panel
    Manual_pickings.csv  training labels (49,213 rows)
    dataset/             49,213 CSVs                    [not versioned]
    dataset_2/           16 external CSVs + labels.csv  [versioned, 1.1 MB]
    cache/               waveforms_f32.npy, 469 MB      [not versioned]
    runs/                one folder per training run
    external_evaluation/ results of the dataset_2 test
    evaluation/          train/test/external metric tables (evaluate_splits.py)
    figures/             dataset-level figures
    artifacts/           legacy of the 2-epoch runs (before run_logger)
  references/
    papers/              PDFs
    LITERATURE_NOTES.md  structured summary of each paper
  text/
    OUTLINE.md           map of thesis section <-> result already produced
```

---

## Data

### Training — `dataset/`

| | |
|---|---|
| Traces | 49,213 (IDs 1-49213, none missing, no null labels) |
| Samples per trace | 2,500 |
| Sampling rate | 10 MHz (dt = 0.1 µs) |
| Time axis | −50.0 to +199.9 µs |
| Label | P arrival time in µs, relative to the *trigger* |

Pick distribution: median 1.4 µs; 98% within [−14, +14]; **heavy tail** out to
+135.2 µs. It is that tail which justifies Huber instead of MSE.

**Source (cite it — licence CC BY 4.0):** Guo, Vanorio & Ding (2024), Stanford
Digital Repository — waveforms doi:10.25740/zq638ms9681, picks
doi:10.25740/mz374gr4108; described in Guo, Vanorio & Ding (2025, *Rock Mech.
Rock Eng.* 58:3073–3091), who trained AE-PNet (modified PhaseNet) on the same
data. The local copy came by e-mail from the first author and has 49,213
waveforms; the repository and the paper say 49,212.

**Time origin (checked by `label_checks.py`, 2026-11-11):** t = 0 is the
acquisition trigger (0.5 V, positive slope), **common to all channels of an
event**: 59.8% of the waveforms never reach 0.5 V; 13.8% cross it at t = 0
(the triggering channel — 99.7% of their picks ≤ 0, median −2.4 µs); the rest
have median +2.2 µs. Geometric bound d_max/V_P = 55.5 mm / 3.151 km/s
(V_P from Ding et al. 2023) = 17.6 µs: 0.62% of picks above it (impossible for
the triggering event), 0.53% below −17.6 µs.

⚠️ **The labels CSV header contains a typo**: `"P-wave arrrival relative to
trigger time (microsecond)"` — with three `r`. `data_loader._find_pick_column()`
searches by substring precisely to tolerate it.

### External — `dataset_2/`

16 traces of **different material**, identified **only by anonymous sample
codes**:

| code | sample | records |
|---|---|---|
| `A01` | aluminium calibration standard, 75 mm | 4 |
| `R01` | rock sample, length 50.22 mm, diameter 37.59 mm, axial stress 6-40 MPa | 12 |

Files are named `<code>_axial_<MPa>_conf_<MPa>_MPa.csv`
(`external_data.parse_sample_name()` decodes them).

⚠️ **Confidentiality: the data supplier must never be named** — not in file
names, code, comments, results, figures, the thesis or commit messages. Refer to
the samples only by their codes. Format **incompatible** with training,
handled by `external_data.py`:

| | training | dataset_2 |
|---|---|---|
| header | 1 line | 3 (names + units + blank) |
| columns | `Time (Microsecond)`, `Voltage (V)` | `Time`, `Channel A`, `Channel B` |
| samples | 2,500 | 2,006 |
| time axis | −50.0 to 199.9 µs | ~0 to 200.45 µs |
| dt | 0.1 µs | 0.1 µs (same) |

`Channel A` is the signal, `Channel B` is the trigger (~4.99 V constant) —
verified by the 19× RMS jump after the arrival. The `pick_P_us` in `labels.csv`
**includes the system delay** (t=0 is the electrical pulse), so the picks all
land around ~19 µs — the 99.4th percentile of the training distribution.

---

## Design decisions and why

The full rationale lives in the modules' *docstrings* — it is direct material
for the methodology chapter. Summary of what is already settled, so it is not
relitigated:

- **No Global Average Pooling.** Picking is *localization*; GAP is
  translation-invariant and would erase exactly the temporal position
  information that is the answer. The encoder preserves the time axis and the
  head uses `Flatten`.
  **Practical consequence:** the network is position-sensitive, so any new data
  must be aligned to the training time grid before inference.
- **Decreasing kernels 9→7→5→3**, matched to the wavelet period at 10 MHz.
- **MaxPooling** as an energy detector — analogous to what STA/LTA computes.
- **Dropout only in the dense head**, never in the convolutional blocks.
- **Loss `HuberUs(delta=2.0 µs)`** — quadratic below 2 µs, linear above.
- **`.npy` cache + memmap.** The conversion runs once (`build_cache()`,
  idempotent).
- **Deterministic split** (seed 42, 70/15/15) shuffled by ID.
- **Baselines calibrated on validation**, never on test — the same treatment
  given to the network.

---

## Known pitfalls (each one cost time once)

1. **Keras 3.10 bug:** `keras.losses.Huber.get_config()` **does not serialize
   `delta`** — on reloading a checkpoint it silently reverts to 1.0. That is why
   `HuberUs` exists in `model.py`. Do not swap it for `keras.losses.Huber`.

2. **Relative target with window cropping.** With `crop_*` active the generator
   delivers the target **relative to the window start**. Use
   `test_ds.true_targets()` and `to_absolute_us()`. Writing
   `picks_all[test_idx]` gives a constant 30 µs error, silently, with the curves
   still looking fine.

3. **Notebook CWD.** In VS Code the kernel may start in `C:\TCC` rather than
   `C:\TCC\code`. The first cell (bootstrap) fixes it — it must run before
   anything else.

4. **Overwriting between runs.** Solved by `run_logger.py`: each run writes to
   `runs/<date>__<tag>/`. Do not go back to writing to fixed paths.

5. **The folder tag is not the configuration.** The notebook's `EXTRA` field is
   typed by hand and has already diverged: a run labelled `norm_std` actually
   ran with `peak` (fixed on 2026-08-23). **Always read `summary.json`**, which
   is generated from the `dataclass` itself and cannot diverge. The
   normalization ablation **has never actually been run**.

6. **Compare against a trivial predictor before celebrating.** In the external
   test a constant beats the CNN (see below). Whenever the label range is
   narrow, compute the MAE of "always predict the median" before reporting.

7. **Filling a missing region with zeros creates a false onset.** On data with
   no pre-trigger region, zero-filling produces a DC step that the network reads
   as an arrival: MAE 5.03 µs against 0.38 µs when filling with noise taken from
   the trace itself.

8. **Run everything in `ia_petroleo`, not in the base env.** The 2026-11-07 run
   was saved with **Keras 3.15.1**; the base env's Keras 3.10 cannot load it
   (`HeNormal` gained `input_axes`/`output_axes`). Keras 3.15 does load the July
   checkpoints saved by 3.10. `eval_external.py` skips unloadable checkpoints
   with a warning. Check `metadata.json` inside a `.keras` file to see which
   Keras saved it.

9. **Never compute train-set metrics through the training generator.** It
   shifts every trace randomly (augmentation) and shuffles; build a
   `WaveformDataset(..., training=False)` instead, as `evaluate_splits.py` does.

---

## Conventions

- **Everything in English**, including comments, docstrings and figure labels.
- **Units always in µs**, never in samples or normalized values.
- Figures saved as **PNG 300 dpi + vector PDF** via `save_fig()`.
- Ablations: change **one** variable at a time and keep `seed=42`.
- **Metrics** (all from `baselines.pick_metrics`): MAE, MSE (µs²), RMSE, MedAE,
  bias, R² (standard, 1 − SS_res/SS_tot) and hit rates ≤0.5/1/2/5 µs.
  **No MAPE** — decided with the author: picks are relative to the trigger, many
  negative or near zero, so a percentage error is undefined.
- R² is relative to each set's own label spread and **not comparable across
  sets**; on the external test (0.71 µs label range) it is strongly negative for
  every method — not a bug.

---

## Current state (2026-11-10)

Pipeline complete and validated. **Reference models** (both
`normalization="peak"`; the only difference is the window):

- **window [−30, 60]: `runs/2026-11-07_1233__window_m30_60`** — trained in
  `ia_petroleo`. It is an exact reproduction of `2026-07-22_1914__window_m30_60`
  (identical metrics to 6 decimals), which it replaces as the reference.
- **whole trace: `runs/2026-07-30_1936__full_trace`**.

### Test-set results (7,383 traces, identical for every method)

| method | MAE | MSE | RMSE | MedAE | bias | R² | ≤1 µs | ≤2 µs |
|---|---|---|---|---|---|---|---|---|
| **CNN whole trace** | **0.862** | **9.24** | **3.040** | **0.315** | +0.043 | **0.754** | **82.1%** | 91.3% |
| CNN window [−30,60] | 0.917 | 10.54 | 3.246 | 0.371 | +0.090 | 0.719 | 79.5% | 90.8% |
| Hybrid STA/LTA→AIC | 3.323 | 275.8 | 16.61 | 0.500 | +1.822 | −6.35 | 72.2% | 84.3% |
| STA/LTA | 4.514 | 304.7 | 17.46 | 1.300 | +3.575 | −7.12 | 36.8% | 66.2% |
| AIC (whole trace) | 57.89 | 4253 | 65.21 | 61.40 | +57.50 | −112 | 8.9% | 10.5% |

### Train / test / external (`evaluate_splits.py`, `evaluation/2026-11-10_1811__all_splits/`)

| method | MAE train | MAE test | MAE external | R² train | R² test |
|---|---|---|---|---|---|
| CNN whole trace | 0.676 | 0.862 | 0.382 (B) / 1.507 (A) | 0.854 | 0.754 |
| CNN window | 0.832 | 0.917 | 1.043 (B) / 3.284 (A) | 0.789 | 0.719 |
| Hybrid | 3.529 | 3.323 | 7.088 | −6.92 | −6.35 |
| STA/LTA | 4.695 | 4.514 | 1.403 | −7.65 | −7.12 |
| AIC | 58.24 | 57.89 | 81.49 | −116 | −112 |

- **Overfitting is moderate:** whole trace 0.676 → 0.862 µs from train to test
  (R² 0.854 → 0.754); window 0.832 → 0.917 µs. Train metrics measure
  overfitting, not quality.
- **The classical pickers score the same on train and test** (never fitted), which
  confirms the test set is representative of the training distribution.
- **Classical R² is strongly negative** (worse than always answering the mean),
  driven by their catastrophic failures — the same story RMSE tells.
- External R² is negative for everyone (−4 for the best CNN): 0.71 µs label range.

### Training cost

| | epochs | s/epoch | duration | parameters |
|---|---|---|---|---|
| whole trace | 54 of 60 (best: 42) | 51.4 | 1h19m | 447,761 |
| window [−30,60] | 46 of 60 (best: 34) | 16.3 | 23m | 242,961 |

`EarlyStopping` (patience 12) stopped both before 60 — that is the designed
behaviour, not a failure.

### Important readings

- **The whole trace wins, but barely.** Comparing on the **same subset** (the
  7,371 traces inside the window, excluding the 12 outside): 0.794 vs 0.833 µs —
  an advantage of 0.04 µs, ~5%. On 44.5% of the traces the window is better. The
  price of that advantage is **3.15× more training time and 84% more
  parameters**. For the defence, the cost-benefit argument favours the window.
- **The CNN's gain is robustness, not average precision.** The hybrid has a
  MedAE of 0.500 µs (competitive) but an RMSE of 16.6 µs: precise when it works,
  catastrophic on a minority. The whole-trace CNN beats the hybrid on **69.2%**
  of the traces, **gaining 3.92 µs where it wins and losing 0.83 µs where it
  loses**. That asymmetry is the central argument of the defence.
- **STA/LTA's bias is +3.575 µs** — the structural delay predicted by theory,
  measured.
- **Whole-trace AIC fails because of a method limitation**, not a bug: the
  implementation hits a pure variance step on the exact sample; it is the
  wavelet decay that displaces the global minimum.

---

## External test on `dataset_2` (2026-08-23, re-run 2026-11-10 in ia_petroleo)

Run with `eval_external.py --runs <ids>`. Figure E1 now also shows the three
classical picks. **Result with an important caveat.**

- **What worked:** with no alignment correction at all, the network had a bias
  of **−0.006 µs** and **did not fire on the electrical transient in any of the
  16 traces** (minimum prediction 14.26 µs; the transient sits at t≈0 and is 11×
  the noise, being the global peak in 9 of the 16). It localizes the arrival on
  new material, with an artefact it had never seen — real evidence of
  generalization.
- **What did not work:** a **constant predictor (19.22 µs) reaches MAE 0.189 µs
  against 0.382 µs for the CNN's best configuration**. And the network does not
  reproduce the physical trend: the labels correlate with axial stress at
  r = −0.960, the CNN at r = −0.389.
- **Why:** the label range (0.71 µs, from 18.81 to 19.52) is **smaller than the
  model's precision** (MAE 0.86 µs). The set has no statistical power to assess
  precision — any method with ~0.9 µs resolution fails to resolve differences of
  0.05 µs.
- **Why the hybrid fails here (MAE 7.09 µs), visible in figure E1:** on the R01
  traces it picks at ~1 µs, inside the electrical transient. The 5 µs guard only
  protects its STA/LTA stage; the AIC refinement window is shifted backwards
  (1.5 × refine_us = 30 µs) and reaches into the transient.

**How to report it in the thesis:** the model localizes the arrival on new
material (bias ≈ 0, no correction), but these 16 traces do not allow assessing
precision. Measuring precision would require an external set with arrivals
spread over tens of µs, not concentrated within 0.7 µs.

---

## GitHub

**Private** repository: `NicolauPrates/TCC-auto-picking-ondas-P` (branch `main`).

- `dataset/` (2.84 GB) ships via **Release** (tag `dataset-v1`, `dataset.zip`
  550 MB), outside git history. `dataset_2/` (1.1 MB) is versioned directly.
- Figures **are** versioned on purpose, so the advisor can see results without
  running anything. `*.keras` and `*.zip` are not.
- **Commit and push when the user asks**, not on your own initiative.
- Pending: invite the advisor as a collaborator (a private repo is invisible
  without an invitation; there is no "request access" on a personal-account
  repo).

---

## Next steps

1. **Normalization ablation** — never actually run (see pitfall 5).
   `normalization="std"` vs `"peak"`, whole trace, `EXTRA="norm_std"`.
2. **Augmentation ablation** — `aug_shift_samples=0` to quantify the gain of the
   sliding window.
3. **Loss ablation** — `huber_delta=2.0` vs MSE (`huber_delta=1e6`).
4. **Bibliography** — 5 gaps listed in `references/LITERATURE_NOTES.md`. The
   most important: what is the uncertainty of manual picking? It defines the
   realistic performance floor; if it is ±0.5 µs, a MAE below that is not
   interpretable.
5. **Writing** — `text/OUTLINE.md` maps what is already supported by results.
   The methodology is complete; what is left is writing, not discovering.
