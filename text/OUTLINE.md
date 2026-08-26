# Text outline — what is already supported by results

Map between the thesis sections and the material already produced. The idea is
that writing becomes *transcribing and justifying*, not *reconstructing from
memory*.

Legend: ✅ ready · 🔶 partial · ⬜ pending

---

## 1. Introduction ⬜
Context of P-wave picking in laboratory tests, motivation for automating it
(49,213 hand-marked traces), objective and structure of the work.

## 2. Theoretical background 🔶

### 2.1 Elastic waves and first arrival ⬜

### 2.2 Classical pickers 🔶
- STA/LTA and AIC (Maeda) — formulation in `code/baselines.py` (module docstring).
- **Figure ready:** `08_characteristic_functions` — trace, STA/LTA ratio and AIC
  curve on the same axis, with the four picks overlaid.
- ⬜ Missing the primary citation for both methods (see the gaps in
  LITERATURE_NOTES).

### 2.3 1-D convolutional networks ⬜
Convolution, receptive field, pooling, BatchNorm, regularization.
Rationale specific to our model lives in the `model.py` docstrings.

## 3. Methodology ✅ (material complete, writing pending)

### 3.1 Dataset ✅
49,213 traces, 2,500 samples, 10 MHz, window −50 to +199.9 µs.
Label distribution: median 1.4 µs, 98% within [−14,+14], tail to +135.2 µs.
- **Figure:** `01_pick_distribution`
- **Figure:** `02_traces_with_manual_pick`

### 3.2 Preprocessing ✅
Peak normalization (removes gain/coupling, preserves waveform shape);
`.npy` cache + memmap; deterministic 70/15/15 split with seed 42.
→ `data_loader.py` docstrings

### 3.3 Architecture ✅
1-D CNN, 4 blocks, 64× decimation, dense localization head.
**The central argument:** the absence of Global Average Pooling, because picking
is localization and not classification.
→ `model.py` docstring (contains the rationale for every hyperparameter)

### 3.4 Loss function and training ✅
Huber with delta = 2.0 µs (direct physical interpretation), Adam, callbacks.
Justification anchored in the heavy tail of the label distribution.

### 3.5 Metrics ✅
MAE and RMSE in µs; hit rates at 0.5 / 1 / 2 µs. Reporting MAE **and** the
median is deliberate: the gap between the two measures the weight of the tail.

### 3.6 Experimental protocol ✅
Baselines calibrated **on validation**, never on test — the same treatment given
to the network. One variable per ablation, fixed seed.

## 4. Results ✅ (two 60-epoch runs completed on 2026-07-22 and 2026-07-30)

### 4.1 Learning curves ✅
- **Figure:** `03_learning_curves` (inside each `runs/` folder)
- `EarlyStopping` stopped both before 60 epochs — whole trace at 54 (best: 42),
  window at 46 (best: 34). This is the designed behaviour, and it is worth
  stating in the text: reporting "60 epochs" would be incorrect.

### 4.2 Test-set performance ✅ — 7,383 traces, identical for every method

| method | MAE | MedAE | RMSE | bias | ≤1 µs |
|---|---|---|---|---|---|
| **CNN whole trace** | **0.862** | **0.315** | 3.040 | +0.043 | **82.1%** |
| CNN window [−30,60] | 0.917 | 0.371 | 3.246 | +0.090 | 79.5% |
| Hybrid STA/LTA→AIC | 3.323 | 0.500 | 16.61 | +1.822 | 72.2% |
| STA/LTA | 4.514 | 1.300 | 17.46 | +3.575 | 36.8% |
| AIC (whole trace) | 57.89 | 61.40 | 65.21 | +57.50 | 8.9% |

- **Figure:** `04_error_diagnosis` (predicted×manual, histogram, error×position)
- **Figure:** `05_sample_predictions`, `06_best_predictions`,
  `07_worst_predictions`
- **Source of the numbers:** `runs/*/summary.txt` (generated from the
  configuration dataclass itself)

### 4.3 Comparison against classical pickers ✅
- **Figure:** `09_method_comparison`
- **Table:** `runs/*/method_comparison.csv`

### 4.4 Ablation: input window ✅
- **Table:** `runs/_ablation_table.csv`, filled automatically
- **Result:** the whole trace wins, but barely. On the **same subset** (7,371
  traces inside the window, excluding the 12 outside): **0.794 vs 0.833 µs** —
  a 0.04 µs advantage, ~5%. On **44.5%** of the traces the window is better.
- **The price:** 3.15× more training time (51.4 vs 16.3 s/epoch) and 84% more
  parameters (447,761 vs 242,961). The cost-benefit argument favours the window.

### 4.5 External test on `dataset_2` ✅ — 16 traces of new material
- **Figures:** `external_evaluation/dataset_2/figures/E1_external_traces`,
  `E2_physical_trend`
- **Result with a caveat** — see the discussion in section 5.

## 5. Discussion 🔶

Arguments already supported by numbers:

- **The CNN's gain is robustness, not average precision.** ⭐ *the central
  argument.* The classical methods have a competitive median error (0.500 µs for
  the hybrid) but an RMSE of 16.6 µs — precise when they work, catastrophic on a
  minority. With the 60-epoch runs, the whole-trace CNN beats the hybrid on
  **69.2%** of the traces, **gaining 3.92 µs where it wins and losing 0.83 µs
  where it loses**. It is that asymmetry which justifies the method, and it grew
  much stronger with full training (in the 2-epoch trial it was 44% / 5.9 / 1.3).
- **STA/LTA's bias (+3.575 µs) is the delay predicted by theory**, measured.
- **The whole-trace AIC failure belongs to the method, not the implementation** —
  verified against a pure variance step (zero error on the exact sample).
- **Cost × precision of the cropped window:** 3.15× faster, 46% fewer
  parameters, for 5% of MAE. See 4.4.
- **Generalization to new material (`dataset_2`) — an honest result with a
  caveat.** With no alignment correction at all the network had a bias of
  **−0.006 µs** and **did not fire on the electrical transient in any of the 16
  traces** (the transient sits at t≈0, is worth 11× the noise and is the global
  peak in 9 of them). It localizes the arrival on material it had never seen.
  **However**: a constant predictor (19.22 µs) reaches MAE 0.189 µs against
  0.382 µs for the CNN, and the network does not reproduce the
  stress–velocity trend (r = −0.39 against −0.96 for the manual label). The cause
  is the dataset, not the model: the label range (0.71 µs) is smaller than the
  method's precision (0.86 µs). **Report it as "it localizes, but this set does
  not allow assessing precision".**
- ⬜ **Honesty about the cost:** the classical methods run in seconds and without
  training; the CNN required 49 thousand manual labels. Acknowledging that
  strengthens the work.
- ⬜ **Performance floor:** what is the uncertainty of manual picking? If it is
  ±0.5 µs, a MAE below that is not physically interpretable. Needs a reference.

## 6. Conclusion ⬜

---

## Pending

1. ✅ ~~Run 60 epochs with and without the window.~~ Done (2026-07-22 and
   2026-07-30).
2. ⬜ **Decide the final configuration and justify it.** The whole trace has a
   better MAE (0.862 vs 0.917); the window costs 3.15× less. Either is
   defensible — what cannot be missing is the explicit justification.
3. ⬜ **Normalization ablation** — `peak` vs `std`. Never actually run: the run
   labelled `norm_std` used `peak` (a hand-typed tag that diverged from the
   configuration; fixed on 2026-08-23).
4. ⬜ Fill the bibliography gaps (see `references/LITERATURE_NOTES.md`). The most
   important one for the discussion: the uncertainty of manual picking.
5. ⬜ To measure **precision** on external data, an external set with arrivals
   spread over tens of µs would be required — the 16 traces of `dataset_2` are
   concentrated within 0.7 µs and lack the statistical power for it.
