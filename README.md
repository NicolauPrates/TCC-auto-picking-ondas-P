# AUTOMATIC P-WAVE ARRIVAL-TIME PICKING USING CONVOLUTIONAL NEURAL NETWORKS

Undergraduate thesis in **Petroleum Engineering**.

A convolutional neural network (1-D CNN) that automatically marks the arrival
time of the compressional wave (P-wave) on laboratory acoustic traces, to assist
and reduce manual picking. The dataset holds **49,213 hand-labelled traces**, sampled at
10 MHz.

The work also compares the network against three classical picking methods
(STA/LTA, AIC and a hybrid), to measure the real gain brought by deep learning.

---

## Folder structure

```
TCC/
  README.md              this file
  requirements.txt       exact versions of the required packages
  CLAUDE.md              full technical documentation (decisions and rationale)

  code/                  all code and data
    TCC_Training.ipynb   >>> MAIN CONTROL PANEL — run everything from here <<<
    data_loader.py       prepares and loads the data in batches
    model.py             neural network architecture + loss + metrics
    baselines.py         classical comparison methods (STA/LTA, AIC, hybrid)
    run_logger.py        stores each run in its own folder, never overwriting
    external_data.py     reads and aligns external datasets
    eval_external.py     generalization test on dataset_2
    eval_dataset3.py     external test on dataset_3 (2 records)
    evaluate_splits.py   every metric on train, test and external, CNN vs. classical
    label_checks.py      checks on the time origin (trigger) of the labels
    feature_correlation.py  correlation between 7 waveform attributes and the pick
    committee_checks.py  duplicates, naive baselines, augmentation figure
    thesis_figures.py    thesis figures, drawn from saved results only
    Manual_pickings.csv  the labels (hand-marked arrival times)
    dataset/             49,213 CSVs — download from "Releases" (see below)
    dataset_2/           labels of 16 external traces (waveforms not distributed)
    dataset_3/           labels of 2 external traces (waveforms not distributed)
    cache/               generated automatically on the 1st run (not shipped)
    runs/                results of every training run performed
    external_evaluation/ results of the external test
    evaluation/          train / test / external metrics, CNN vs. classical

  references/            reading notes on the papers
  text/                  drafts of the thesis sections
  Monografia/            LaTeX sources of the thesis and the revised PDF
                         (TCC_Monografia_revisada.pdf)
```

---

## Data sources

The training waveforms and their manual picks come from the Stanford Acoustic
Emission data set, released under the CC BY 4.0 licence:

- Guo, T. Y., Vanorio, T., Ding, J. (2024). *Stanford Acoustic Emission Data
  set_waveforms*. Stanford Digital Repository. doi:10.25740/zq638ms9681
- Guo, T. Y., Vanorio, T., Ding, J. (2024). *Stanford Acoustic Emission Data
  set* (manual P-wave picks). Stanford Digital Repository.
  doi:10.25740/mz374gr4108

The same data are described in Guo, Vanorio and Ding (2025), *A Deep-Learning
P-Wave Arrival Picker for Laboratory Acoustic Emissions: Model Training and Its
Performance*, Rock Mechanics and Rock Engineering 58(3):3073-3091,
doi:10.1007/s00603-024-04296-5. The `dataset.zip` of the Releases tab holds the
copy used in this work, received from the first author: one CSV per trace,
49,213 traces (the repository lists 49,212).

The external records (`dataset_2`, `dataset_3`) come from a laboratory research
project and are not distributed. The repository keeps their manual picks
(`labels.csv`) and every result and figure obtained from them, under
`code/external_evaluation/`, but `eval_external.py` and `eval_dataset3.py`
cannot be re-run without the waveforms.

---

## Just READING the results (no installation)

Each training run has a folder under `code/runs/`. Inside it:

- **`summary.txt`** — in plain text, the whole configuration and all results of
  that run (number of epochs, with/without window, MAE, RMSE, comparison against
  the classical methods). **Start here.**
- **`figures/`** — every plot of that run, in PNG and PDF.
- `method_comparison.csv`, `test_predictions.csv` — result tables.

The file **`code/runs/_ablation_table.csv`** gathers every run side by side — it
is the overall comparison table.

The folder **`code/evaluation/<date>__all_splits/`** holds the full comparison
of the reference models against the classical methods on the **training**,
**test** and **external** sets — `metrics_tables.txt` is the readable version,
`metrics.csv` the one for spreadsheets.

---

## RUNNING the project

> **Before you start — download the dataset.** The 49,213 waveform files
> (2.84 GB) are not kept in the git repository. Download `dataset.zip` from the
> **Releases** tab of this project on GitHub and extract it inside `code/`, so
> that you end up with a `code/dataset/` folder holding the CSVs. Without it the
> notebook has no data to read. (The **figures** are already in the repository,
> so you can look at the waveforms and the results without downloading the
> dataset.)

### 1. Install Python and the dependencies

Requires **Python 3.11** with the packages listed in `requirements.txt` (the
project's official environment is a conda environment named `ia_petroleo`).
With **Anaconda** or **Miniconda** installed
(https://www.anaconda.com/download), in a terminal:

```
conda create -n ia_petroleo python=3.11
conda activate ia_petroleo
pip install -r requirements.txt
```

### 2. Open the main panel

Open `code/TCC_Training.ipynb` in **VS Code** (or Jupyter) and select the
`ia_petroleo` kernel.

### 3. Run the cells top to bottom

- The **first cell** (bootstrap) locates the project folder automatically — no
  path needs adjusting.
- The **first execution** converts the 49 thousand CSVs into a cache file. That
  takes a few minutes and **runs only once**; later runs reuse the cache.
- A full training run (60 epochs) takes from **~15 min** (with the input window)
  to **~45 min** (whole trace) on a machine **without a dedicated graphics
  card**.

### 4. Where the results appear

Each run automatically creates a new folder under `code/runs/`, identified by
date/time and configuration. Nothing is overwritten — you can compare as many
runs as you like.

---

## Common problem on Windows

If running produces an error saying **Python was not found** (or a Microsoft
Store window opens), it is because the `python` command points to a broken
Windows shortcut. Use the full path to the environment's interpreter. Example
(adjust the user name):

```
& "C:\Users\YOUR_USER\anaconda3\envs\ia_petroleo\python.exe" script.py
```

Inside Jupyter/VS Code this usually does not happen, as long as the selected
kernel is `ia_petroleo`. `CLAUDE.md` covers this and other technical points in
detail.

---

## Understanding the numbers (quick guide)

All metrics are in **microseconds (µs)** — the physical marking error.

- **MAE** — mean absolute error. Lower is better.
- **MSE** — mean squared error (in µs²); penalizes large errors quadratically.
- **RMSE** — the square root of the MSE, back in µs; the gap between RMSE and
  MAE indicates how heavy the tail of severe errors is.
- **MedAE** — the median error. Comparing it with the MAE shows the weight of
  the bad cases.
- **R²** — coefficient of determination. 1 is perfect, 0 is no better than
  always answering the average pick, and **negative means worse than that**. It
  is relative to how much the true picks vary in each set, so it cannot be
  compared across sets: on the external test the picks vary by only 0.71 µs and
  every method's R² comes out strongly negative.
- **≤1 µs** — fraction of traces marked with an error below 1 µs (in practice,
  how often the method avoids manual review).

MAPE (percentage error) is deliberately not used: the picks are times relative
to the trigger, many of them negative or close to zero, so a percentage error is
undefined.

The central argument of the work: the classical methods are precise *when they
work*, but fail badly on a minority of traces; the neural network's gain lies in
**not failing badly**, not in doing better on the easy case.
