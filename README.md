# AUTOMATIC TRAVEL-TIME PICKING USING CONVOLUTIONAL NEURAL NETWORKS

Undergraduate thesis in **Petroleum Engineering**.

A convolutional neural network (1-D CNN) that automatically marks the arrival
time of the compressional wave (P-wave) on laboratory acoustic traces, replacing
manual marking. The dataset holds **49,213 hand-labelled traces**, sampled at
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
    Manual_pickings.csv  the labels (hand-marked arrival times)
    dataset/             49,213 CSVs — download from "Releases" (see below)
    dataset_2/           16 external traces (different material)
    cache/               generated automatically on the 1st run (not shipped)
    runs/                results of every training run performed
    external_evaluation/ results of the external test

  references/            papers (PDFs) and reading notes
  text/                  drafts of the thesis sections
```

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

Requires **Python 3.12** with the packages listed in `requirements.txt`. The
simplest route is to install **Anaconda**
(https://www.anaconda.com/download), which already ships numpy, pandas and
matplotlib. Then, in a terminal:

```
pip install -r requirements.txt
```

### 2. Open the main panel

Open `code/TCC_Training.ipynb` in **Jupyter** or **VS Code**.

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
Windows shortcut. Use the full path to the Anaconda interpreter. Example
(adjust the user name):

```
& "C:\Users\YOUR_USER\anaconda3\python.exe" script.py
```

Inside Jupyter/VS Code this usually does not happen, as long as the selected
kernel is the Anaconda one. `CLAUDE.md` covers this and other technical points
in detail.

---

## Understanding the numbers (quick guide)

All metrics are in **microseconds (µs)** — the physical marking error.

- **MAE** — mean absolute error. Lower is better.
- **RMSE** — similar, but penalizes large errors more; the gap between RMSE and
  MAE indicates how heavy the tail of severe errors is.
- **MedAE** — the median error. Comparing it with the MAE shows the weight of
  the bad cases.
- **≤1 µs** — fraction of traces marked with an error below 1 µs (in practice,
  how often the method avoids manual review).

The central argument of the work: the classical methods are precise *when they
work*, but fail badly on a minority of traces; the neural network's gain lies in
**not failing badly**, not in doing better on the easy case.
