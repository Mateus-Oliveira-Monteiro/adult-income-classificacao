# Income classification — Adult Income (UCI)

A complete binary classification analysis (`<=50K` vs `>50K`) on the **Adult Income** dataset from the
UCI Machine Learning Repository: data investigation, justified preprocessing,
comparison of **6 algorithms × 3 hyperparameter configurations** with **stratified 10-fold
cross-validation** (fixed seed = 42), a class imbalance study and statistical
tests.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![imbalanced-learn](https://img.shields.io/badge/imbalanced--learn-SMOTE-6A5ACD)

## Results at a glance

| Algorithm (best config) | Accuracy | Precision | Recall | **F1 (>50K)** | ROC-AUC |
|---|---|---|---|---|---|
| **Gradient Boosting** (GB-2: lr=0.05, 400 it.) | **0.874** | **0.784** | 0.656 | **0.714** | **0.930** |
| Random Forest (RF-3: 300 trees, depth 20, feat 0.3) | 0.867 | 0.779 | 0.620 | 0.691 | 0.919 |
| KNN (KNN-3: k=31, manhattan) | 0.848 | 0.706 | 0.628 | 0.665 | 0.901 |
| Decision Tree (DT-3: depth 12, leaf 20) | 0.858 | 0.781 | 0.568 | 0.658 | 0.907 |
| Logistic Regression (LR-3: C=100) | 0.846 | 0.717 | 0.590 | 0.647 | 0.900 |
| Naive Bayes (NB-3: var_smoothing=0.1) | 0.749 | 0.486 | **0.870** | 0.624 | 0.881 |

*Means of the stratified 10-fold cross-validation. Precision/recall/F1 refer to the minority class `>50K`.*

- **Gradient Boosting** beat the other 5 algorithms **in all 10 folds** (Friedman p ≈ 5·10⁻⁹; Wilcoxon + Holm p ≈ 0.01). The 3 GB configurations tie; the default one (GB-1) is 3× faster.
- **Imbalance (76/24)**: `class_weight='balanced'` raises `>50K` recall from 66% to 86% for GB (precision 78% → 61%); it improves Logistic Regression's F1 (+0.024), but not GB's.
- **Preprocessing validated by experiment**: missing values as an `Unknown` category; dropping `education` (redundant) and `fnlwgt` (sampling weight) does not change performance; aggressive feature selection hurts it.

<p align="center">
  <img src="figures/08_metricas_melhores.png" width="100%" alt="Metrics of each algorithm's best configuration">
</p>
<p align="center">
  <img src="figures/10_matrizes_confusao.png" width="80%" alt="Confusion matrices">
</p>

### Experiment pipeline

```mermaid
flowchart LR
    A[(Adult Income<br/>UCI · 48k rows)] --> B[EDA<br/>src/eda.py]
    B --> C[Preprocessing<br/>missing → Unknown<br/>one-hot · scaling]
    C --> D{{6 algorithms × 3 configs}}
    D --> E[Stratified 10-fold CV<br/>seed = 42]
    E --> F[Friedman + Wilcoxon/Holm]
    E --> G[Imbalance<br/>class_weight · undersampling · SMOTE]
    F & G --> H[figures/ and results/]
```

### More charts

| F1 per fold | Imbalance treatments | Time × F1 |
|:---:|:---:|:---:|
| <img src="figures/09_f1_por_fold.png" width="300"> | <img src="figures/11_desbalanceamento.png" width="300"> | <img src="figures/13_tempo_vs_f1.png" width="300"> |

All 13 charts are in [`figures/`](figures). *(Chart labels are in Portuguese.)*


---

## Tool of choice: Python

Among Python, WEKA and Orange, we chose **Python (scikit-learn + imbalanced-learn)** because:

1. **Leak-free pipelines** — imputation, encoding, scaling and resampling
   (SMOTE/undersampling) are fitted *inside* each training fold with `Pipeline`; in
   graphical tools this is easy to get wrong.
2. **Full reproducibility** — the whole experiment runs with a single command and a fixed seed;
   the versioned code is the experiment's own record.
3. **Flexibility** — 18 configurations + 3 auxiliary studies + Friedman/Wilcoxon tests +
   custom charts, all automated. In WEKA/Orange each variation would be set up by hand.
4. **Ecosystem** — `imbalanced-learn` (SMOTE, undersampling), `scipy.stats` (tests) and
   `matplotlib` (figures) integrate directly.

---

## Repository structure

```
.
├── main.py                  # entry point: runs everything (EDA → experiments → figures)
├── requirements.txt         # exact library versions
├── data/raw/                # adult.data, adult.test, adult.names (UCI originals)
├── src/
│   ├── config.py            # paths, random seed, attribute lists, palette
│   ├── data.py              # reading and cleaning (labels, whitespace, '?', duplicates)
│   ├── eda.py               # dataset investigation before any transformation
│   ├── preprocessing.py     # ColumnTransformer: imputation, one-hot, log1p, z-score
│   ├── models.py            # 6 algorithms × 3 hyperparameter configurations
│   ├── evaluation.py        # stratified 10-fold CV, metrics and confusion matrix
│   ├── experiments.py       # missing values, feature selection, comparison, imbalance, tests
│   ├── plots.py             # comparison figures + Markdown tables
│   └── plotstyle.py         # visual style of the figures
├── results/                 # CSV/JSON with every metric per fold + tables.md + log
└── figures/                 # 13 PNG figures with the investigation and the results
```

---

## How to reproduce

Requirements: Python ≥ 3.10 (tested on 3.11). The data is already in `data/raw/` (downloaded from
<https://archive.ics.uci.edu/dataset/2/adult>).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py            # everything: investigation, experiments and figures (~25 min on 10 cores)
```

Shortcuts:

```bash
python main.py --eda      # only the dataset investigation (seconds)
python main.py --plots    # only regenerates figures and tables from results/
```

Every random element (fold split, trees, forests, boosting, SMOTE,
undersampling, mutual information) uses `RANDOM_STATE = 42` (`src/config.py`), so the
results are reproducible.

---

## Methodology (summary)

### 1. Investigation (before any transformation) — `src/eda.py`
- `adult.data` (32,561) + `adult.test` (16,281) combined = **48,842 instances**, 14 attributes
  (6 numeric, 8 categorical) + target.
- **Inconsistencies found:** test labels with a trailing period (`>50K.`), a spurious first line
  in the test file, leading whitespace in values, missing values encoded as `?`,
  **52 duplicate rows**, `Husband` records with `sex=Female` (1) and `Wife` with `sex=Male` (3),
  `capital-gain = 99999` (a cap value, 244 cases).
- **Redundancy:** `education` and `education-num` map 1:1 (same information).
- **Missing values:** `workclass` (5.7%), `occupation` (5.8%), `native-country` (1.8%);
  7.4% of the rows. `workclass` and `occupation` are missing together (a non-random pattern), and those
  rows have a **much lower >50K rate** (13% vs 25%).
- **Imbalance:** 76% `<=50K` vs 24% `>50K` (≈ 3.2 : 1).

### 2. Preprocessing — `src/data.py`, `src/preprocessing.py`
| Step | Decision | Rationale |
|---|---|---|
| Cleaning | remove `.` from labels, `strip`, `?`→NaN, drop 52 duplicates | fix format inconsistencies |
| Missing values | their own **`Unknown`** category | absence is informative (MNAR); keeps the 7.4% of rows; tested vs. mode imputation and removal |
| Categorical | **one-hot** (`min_frequency=20` groups rare categories, e.g. countries) | nominal attributes with no order |
| Numeric | **`log1p`** on `capital-gain/loss` + **z-score** (`StandardScaler`) on all | very different scales affect KNN/LR; long tails |
| Selection | drop `education` (redundant) and `fnlwgt` (sampling weight) | tested with CV (`results/feature_selection.csv`) |
| Imbalance | **stratified** CV + minority-class metrics; comparison of `class_weight`, undersampling and SMOTE | `results/imbalance.csv` |

All preprocessing lives **inside the `Pipeline`**, fitted only on the training folds.

### 3. Experiments — `src/models.py`, `src/evaluation.py`, `src/experiments.py`
- `StratifiedKFold(n_splits=10, shuffle=True, random_state=42)` — the same folds for every model.
- Metrics per fold: accuracy, precision, recall, F1 (class `>50K`), macro F1, balanced
  accuracy, ROC-AUC; confusion matrix = sum of the 10 test-fold matrices.
- Algorithms: KNN, Naive Bayes, Decision Tree, Logistic Regression, Random Forest and
  Gradient Boosting (HistGradientBoosting), 3 configurations each (see `src/models.py`).
- Main comparison criterion: **F1 of class `>50K`** (accuracy is inflated by the majority
  class: a classifier that always says `<=50K` already scores 76%).
