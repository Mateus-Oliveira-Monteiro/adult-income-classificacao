"""Validação cruzada estratificada 10-fold com métricas por fold e matriz de confusão."""
import time

import numpy as np
from imblearn.pipeline import Pipeline as ImbPipeline
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from .config import N_FOLDS, N_JOBS, RANDOM_STATE
from .preprocessing import build_preprocessor

METRICS = ["accuracy", "precision", "recall", "f1", "f1_macro", "balanced_accuracy", "roc_auc"]


def make_pipeline(estimator, preprocessor=None, sampler=None, selector=None):
    steps = [("prep", preprocessor if preprocessor is not None else build_preprocessor())]
    if selector is not None:
        steps.append(("select", selector))
    if sampler is not None:
        steps.append(("sampler", sampler))
        steps.append(("clf", estimator))
        return ImbPipeline(steps)  # amostragem aplicada SOMENTE no treino do fold
    steps.append(("clf", estimator))
    return Pipeline(steps)


def _run_fold(pipe, X, y, tr, te):
    model = clone(pipe)
    t0 = time.perf_counter()
    model.fit(X.iloc[tr], y[tr])
    fit_time = time.perf_counter() - t0
    y_pred = model.predict(X.iloc[te])
    y_true = y[te]
    proba = model.predict_proba(X.iloc[te])[:, 1] if hasattr(model, "predict_proba") else None
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, proba) if proba is not None else np.nan,
        "fit_time": fit_time,
        "cm": confusion_matrix(y_true, y_pred, labels=[0, 1]),
    }


def cross_validate_pipeline(pipe, X, y):
    """Executa StratifiedKFold(10, shuffle, seed=42). Retorna métricas por fold + MC agregada.

    A matriz de confusão é a SOMA das matrizes dos 10 folds de teste, ou seja,
    cada amostra aparece exatamente uma vez (predição out-of-fold).
    """
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    folds = Parallel(n_jobs=N_JOBS)(
        delayed(_run_fold)(pipe, X, y, tr, te) for tr, te in skf.split(X, y)
    )
    out = {m: np.array([f[m] for f in folds]) for m in METRICS + ["fit_time"]}
    out["cm"] = sum(f["cm"] for f in folds)
    return out


def summarize(name, res, **extra):
    row = dict(extra)
    row["config"] = name
    for m in METRICS + ["fit_time"]:
        row[f"{m}_mean"] = float(np.mean(res[m]))
        row[f"{m}_std"] = float(np.std(res[m], ddof=1))
    tn, fp, fn, tp = res["cm"].ravel()
    row.update(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))
    return row
