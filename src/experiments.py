"""Experimentos: (1) estratégia de faltantes, (2) seleção de atributos,
(3) comparação principal 6 algoritmos x 3 configurações, (4) desbalanceamento,
(5) testes estatísticos."""
import json
from functools import partial

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from scipy import stats
from sklearn.base import clone
from sklearn.feature_selection import SelectKBest, mutual_info_classif

from .config import (CATEGORICAL, CATEGORICAL_ALL, NUMERIC, NUMERIC_ALL, RANDOM_STATE,
                     RESULTS)
from .data import load_clean
from .evaluation import cross_validate_pipeline, make_pipeline, summarize
from .models import model_grid
from .preprocessing import build_preprocessor


def _ref_models():
    g = model_grid()
    lr = [m for m in g["Regressão Logística"] if m[0] == "LR-2"][0]
    gb = [m for m in g["Gradient Boosting"] if m[0] == "GB-1"][0]
    return [lr, gb]


def exp_missing(X, y):
    """Compara 3 estratégias para os valores faltantes."""
    print("\n[1] Estratégias para valores faltantes")
    rows = []
    mask = X.isna().any(axis=1).to_numpy()
    for cid, _, est in _ref_models():
        for strat in ["remover linhas", "moda", "categoria 'Unknown'"]:
            if strat == "remover linhas":
                Xs, ys, prep = X[~mask].reset_index(drop=True), y[~mask], build_preprocessor()
            else:
                Xs, ys = X, y
                prep = build_preprocessor(missing="mode" if strat == "moda" else "unknown")
            res = cross_validate_pipeline(make_pipeline(clone(est), prep), Xs, ys)
            rows.append(summarize(cid, res, strategy=strat, n_samples=len(ys)))
            print(f"  {cid:5s} {strat:22s} F1={rows[-1]['f1_mean']:.4f} Acc={rows[-1]['accuracy_mean']:.4f}")
    pd.DataFrame(rows).to_csv(RESULTS / "missing_strategies.csv", index=False)


def exp_feature_selection(X, y):
    """Avalia a viabilidade da seleção de atributos."""
    print("\n[2] Seleção de atributos")
    rows = []
    variants = {
        "todos (14 atributos)": dict(prep=lambda: build_preprocessor(NUMERIC_ALL, CATEGORICAL_ALL),
                                     selector=None),
        "sem education e fnlwgt (12)": dict(prep=lambda: build_preprocessor(), selector=None),
        "12 + SelectKBest MI (k=20 colunas)": dict(
            prep=lambda: build_preprocessor(),
            selector=lambda: SelectKBest(partial(mutual_info_classif, random_state=RANDOM_STATE),
                                         k=20)),
    }
    for cid, _, est in _ref_models():
        for vname, v in variants.items():
            sel = v["selector"]() if v["selector"] else None
            res = cross_validate_pipeline(make_pipeline(clone(est), v["prep"](), selector=sel), X, y)
            rows.append(summarize(cid, res, variant=vname))
            print(f"  {cid:5s} {vname:36s} F1={rows[-1]['f1_mean']:.4f} Acc={rows[-1]['accuracy_mean']:.4f}")
    pd.DataFrame(rows).to_csv(RESULTS / "feature_selection.csv", index=False)


def exp_main(X, y):
    """Comparação principal: 6 algoritmos x 3 configurações, CV estratificada 10-fold."""
    print("\n[3] Comparação principal")
    rows, folds, cms = [], {}, {}
    for algo, configs in model_grid().items():
        for cid, desc, est in configs:
            res = cross_validate_pipeline(make_pipeline(clone(est)), X, y)
            rows.append(summarize(cid, res, algorithm=algo, description=desc))
            folds[cid] = {m: res[m].tolist() for m in ["accuracy", "precision", "recall", "f1",
                                                       "f1_macro", "roc_auc"]}
            cms[cid] = res["cm"].tolist()
            r = rows[-1]
            print(f"  {cid:5s} {desc:45s} Acc={r['accuracy_mean']:.4f} P={r['precision_mean']:.4f} "
                  f"R={r['recall_mean']:.4f} F1={r['f1_mean']:.4f} ({r['fit_time_mean']:.1f}s/fold)")
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "cv_results.csv", index=False)
    (RESULTS / "cv_folds.json").write_text(json.dumps(folds, indent=1))
    (RESULTS / "confusion_matrices.json").write_text(json.dumps(cms, indent=1))
    return df, folds


def exp_imbalance(X, y, main_df):
    """Tratamentos para o desbalanceamento nas melhores configurações (por F1)
    dos algoritmos que aceitam pesos de classe."""
    print("\n[4] Tratamento do desbalanceamento")
    grid = {cid: (algo, est) for algo, cfgs in model_grid().items() for cid, _, est in cfgs}
    algos = ["Regressão Logística", "Random Forest", "Gradient Boosting"]
    best = (main_df[main_df.algorithm.isin(algos)]
            .sort_values("f1_mean", ascending=False).groupby("algorithm").head(1))
    rows = []
    for cid in best.config:
        algo, est = grid[cid]
        treatments = {
            "nenhum": (clone(est), None),
            "class_weight='balanced'": (clone(est).set_params(class_weight="balanced"), None),
            "undersampling aleatório": (clone(est), RandomUnderSampler(random_state=RANDOM_STATE)),
            "SMOTE": (clone(est), SMOTE(random_state=RANDOM_STATE)),
        }
        for tname, (e, sampler) in treatments.items():
            res = cross_validate_pipeline(make_pipeline(e, sampler=sampler), X, y)
            rows.append(summarize(cid, res, algorithm=algo, treatment=tname))
            r = rows[-1]
            print(f"  {cid:5s} {tname:26s} Acc={r['accuracy_mean']:.4f} P={r['precision_mean']:.4f} "
                  f"R={r['recall_mean']:.4f} F1={r['f1_mean']:.4f} BalAcc={r['balanced_accuracy_mean']:.4f}")
    pd.DataFrame(rows).to_csv(RESULTS / "imbalance.csv", index=False)


def exp_stats(main_df, folds):
    """Friedman entre a melhor configuração de cada algoritmo + Wilcoxon (melhor x demais)."""
    print("\n[5] Testes estatísticos (F1 por fold)")
    best = main_df.sort_values("f1_mean", ascending=False).groupby("algorithm").head(1)
    ids = best.config.tolist()
    mat = np.array([folds[c]["f1"] for c in ids])
    fr = stats.friedmanchisquare(*mat)
    out = {"friedman": {"configs": ids, "statistic": float(fr.statistic), "pvalue": float(fr.pvalue)},
           "wilcoxon_vs_best": []}
    print(f"  Friedman: chi2={fr.statistic:.2f}, p={fr.pvalue:.2e}")
    top = ids[0]
    for c in ids[1:]:
        w = stats.wilcoxon(folds[top]["f1"], folds[c]["f1"])
        out["wilcoxon_vs_best"].append({"best": top, "other": c, "statistic": float(w.statistic),
                                        "pvalue": float(w.pvalue),
                                        "pvalue_holm": None})
    # correção de Holm para comparações múltiplas
    ps = np.array([d["pvalue"] for d in out["wilcoxon_vs_best"]])
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * ps[idx]))
        adj[idx] = running
    for d, a in zip(out["wilcoxon_vs_best"], adj):
        d["pvalue_holm"] = float(a)
        print(f"  Wilcoxon {d['best']} x {d['other']}: p={d['pvalue']:.4f} (Holm {a:.4f})")
    (RESULTS / "stats_tests.json").write_text(json.dumps(out, indent=1))


def run_all():
    RESULTS.mkdir(exist_ok=True)
    X, y = load_clean()
    print(f"Dataset limpo: {X.shape[0]} amostras, {X.shape[1]} atributos, {y.mean():.2%} positivos")
    exp_missing(X, y)
    exp_feature_selection(X, y)
    main_df, folds = exp_main(X, y)
    exp_imbalance(X, y, main_df)
    exp_stats(main_df, folds)
