"""Investigação do dataset ANTES de qualquer transformação."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif

from . import plotstyle
from .config import (C_DARK, C_GREY, C_MUTED, C_NEG, C_POS, CATEGORICAL_ALL, FIGURES,
                     NUMERIC_ALL, POSITIVE, RANDOM_STATE, RESULTS, TARGET)
from .data import clean, load_raw


def investigate(raw: pd.DataFrame) -> dict:
    s = {}
    s["linhas_brutas"] = {"adult.data": int((raw.source == "adult.data").sum()),
                          "adult.test": int((raw.source == "adult.test").sum()),
                          "total": int(len(raw))}
    s["rotulos_brutos"] = raw.groupby("source")[TARGET].value_counts().unstack().fillna(0).astype(int).to_dict()
    s["tipos"] = {c: ("numérico" if c in NUMERIC_ALL else "categórico") for c in raw.columns
                  if c not in ("source",)}
    df = raw.drop(columns=["source"]).copy()
    df[TARGET] = df[TARGET].str.rstrip(".")
    s["valores_unicos"] = {c: int(df[c].nunique()) for c in df.columns}
    s["faltantes_?"] = {c: int((df[c] == "?").sum()) for c in df.columns if (df[c] == "?").any()}
    miss = (df == "?")
    s["linhas_com_faltante"] = int(miss.any(axis=1).sum())
    s["pct_linhas_com_faltante"] = float(miss.any(axis=1).mean())
    s["workclass_e_occupation_juntos"] = int((miss.workclass & miss.occupation).sum())
    s["occupation_faltante_com_never_worked"] = int(((df.workclass == "Never-worked") & miss.occupation).sum())
    pos = df[TARGET] == POSITIVE
    s["taxa_>50K_com_faltante"] = float(pos[miss.any(axis=1)].mean())
    s["taxa_>50K_sem_faltante"] = float(pos[~miss.any(axis=1)].mean())
    s["duplicatas"] = int(df.duplicated().sum())
    s["duplicatas_conflitantes"] = int(df.drop(columns=[TARGET]).duplicated(keep=False).sum()
                                       - df.duplicated(keep=False).sum())
    # redundância education x education-num
    ct = pd.crosstab(df.education, df["education-num"])
    s["education_mapeamento_1_para_1"] = bool(((ct > 0).sum(axis=1) == 1).all() and
                                               ((ct > 0).sum(axis=0) == 1).all())
    s["inconsistencias"] = {
        "Husband_feminino": int(((df.relationship == "Husband") & (df.sex == "Female")).sum()),
        "Wife_masculino": int(((df.relationship == "Wife") & (df.sex == "Male")).sum()),
        "capital_gain_99999": int((df["capital-gain"] == 99999).sum()),
        "hours_per_week_99": int((df["hours-per-week"] == 99).sum()),
        "age_90": int((df.age == 90).sum()),
        "capital_gain_e_loss_ambos_>0": int(((df["capital-gain"] > 0) & (df["capital-loss"] > 0)).sum()),
    }
    s["pct_capital_gain_zero"] = float((df["capital-gain"] == 0).mean())
    s["pct_capital_loss_zero"] = float((df["capital-loss"] == 0).mean())
    s["pct_usa"] = float((df["native-country"] == "United-States").mean())
    s["descritivas_numericas"] = df[NUMERIC_ALL].describe().round(2).to_dict()
    return s


def fig_class_distribution(df):
    counts = df[TARGET].value_counts().reindex(["<=50K", ">50K"])
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    bars = ax.barh(counts.index, counts.values, color=[C_NEG, C_POS], height=0.55)
    for b, v in zip(bars, counts.values):
        ax.text(v + 400, b.get_y() + b.get_height() / 2, f"{v:,}  ({v / counts.sum():.1%})".replace(",", "."),
                va="center", fontsize=10, color=C_DARK)
    ax.set_xlim(0, counts.max() * 1.32)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("número de instâncias")
    ax.set_title("Distribuição das classes (após limpeza)")
    plotstyle.save(fig, FIGURES / "01_distribuicao_classes.png")


def fig_missing(raw):
    df = raw.drop(columns=["source"])
    df[TARGET] = df[TARGET].str.rstrip(".")
    miss = (df == "?")
    cols = ["occupation", "workclass", "native-country"]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.2), gridspec_kw={"width_ratios": [1.2, 1]})
    ax = axes[0]
    vals = [miss[c].sum() for c in cols]
    ax.barh(cols, vals, color=C_NEG, height=0.5)
    for i, v in enumerate(vals):
        ax.text(v + 40, i, f"{v:,} ({v / len(df):.1%})".replace(",", "."), va="center", fontsize=9)
    ax.set_xlim(0, max(vals) * 1.4)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_title("Valores faltantes ('?') por atributo")
    ax = axes[1]
    pos = df[TARGET] == POSITIVE
    rates = [pos[~miss.any(axis=1)].mean(), pos[miss.any(axis=1)].mean()]
    ax.bar(["sem faltante", "com faltante"], rates, color=[C_GREY, C_POS], width=0.5)
    for i, r in enumerate(rates):
        ax.text(i, r + 0.008, f"{r:.1%}", ha="center", fontsize=10)
    ax.set_ylim(0, 0.32)
    ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(axis="x", visible=False)
    ax.set_title("Proporção de >50K")
    fig.tight_layout()
    plotstyle.save(fig, FIGURES / "02_valores_faltantes.png")


def fig_numeric(df):
    feats = [("age", "idade (anos)", None), ("education-num", "anos de estudo", None),
             ("hours-per-week", "horas/semana", None), ("capital-gain", "log(1 + capital-gain)", np.log1p)]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.0))
    for ax, (c, lab, f) in zip(axes, feats):
        for cls, col in [("<=50K", C_NEG), (">50K", C_POS)]:
            v = df.loc[df[TARGET] == cls, c]
            v = f(v) if f else v
            bins = 30 if c != "education-num" else np.arange(0.5, 17.5, 1)
            ax.hist(v, bins=bins, density=True, histtype="step", linewidth=2, color=col, label=cls)
        ax.set_xlabel(lab)
        ax.set_yticks([])
        ax.grid(axis="y", visible=False)
    axes[0].set_title("Atributos numéricos por classe (densidade)")
    axes[0].legend(loc="upper right")
    fig.tight_layout()
    plotstyle.save(fig, FIGURES / "03_numericos_por_classe.png")


def fig_categorical(df):
    feats = ["marital-status", "relationship", "occupation", "workclass"]
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.2))
    base = (df[TARGET] == POSITIVE).mean()
    for ax, c in zip(axes, feats):
        t = df.assign(pos=df[TARGET] == POSITIVE).groupby(c, dropna=False).pos.agg(["mean", "size"])
        t.index = t.index.fillna("Unknown (?)")
        t = t.sort_values("mean")
        colors = [C_POS if m > base else C_GREY for m in t["mean"]]
        ax.barh(t.index.astype(str), t["mean"], color=colors, height=0.65)
        ax.axvline(base, color=C_DARK, linewidth=1, linestyle=(0, (3, 3)))
        ax.xaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
        ax.grid(axis="y", visible=False)
        ax.set_title(c, fontsize=11)
        ax.tick_params(axis="y", labelsize=8)
    fig.suptitle(f"Proporção de >50K por categoria (tracejado = média geral de {base:.0%}; laranja = acima da média)", x=0.01, ha="left",
                 fontsize=12, fontweight="bold", color=C_DARK)
    fig.tight_layout()
    plotstyle.save(fig, FIGURES / "04_categoricos_taxa_positiva.png")


def fig_correlation(df):
    d = df[NUMERIC_ALL].copy()
    d["income>50K"] = (df[TARGET] == POSITIVE).astype(int)
    corr = d.corr(method="spearman")
    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=40, ha="right")
    ax.set_yticks(range(len(corr)), corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v = corr.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(v) > 0.6 else C_DARK)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Correlação de Spearman (numéricos + alvo)")
    plotstyle.save(fig, FIGURES / "05_correlacao.png")
    return corr


def mutual_information(df):
    X = df.drop(columns=[TARGET]).copy()
    y = (df[TARGET] == POSITIVE).astype(int)
    discrete = []
    for c in X.columns:
        if c in CATEGORICAL_ALL:
            X[c] = X[c].fillna("Unknown").astype("category").cat.codes
            discrete.append(True)
        else:
            discrete.append(c in ("education-num",))
    mi = mutual_info_classif(X, y, discrete_features=np.array(discrete), random_state=RANDOM_STATE)
    s = pd.Series(mi, index=X.columns).sort_values()
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    colors = [C_POS if c in ("education", "fnlwgt") else C_NEG for c in s.index]
    ax.barh(s.index, s.values, color=colors, height=0.6)
    for i, v in enumerate(s.values):
        ax.text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=8, color=C_MUTED)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, s.max() * 1.18)
    ax.set_xlabel("informação mútua com o alvo (nats)")
    ax.set_title("Relevância dos atributos (laranja = removidos)")
    plotstyle.save(fig, FIGURES / "06_informacao_mutua.png")
    return s


def run():
    plotstyle.apply()
    FIGURES.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    print("\n[0] Investigação do dataset")
    raw = load_raw()
    summary = investigate(raw)
    df = clean(raw)
    summary["apos_limpeza"] = {"linhas": int(len(df)),
                               "classes": df[TARGET].value_counts().to_dict(),
                               "pct_positivo": float((df[TARGET] == POSITIVE).mean())}
    fig_class_distribution(df)
    fig_missing(raw)
    fig_numeric(df)
    fig_categorical(df)
    corr = fig_correlation(df)
    summary["spearman_com_alvo"] = corr["income>50K"].drop("income>50K").round(3).to_dict()
    summary["informacao_mutua"] = mutual_information(df).round(4).sort_values(ascending=False).to_dict()
    (RESULTS / "eda_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    for k in ["linhas_brutas", "faltantes_?", "linhas_com_faltante", "duplicatas",
              "duplicatas_conflitantes", "education_mapeamento_1_para_1", "inconsistencias",
              "apos_limpeza", "informacao_mutua"]:
        print(f"  {k}: {summary[k]}")
