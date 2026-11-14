"""Figuras comparativas e tabelas (Markdown) a partir dos resultados salvos em results/."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from . import plotstyle
from .config import C_DARK, C_GREY, C_MUTED, C_NEG, C_POS, FIGURES, RESULTS

C_THIRD = "#1baf7a"  # 3ª cor categórica (validada para daltonismo com azul e laranja)
ALGO_ORDER = ["KNN", "Naive Bayes", "Árvore de Decisão", "Regressão Logística",
              "Random Forest", "Gradient Boosting"]
METRIC_LABELS = {"accuracy": "Acurácia", "precision": "Precisão", "recall": "Recall",
                 "f1": "F1-score", "balanced_accuracy": "Acurácia balanceada", "roc_auc": "ROC-AUC"}


def _best_per_algo(df):
    return (df.sort_values("f1_mean", ascending=False).groupby("algorithm").head(1)
            .set_index("algorithm").loc[ALGO_ORDER].reset_index())


def fig_all_configs(df):
    d = df.copy()
    d["algorithm"] = pd.Categorical(d.algorithm, ALGO_ORDER, ordered=True)
    d = d.sort_values(["algorithm", "config"]).reset_index(drop=True)
    best_ids = set(_best_per_algo(df).config)
    overall = df.loc[df.f1_mean.idxmax(), "config"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.6), sharey=True)
    ypos, labels, y = [], [], 0
    for algo in ALGO_ORDER:
        for _, r in d[d.algorithm == algo].iterrows():
            ypos.append(y)
            labels.append(f"{r.config}  {r.description}")
            y += 1
        y += 0.7
    for ax, m in zip(axes, ["f1", "accuracy"]):
        for yy, (_, r) in zip(ypos, d.iterrows()):
            col = C_NEG if r.config in best_ids else C_GREY
            ax.errorbar(r[f"{m}_mean"], yy, xerr=r[f"{m}_std"], fmt="o", color=col,
                        markersize=7 if r.config != overall else 10, capsize=3, linewidth=1.5)
            ax.text(r[f"{m}_mean"] + r[f"{m}_std"] + 0.004, yy, f"{r[f'{m}_mean']:.3f}",
                    va="center", fontsize=8, color=C_DARK if r.config in best_ids else C_MUTED)
        ax.set_title(f"{METRIC_LABELS[m]} (média ± desvio, 10 folds)")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(ypos, labels, fontsize=8.5)
    axes[0].invert_yaxis()
    lo = d.f1_mean.min() - 0.05
    axes[0].set_xlim(lo, d.f1_mean.max() + 0.06)
    axes[1].set_xlim(d.accuracy_mean.min() - 0.03, d.accuracy_mean.max() + 0.03)
    fig.suptitle("Todas as 18 configurações (azul = melhor configuração de cada algoritmo, por F1)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=C_DARK)
    fig.tight_layout()
    plotstyle.save(fig, FIGURES / "07_todas_configuracoes.png")


def fig_best_metrics(df):
    b = _best_per_algo(df)
    metrics = ["accuracy", "precision", "recall", "f1"]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), sharey=True)
    names = [f"{a}\n({c})" for a, c in zip(b.algorithm, b.config)]
    for ax, m in zip(axes, metrics):
        vals = b[f"{m}_mean"].to_numpy()
        top = vals.argmax()
        cols = [C_NEG if i == top else C_GREY for i in range(len(vals))]
        ax.barh(names, vals, xerr=b[f"{m}_std"], color=cols, height=0.6,
                error_kw=dict(ecolor=C_DARK, elinewidth=1, capsize=2))
        for i, v in enumerate(vals):
            ax.text(0.02, i, f"{v:.3f}", va="center", fontsize=9,
                    color="white", fontweight="bold")
        ax.set_xlim(0, 1)
        ax.set_title(METRIC_LABELS[m])
        ax.grid(axis="y", visible=False)
    axes[0].invert_yaxis()
    axes[0].tick_params(axis="y", labelsize=9)
    fig.suptitle("Melhor configuração de cada algoritmo — métricas da classe >50K (azul = maior valor)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=C_DARK)
    fig.tight_layout()
    plotstyle.save(fig, FIGURES / "08_metricas_melhores.png")


def fig_folds(df, folds):
    b = _best_per_algo(df).sort_values("f1_mean")
    data = [folds[c]["f1"] for c in b.config]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    bp = ax.boxplot(data, vert=False, widths=0.5, patch_artist=True,
                    medianprops=dict(color=C_DARK, linewidth=1.5),
                    boxprops=dict(facecolor="#e8eef6", edgecolor=C_NEG),
                    whiskerprops=dict(color=C_NEG), capprops=dict(color=C_NEG), showfliers=False)
    rng = np.random.default_rng(0)
    for i, vals in enumerate(data, start=1):
        ax.scatter(vals, i + rng.uniform(-0.12, 0.12, len(vals)), s=14, color=C_NEG, zorder=3,
                   alpha=0.8)
    ax.set_yticks(range(1, len(b) + 1), [f"{a} ({c})" for a, c in zip(b.algorithm, b.config)])
    ax.set_xlabel("F1-score da classe >50K em cada fold")
    ax.grid(axis="y", visible=False)
    ax.set_title("Variabilidade entre os 10 folds (melhor configuração de cada algoritmo)")
    plotstyle.save(fig, FIGURES / "09_f1_por_fold.png")


def fig_confusion(df, cms):
    b = _best_per_algo(df)
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 7.2))
    for ax, (_, r) in zip(axes.ravel(), b.iterrows()):
        cm = np.array(cms[r.config])
        pct = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(pct, cmap=plotstyle.SEQ, vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}".replace(",", ".") + f"\n{pct[i, j]:.1%}",
                        ha="center", va="center", fontsize=10,
                        color="white" if pct[i, j] > 0.55 else C_DARK)
        ax.set_xticks([0, 1], ["<=50K", ">50K"])
        ax.set_yticks([0, 1], ["<=50K", ">50K"])
        ax.set_xlabel("predito")
        ax.set_ylabel("real")
        ax.grid(False)
        ax.set_title(f"{r.algorithm} ({r.config})", fontsize=10.5)
    fig.suptitle("Matrizes de confusão agregadas dos 10 folds (% por linha = recall de cada classe)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=C_DARK)
    fig.tight_layout()
    plotstyle.save(fig, FIGURES / "10_matrizes_confusao.png")


def fig_imbalance(imb):
    order = ["nenhum", "class_weight='balanced'", "undersampling aleatório", "SMOTE"]
    short = ["nenhum", "class_weight", "undersampling", "SMOTE"]
    metrics = ["precision", "recall", "f1", "balanced_accuracy"]
    colors = [C_NEG, C_POS, C_THIRD]
    markers = ["o", "s", "D"]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8), sharey=False)
    for ax, m in zip(axes, metrics):
        for k, (cid, g) in enumerate(imb.groupby("config", sort=False)):
            g = g.set_index("treatment").loc[order]
            ax.plot(range(4), g[f"{m}_mean"], marker=markers[k], color=colors[k], linewidth=2,
                    markersize=7, label=f"{g.algorithm.iloc[0]} ({cid})")
        ax.set_xticks(range(4), short, rotation=20)
        ax.set_title(METRIC_LABELS[m])
        ax.grid(axis="x", visible=False)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=10, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Tratamentos do desbalanceamento: troca de precisão por recall",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=C_DARK)
    fig.tight_layout()
    plotstyle.save(fig, FIGURES / "11_desbalanceamento.png")


def fig_preproc(miss, fs):
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.4))
    for ax, d, col, title in [(axes[0], miss, "strategy", "Estratégia para valores faltantes"),
                              (axes[1], fs, "variant", "Seleção de atributos")]:
        cats = list(dict.fromkeys(d[col]))
        for k, (cid, g) in enumerate(d.groupby("config", sort=False)):
            g = g.set_index(col).loc[cats]
            y = np.arange(len(cats)) + (k - 0.5) * 0.22
            ax.errorbar(g.f1_mean, y, xerr=g.f1_std, fmt="o" if k == 0 else "s",
                        color=[C_NEG, C_POS][k], capsize=3, markersize=7,
                        label="Regressão Logística (LR-2)" if cid.startswith("LR") else "Gradient Boosting (GB-1)")
            for yy, v in zip(y, g.f1_mean):
                ax.text(v, yy - 0.16, f"{v:.3f}", ha="center", fontsize=7.5, color=C_MUTED)
        ax.set_yticks(range(len(cats)), cats)
        ax.invert_yaxis()
        ax.set_xlabel("F1-score (>50K)")
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
        ax.set_ylim(len(cats) - 0.4, -0.6)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=10, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    plotstyle.save(fig, FIGURES / "12_preprocessamento.png")


def fig_time(df):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    best = df.loc[df.f1_mean.idxmax(), "config"]
    for _, r in df.iterrows():
        col = C_NEG if r.config == best else C_GREY
        ax.scatter(r.fit_time_mean, r.f1_mean, s=55, color=col, zorder=3, edgecolor="white")
        ax.annotate(r.config, (r.fit_time_mean, r.f1_mean), xytext=(5, 3),
                    textcoords="offset points", fontsize=8, color=C_MUTED)
    ax.set_xscale("log")
    ax.set_xlabel("tempo médio de treino por fold (s, escala log)")
    ax.set_ylabel("F1-score (>50K)")
    ax.set_title("Custo x desempenho")
    plotstyle.save(fig, FIGURES / "13_tempo_vs_f1.png")


def _fmt(m, s):
    return f"{m:.4f} ± {s:.4f}"


def write_tables(df, miss, fs, imb, stats_):
    out = []
    out.append("### Tabela A — Todas as configurações (média ± desvio-padrão nos 10 folds; métricas da classe >50K)\n")
    out.append("| Algoritmo | Config | Hiperparâmetros | Acurácia | Precisão | Recall | F1 | ROC-AUC | Treino/fold (s) |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    d = df.copy()
    d["algorithm"] = pd.Categorical(d.algorithm, ALGO_ORDER, ordered=True)
    best_ids = set(_best_per_algo(df).config)
    for _, r in d.sort_values(["algorithm", "config"]).iterrows():
        b = "**" if r.config in best_ids else ""
        out.append(f"| {r.algorithm} | {b}{r.config}{b} | {r.description} | "
                   f"{_fmt(r.accuracy_mean, r.accuracy_std)} | {_fmt(r.precision_mean, r.precision_std)} | "
                   f"{_fmt(r.recall_mean, r.recall_std)} | {b}{_fmt(r.f1_mean, r.f1_std)}{b} | "
                   f"{r.roc_auc_mean:.4f} | {r.fit_time_mean:.2f} |")
    out.append("\n### Tabela B — Matrizes de confusão agregadas (melhor config. de cada algoritmo)\n")
    out.append("| Algoritmo (config) | VN (<=50K certo) | FP | FN | VP (>50K certo) | Recall <=50K | Recall >50K |")
    out.append("|---|---|---|---|---|---|---|")
    for _, r in _best_per_algo(df).iterrows():
        out.append(f"| {r.algorithm} ({r.config}) | {r.tn:,} | {r.fp:,} | {r.fn:,} | {r.tp:,} | "
                   f"{r.tn / (r.tn + r.fp):.3f} | {r.tp / (r.tp + r.fn):.3f} |".replace(",", "."))
    out.append("\n### Tabela C — Estratégias para valores faltantes\n")
    out.append("| Modelo | Estratégia | Nº amostras | Acurácia | F1 (>50K) |")
    out.append("|---|---|---|---|---|")
    for _, r in miss.iterrows():
        out.append(f"| {r.config} | {r.strategy} | {r.n_samples:,} | {_fmt(r.accuracy_mean, r.accuracy_std)} | "
                   f"{_fmt(r.f1_mean, r.f1_std)} |".replace(",", "."))
    out.append("\n### Tabela D — Seleção de atributos\n")
    out.append("| Modelo | Conjunto de atributos | Acurácia | F1 (>50K) | ROC-AUC |")
    out.append("|---|---|---|---|---|")
    for _, r in fs.iterrows():
        out.append(f"| {r.config} | {r.variant} | {_fmt(r.accuracy_mean, r.accuracy_std)} | "
                   f"{_fmt(r.f1_mean, r.f1_std)} | {r.roc_auc_mean:.4f} |")
    out.append("\n### Tabela E — Tratamentos para o desbalanceamento\n")
    out.append("| Modelo | Tratamento | Acurácia | Precisão | Recall | F1 | Acurácia balanceada |")
    out.append("|---|---|---|---|---|---|---|")
    for _, r in imb.iterrows():
        out.append(f"| {r.algorithm} ({r.config}) | {r.treatment} | {r.accuracy_mean:.4f} | "
                   f"{r.precision_mean:.4f} | {r.recall_mean:.4f} | {r.f1_mean:.4f} | "
                   f"{r.balanced_accuracy_mean:.4f} |")
    out.append("\n### Tabela F — Testes estatísticos (F1 por fold)\n")
    f = stats_["friedman"]
    out.append(f"Friedman entre {', '.join(f['configs'])}: χ² = {f['statistic']:.2f}, p = {f['pvalue']:.2e}\n")
    out.append("| Comparação | p (Wilcoxon) | p ajustado (Holm) |")
    out.append("|---|---|---|")
    for w in stats_["wilcoxon_vs_best"]:
        out.append(f"| {w['best']} × {w['other']} | {w['pvalue']:.4f} | {w['pvalue_holm']:.4f} |")
    (RESULTS / "tabelas.md").write_text("\n".join(out) + "\n")
    print("  tabelas: results/tabelas.md")


def run():
    plotstyle.apply()
    print("\n[6] Figuras e tabelas de resultados")
    df = pd.read_csv(RESULTS / "cv_results.csv")
    folds = json.loads((RESULTS / "cv_folds.json").read_text())
    cms = json.loads((RESULTS / "confusion_matrices.json").read_text())
    miss = pd.read_csv(RESULTS / "missing_strategies.csv")
    fs = pd.read_csv(RESULTS / "feature_selection.csv")
    imb = pd.read_csv(RESULTS / "imbalance.csv")
    stats_ = json.loads((RESULTS / "stats_tests.json").read_text())
    fig_all_configs(df)
    fig_best_metrics(df)
    fig_folds(df, folds)
    fig_confusion(df, cms)
    fig_imbalance(imb)
    fig_preproc(miss, fs)
    fig_time(df)
    write_tables(df, miss, fs, imb, stats_)
    export_for_slides(df, imb, stats_)


def export_for_slides(df, imb, stats_):
    """Resumo em JSON consumido pelo gerador de slides (slides/build_slides.js)."""
    eda = json.loads((RESULTS / "eda_summary.json").read_text())
    best = _best_per_algo(df)
    data = {
        "eda": eda,
        "best_per_algo": best[["algorithm", "config", "description", "accuracy_mean", "precision_mean",
                               "recall_mean", "f1_mean", "f1_std", "roc_auc_mean", "tn", "fp", "fn",
                               "tp"]].to_dict(orient="records"),
        "all": df[["algorithm", "config", "description", "accuracy_mean", "f1_mean"]].to_dict(orient="records"),
        "imbalance": imb[["algorithm", "config", "treatment", "precision_mean", "recall_mean",
                          "f1_mean", "balanced_accuracy_mean", "accuracy_mean"]].to_dict(orient="records"),
        "stats": stats_,
    }
    (RESULTS / "slides_data.json").write_text(json.dumps(data, indent=1, ensure_ascii=False))
