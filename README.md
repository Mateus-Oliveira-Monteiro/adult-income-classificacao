# Classificação de renda — Adult Income (UCI)

Análise completa de classificação binária (`<=50K` vs `>50K`) no dataset **Adult Income** do
UCI Machine Learning Repository: investigação dos dados, pré-processamento justificado,
comparação de **6 algoritmos × 3 configurações de hiperparâmetros** com **validação cruzada
estratificada 10-fold** (semente fixa = 42), estudo do desbalanceamento de classes e testes
estatísticos.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![imbalanced-learn](https://img.shields.io/badge/imbalanced--learn-SMOTE-6A5ACD)

## Resultados em uma olhada

| Algoritmo (melhor config.) | Acurácia | Precisão | Recall | **F1 (>50K)** | ROC-AUC |
|---|---|---|---|---|---|
| **Gradient Boosting** (GB-2: lr=0,05, 400 it.) | **0,874** | **0,784** | 0,656 | **0,714** | **0,930** |
| Random Forest (RF-3: 300 árv., depth 20, feat 0,3) | 0,867 | 0,779 | 0,620 | 0,691 | 0,919 |
| KNN (KNN-3: k=31, manhattan) | 0,848 | 0,706 | 0,628 | 0,665 | 0,901 |
| Árvore de Decisão (DT-3: depth 12, leaf 20) | 0,858 | 0,781 | 0,568 | 0,658 | 0,907 |
| Regressão Logística (LR-3: C=100) | 0,846 | 0,717 | 0,590 | 0,647 | 0,900 |
| Naive Bayes (NB-3: var_smoothing=0,1) | 0,749 | 0,486 | **0,870** | 0,624 | 0,881 |

*Médias da validação cruzada estratificada 10-fold. Métricas de precisão/recall/F1 referem-se à classe minoritária `>50K`.*

- **Gradient Boosting** venceu os outros 5 algoritmos **em todos os 10 folds** (Friedman p ≈ 5·10⁻⁹; Wilcoxon + Holm p ≈ 0,01). As 3 configurações de GB empatam; a padrão (GB-1) é 3× mais rápida.
- **Desbalanceamento (76/24)**: `class_weight='balanced'` eleva o recall de `>50K` de 66% para 86% no GB (precisão 78% → 61%); melhora o F1 da Regressão Logística (+0,024), mas não o do GB.
- **Pré-processamento validado por experimento**: faltantes como categoria `Unknown`; remover `education` (redundante) e `fnlwgt` (peso amostral) não altera o desempenho; seleção agressiva piora.

<p align="center">
  <img src="figures/08_metricas_melhores.png" width="100%" alt="Métricas da melhor configuração de cada algoritmo">
</p>
<p align="center">
  <img src="figures/10_matrizes_confusao.png" width="80%" alt="Matrizes de confusão">
</p>

### Pipeline do experimento

```mermaid
flowchart LR
    A[(Adult Income<br/>UCI · 48 mil linhas)] --> B[EDA<br/>src/eda.py]
    B --> C[Pré-processamento<br/>faltantes → Unknown<br/>one-hot · escala]
    C --> D{{6 algoritmos × 3 configs}}
    D --> E[CV estratificada 10-fold<br/>seed = 42]
    E --> F[Friedman + Wilcoxon/Holm]
    E --> G[Desbalanceamento<br/>class_weight · undersampling · SMOTE]
    F & G --> H[figures/ e results/]
```

### Mais gráficos

| F1 por fold | Tratamentos de desbalanceamento | Tempo × F1 |
|:---:|:---:|:---:|
| <img src="figures/09_f1_por_fold.png" width="300"> | <img src="figures/11_desbalanceamento.png" width="300"> | <img src="figures/13_tempo_vs_f1.png" width="300"> |

Todos os 13 gráficos estão em [`figures/`](figures).


---

## Ferramenta escolhida: Python

Entre Python, WEKA e Orange, escolhemos **Python (scikit-learn + imbalanced-learn)** porque:

1. **Pipelines sem vazamento de dados** — imputação, codificação, padronização e reamostragem
   (SMOTE/undersampling) são ajustadas *dentro* de cada fold de treino com `Pipeline`; em
   ferramentas gráficas isso é fácil de errar.
2. **Reprodutibilidade total** — todo o experimento roda com um único comando e uma semente fixa;
   o código versionado é o próprio registro do experimento.
3. **Flexibilidade** — 18 configurações + 3 estudos auxiliares + testes de Friedman/Wilcoxon +
   gráficos customizados, tudo automatizado. No WEKA/Orange cada variação seria configurada à mão.
4. **Ecossistema** — `imbalanced-learn` (SMOTE, undersampling), `scipy.stats` (testes) e
   `matplotlib` (figuras) integram-se diretamente.

---

## Estrutura do repositório

```
.
├── main.py                  # ponto de entrada: roda tudo (EDA → experimentos → figuras)
├── requirements.txt         # versões exatas das bibliotecas
├── data/raw/                # adult.data, adult.test, adult.names (originais da UCI)
├── src/
│   ├── config.py            # caminhos, semente aleatória, listas de atributos, paleta
│   ├── data.py              # leitura e limpeza (rótulos, espaços, '?', duplicatas)
│   ├── eda.py               # investigação do dataset antes de qualquer transformação
│   ├── preprocessing.py     # ColumnTransformer: imputação, one-hot, log1p, z-score
│   ├── models.py            # 6 algoritmos × 3 configurações de hiperparâmetros
│   ├── evaluation.py        # CV estratificada 10-fold, métricas e matriz de confusão
│   ├── experiments.py       # faltantes, seleção de atributos, comparação, desbalanceamento, testes
│   ├── plots.py             # figuras comparativas + tabelas em Markdown
│   └── plotstyle.py         # estilo visual das figuras
├── results/                 # CSV/JSON com todas as métricas por fold + tabelas.md + log
└── figures/                 # 13 figuras PNG com a investigação e os resultados
```

---

## Como reproduzir

Requisitos: Python ≥ 3.10 (testado em 3.11). Os dados já estão em `data/raw/` (baixados de
<https://archive.ics.uci.edu/dataset/2/adult>).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py            # tudo: investigação, experimentos e figuras (~25 min em 10 núcleos)
```

Atalhos:

```bash
python main.py --eda      # só a investigação do dataset (segundos)
python main.py --plots    # só regera figuras e tabelas a partir de results/
```

Todos os pontos aleatórios (divisão dos folds, árvores, florestas, boosting, SMOTE,
undersampling, informação mútua) usam `RANDOM_STATE = 42` (`src/config.py`), portanto os
resultados são reproduzíveis.

---

## Metodologia (resumo)

### 1. Investigação (antes de qualquer transformação) — `src/eda.py`
- União de `adult.data` (32.561) + `adult.test` (16.281) = **48.842 instâncias**, 14 atributos
  (6 numéricos, 8 categóricos) + alvo.
- **Inconsistências encontradas:** rótulos do teste com ponto final (`>50K.`), 1ª linha espúria
  no arquivo de teste, espaços antes dos valores, faltantes codificados como `?`,
  **52 linhas duplicadas**, registros `Husband` com `sex=Female` (1) e `Wife` com `sex=Male` (3),
  `capital-gain = 99999` (valor de teto, 244 casos).
- **Redundância:** `education` e `education-num` têm mapeamento 1:1 (mesma informação).
- **Faltantes:** `workclass` (5,7%), `occupation` (5,8%), `native-country` (1,8%);
  7,4% das linhas. `workclass` e `occupation` faltam juntos (padrão não aleatório) e essas
  linhas têm **taxa de >50K bem menor** (13% vs 25%).
- **Desbalanceamento:** 76% `<=50K` vs 24% `>50K` (≈ 3,2 : 1).

### 2. Pré-processamento — `src/data.py`, `src/preprocessing.py`
| Etapa | Decisão | Justificativa |
|---|---|---|
| Limpeza | remover `.` dos rótulos, `strip`, `?`→NaN, remover 52 duplicatas | corrigir inconsistências de formato |
| Faltantes | categoria própria **`Unknown`** | ausência é informativa (MNAR); não perde 7,4% das linhas; testado vs. moda e remoção |
| Categóricos | **one-hot** (`min_frequency=20` agrupa categorias raras, ex. países) | atributos nominais sem ordem |
| Numéricos | **`log1p`** em `capital-gain/loss` + **z-score** (`StandardScaler`) em todos | escalas muito diferentes afetam KNN/LR; caudas longas |
| Seleção | remover `education` (redundante) e `fnlwgt` (peso amostral) | testado com CV (`results/feature_selection.csv`) |
| Desbalanceamento | CV **estratificada** + métricas da classe minoritária; comparação de `class_weight`, undersampling e SMOTE | `results/imbalance.csv` |

Todo o pré-processamento fica **dentro do `Pipeline`**, ajustado apenas nos folds de treino.

### 3. Experimentos — `src/models.py`, `src/evaluation.py`, `src/experiments.py`
- `StratifiedKFold(n_splits=10, shuffle=True, random_state=42)` — mesmos folds para todos.
- Métricas por fold: acurácia, precisão, recall, F1 (classe `>50K`), F1-macro, acurácia
  balanceada, ROC-AUC; matriz de confusão = soma das matrizes dos 10 folds de teste.
- Algoritmos: KNN, Naive Bayes, Árvore de Decisão, Regressão Logística, Random Forest e
  Gradient Boosting (HistGradientBoosting), 3 configurações cada (ver `src/models.py`).
- Critério principal de comparação: **F1 da classe `>50K`** (a acurácia é inflada pela classe
  majoritária: um classificador que sempre diz `<=50K` já tem 76%).
