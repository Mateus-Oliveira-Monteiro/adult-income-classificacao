### Tabela A — Todas as configurações (média ± desvio-padrão nos 10 folds; métricas da classe >50K)

| Algoritmo | Config | Hiperparâmetros | Acurácia | Precisão | Recall | F1 | ROC-AUC | Treino/fold (s) |
|---|---|---|---|---|---|---|---|---|
| KNN | KNN-1 | k=5, pesos uniformes, euclidiana | 0.8338 ± 0.0042 | 0.6682 ± 0.0096 | 0.6078 ± 0.0131 | 0.6365 ± 0.0101 | 0.8600 | 0.20 |
| KNN | KNN-2 | k=15, pesos por distância, euclidiana | 0.8365 ± 0.0037 | 0.6778 ± 0.0108 | 0.6047 ± 0.0071 | 0.6391 ± 0.0068 | 0.8639 | 0.21 |
| KNN | **KNN-3** | k=31, pesos uniformes, manhattan | 0.8485 ± 0.0039 | 0.7064 ± 0.0122 | 0.6285 ± 0.0093 | **0.6651 ± 0.0074** | 0.9006 | 0.20 |
| Naive Bayes | NB-1 | Gaussiano, var_smoothing=1e-9 | 0.6445 ± 0.0231 | 0.3948 ± 0.0164 | 0.9020 ± 0.0138 | 0.5489 ± 0.0147 | 0.8418 | 0.27 |
| Naive Bayes | NB-2 | Gaussiano, var_smoothing=1e-3 | 0.7320 ± 0.0077 | 0.4675 ± 0.0083 | 0.8584 ± 0.0109 | 0.6053 ± 0.0088 | 0.8496 | 0.27 |
| Naive Bayes | **NB-3** | Gaussiano, var_smoothing=1e-1 | 0.7488 ± 0.0058 | 0.4863 ± 0.0066 | 0.8697 ± 0.0113 | **0.6238 ± 0.0068** | 0.8810 | 0.25 |
| Árvore de Decisão | DT-1 | sem limite de profundidade (gini) | 0.8243 ± 0.0054 | 0.6386 ± 0.0125 | 0.6136 ± 0.0125 | 0.6258 ± 0.0111 | 0.7791 | 0.68 |
| Árvore de Decisão | DT-2 | max_depth=8 (gini) | 0.8572 ± 0.0056 | 0.7870 ± 0.0311 | 0.5556 ± 0.0285 | 0.6504 ± 0.0156 | 0.9033 | 0.51 |
| Árvore de Decisão | **DT-3** | max_depth=12, min_samples_leaf=20 (entropia) | 0.8585 ± 0.0057 | 0.7809 ± 0.0111 | 0.5684 ± 0.0242 | **0.6577 ± 0.0183** | 0.9069 | 0.55 |
| Regressão Logística | LR-1 | C=0.01 (regularização forte) | 0.8443 ± 0.0042 | 0.7221 ± 0.0136 | 0.5689 ± 0.0115 | 0.6363 ± 0.0097 | 0.8990 | 0.47 |
| Regressão Logística | LR-2 | C=1 | 0.8460 ± 0.0044 | 0.7170 ± 0.0141 | 0.5898 ± 0.0115 | 0.6471 ± 0.0094 | 0.8998 | 0.84 |
| Regressão Logística | **LR-3** | C=100 (regularização fraca) | 0.8460 ± 0.0044 | 0.7169 ± 0.0143 | 0.5904 ± 0.0126 | **0.6474 ± 0.0099** | 0.8997 | 0.85 |
| Random Forest | RF-1 | 100 árvores, sem limite de profundidade | 0.8500 ± 0.0049 | 0.7146 ± 0.0147 | 0.6223 ± 0.0096 | 0.6652 ± 0.0093 | 0.8951 | 5.36 |
| Random Forest | RF-2 | 300 árvores, min_samples_leaf=3 | 0.8654 ± 0.0045 | 0.7832 ± 0.0162 | 0.6060 ± 0.0107 | 0.6832 ± 0.0099 | 0.9195 | 13.57 |
| Random Forest | **RF-3** | 300 árvores, max_depth=20, max_features=0.3 | 0.8669 ± 0.0041 | 0.7788 ± 0.0139 | 0.6205 ± 0.0079 | **0.6906 ± 0.0086** | 0.9187 | 26.93 |
| Gradient Boosting | GB-1 | lr=0.1, 100 iterações (padrão) | 0.8744 ± 0.0047 | 0.7847 ± 0.0143 | 0.6553 ± 0.0108 | 0.7142 ± 0.0102 | 0.9299 | 4.40 |
| Gradient Boosting | **GB-2** | lr=0.05, 400 iterações, 31 folhas | 0.8743 ± 0.0041 | 0.7837 ± 0.0147 | 0.6562 ± 0.0103 | **0.7142 ± 0.0084** | 0.9301 | 14.35 |
| Gradient Boosting | GB-3 | lr=0.1, 300 iterações, max_depth=4, l2=1.0 | 0.8747 ± 0.0043 | 0.7874 ± 0.0132 | 0.6533 ± 0.0116 | 0.7140 ± 0.0097 | 0.9299 | 8.22 |

### Tabela B — Matrizes de confusão agregadas (melhor config. de cada algoritmo)

| Algoritmo (config) | VN (<=50K certo) | FP | FN | VP (>50K certo) | Recall <=50K | Recall >50K |
|---|---|---|---|---|---|---|
| KNN (KNN-3) | 34.055 | 3.054 | 4.340 | 7.341 | 0.918 | 0.628 |
| Naive Bayes (NB-3) | 26.376 | 10.733 | 1.522 | 10.159 | 0.711 | 0.870 |
| Árvore de Decisão (DT-3) | 35.247 | 1.862 | 5.042 | 6.639 | 0.950 | 0.568 |
| Regressão Logística (LR-3) | 34.382 | 2.727 | 4.785 | 6.896 | 0.927 | 0.590 |
| Random Forest (RF-3) | 35.048 | 2.061 | 4.433 | 7.248 | 0.944 | 0.620 |
| Gradient Boosting (GB-2) | 34.990 | 2.119 | 4.016 | 7.665 | 0.943 | 0.656 |

### Tabela C — Estratégias para valores faltantes

| Modelo | Estratégia | Nº amostras | Acurácia | F1 (>50K) |
|---|---|---|---|---|
| LR-2 | remover linhas | 45.175 | 0.8420 ± 0.0046 | 0.6521 ± 0.0101 |
| LR-2 | moda | 48.790 | 0.8455 ± 0.0044 | 0.6457 ± 0.0093 |
| LR-2 | categoria 'Unknown' | 48.790 | 0.8460 ± 0.0044 | 0.6471 ± 0.0094 |
| GB-1 | remover linhas | 45.175 | 0.8698 ± 0.0054 | 0.7151 ± 0.0120 |
| GB-1 | moda | 48.790 | 0.8743 ± 0.0056 | 0.7145 ± 0.0124 |
| GB-1 | categoria 'Unknown' | 48.790 | 0.8744 ± 0.0047 | 0.7142 ± 0.0102 |

### Tabela D — Seleção de atributos

| Modelo | Conjunto de atributos | Acurácia | F1 (>50K) | ROC-AUC |
|---|---|---|---|---|
| LR-2 | todos (14 atributos) | 0.8464 ± 0.0040 | 0.6475 ± 0.0087 | 0.9001 |
| LR-2 | sem education e fnlwgt (12) | 0.8460 ± 0.0044 | 0.6471 ± 0.0094 | 0.8998 |
| LR-2 | 12 + SelectKBest MI (k=20 colunas) | 0.8411 ± 0.0027 | 0.6310 ± 0.0058 | 0.8950 |
| GB-1 | todos (14 atributos) | 0.8745 ± 0.0037 | 0.7143 ± 0.0070 | 0.9295 |
| GB-1 | sem education e fnlwgt (12) | 0.8744 ± 0.0047 | 0.7142 ± 0.0102 | 0.9299 |
| GB-1 | 12 + SelectKBest MI (k=20 colunas) | 0.8702 ± 0.0054 | 0.6980 ± 0.0118 | 0.9266 |

### Tabela E — Tratamentos para o desbalanceamento

| Modelo | Tratamento | Acurácia | Precisão | Recall | F1 | Acurácia balanceada |
|---|---|---|---|---|---|---|
| Gradient Boosting (GB-2) | nenhum | 0.8743 | 0.7837 | 0.6562 | 0.7142 | 0.7995 |
| Gradient Boosting (GB-2) | class_weight='balanced' | 0.8339 | 0.6078 | 0.8636 | 0.7134 | 0.8441 |
| Gradient Boosting (GB-2) | undersampling aleatório | 0.8288 | 0.5982 | 0.8688 | 0.7085 | 0.8425 |
| Gradient Boosting (GB-2) | SMOTE | 0.8505 | 0.6619 | 0.7680 | 0.7110 | 0.8222 |
| Random Forest (RF-3) | nenhum | 0.8669 | 0.7788 | 0.6205 | 0.6906 | 0.7825 |
| Random Forest (RF-3) | class_weight='balanced' | 0.8280 | 0.6004 | 0.8418 | 0.7009 | 0.8327 |
| Random Forest (RF-3) | undersampling aleatório | 0.8128 | 0.5720 | 0.8682 | 0.6896 | 0.8318 |
| Random Forest (RF-3) | SMOTE | 0.8386 | 0.6290 | 0.7952 | 0.7024 | 0.8238 |
| Regressão Logística (LR-3) | nenhum | 0.8460 | 0.7169 | 0.5904 | 0.6474 | 0.7584 |
| Regressão Logística (LR-3) | class_weight='balanced' | 0.8030 | 0.5589 | 0.8409 | 0.6715 | 0.8160 |
| Regressão Logística (LR-3) | undersampling aleatório | 0.8026 | 0.5584 | 0.8403 | 0.6709 | 0.8155 |
| Regressão Logística (LR-3) | SMOTE | 0.8039 | 0.5605 | 0.8388 | 0.6719 | 0.8159 |

### Tabela F — Testes estatísticos (F1 por fold)

Friedman entre GB-2, RF-3, KNN-3, DT-3, LR-3, NB-3: χ² = 47.09, p = 5.46e-09

| Comparação | p (Wilcoxon) | p ajustado (Holm) |
|---|---|---|
| GB-2 × RF-3 | 0.0020 | 0.0098 |
| GB-2 × KNN-3 | 0.0020 | 0.0098 |
| GB-2 × DT-3 | 0.0020 | 0.0098 |
| GB-2 × LR-3 | 0.0020 | 0.0098 |
| GB-2 × NB-3 | 0.0020 | 0.0098 |
