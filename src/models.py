"""Algoritmos e configurações de hiperparâmetros avaliados (3 por algoritmo)."""
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from .config import RANDOM_STATE

RS = RANDOM_STATE


def model_grid():
    """Retorna {algoritmo: [(id_config, descrição, estimador), ...]}."""
    return {
        "KNN": [
            ("KNN-1", "k=5, pesos uniformes, euclidiana",
             KNeighborsClassifier(n_neighbors=5)),
            ("KNN-2", "k=15, pesos por distância, euclidiana",
             KNeighborsClassifier(n_neighbors=15, weights="distance")),
            ("KNN-3", "k=31, pesos uniformes, manhattan",
             KNeighborsClassifier(n_neighbors=31, metric="manhattan")),
        ],
        "Naive Bayes": [
            ("NB-1", "Gaussiano, var_smoothing=1e-9",
             GaussianNB(var_smoothing=1e-9)),
            ("NB-2", "Gaussiano, var_smoothing=1e-3",
             GaussianNB(var_smoothing=1e-3)),
            ("NB-3", "Gaussiano, var_smoothing=1e-1",
             GaussianNB(var_smoothing=1e-1)),
        ],
        "Árvore de Decisão": [
            ("DT-1", "sem limite de profundidade (gini)",
             DecisionTreeClassifier(random_state=RS)),
            ("DT-2", "max_depth=8 (gini)",
             DecisionTreeClassifier(max_depth=8, random_state=RS)),
            ("DT-3", "max_depth=12, min_samples_leaf=20 (entropia)",
             DecisionTreeClassifier(max_depth=12, min_samples_leaf=20,
                                    criterion="entropy", random_state=RS)),
        ],
        "Regressão Logística": [
            ("LR-1", "C=0.01 (regularização forte)",
             LogisticRegression(C=0.01, max_iter=2000)),
            ("LR-2", "C=1",
             LogisticRegression(C=1.0, max_iter=2000)),
            ("LR-3", "C=100 (regularização fraca)",
             LogisticRegression(C=100.0, max_iter=2000)),
        ],
        "Random Forest": [
            ("RF-1", "100 árvores, sem limite de profundidade",
             RandomForestClassifier(n_estimators=100, random_state=RS, n_jobs=1)),
            ("RF-2", "300 árvores, min_samples_leaf=3",
             RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                    random_state=RS, n_jobs=1)),
            ("RF-3", "300 árvores, max_depth=20, max_features=0.3",
             RandomForestClassifier(n_estimators=300, max_depth=20, max_features=0.3,
                                    random_state=RS, n_jobs=1)),
        ],
        "Gradient Boosting": [
            ("GB-1", "lr=0.1, 100 iterações (padrão)",
             HistGradientBoostingClassifier(early_stopping=False, random_state=RS)),
            ("GB-2", "lr=0.05, 400 iterações, 31 folhas",
             HistGradientBoostingClassifier(learning_rate=0.05, max_iter=400,
                                            early_stopping=False, random_state=RS)),
            ("GB-3", "lr=0.1, 300 iterações, max_depth=4, l2=1.0",
             HistGradientBoostingClassifier(learning_rate=0.1, max_iter=300, max_depth=4,
                                            l2_regularization=1.0, early_stopping=False,
                                            random_state=RS)),
        ],
    }
