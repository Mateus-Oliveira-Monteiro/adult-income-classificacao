"""Pipeline de pré-processamento.

Todo o pré-processamento fica DENTRO de um sklearn Pipeline, de modo que imputação,
codificação e padronização são ajustadas apenas nos folds de treino de cada
iteração da validação cruzada (sem vazamento de informação do fold de teste).
"""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .config import CATEGORICAL, NUMERIC

SKEWED = ["capital-gain", "capital-loss"]


def _to_object(X):
    # Garante dtype object (pandas 3 usa dtype "str"), compatível com SimpleImputer.
    return X.astype(object)


def build_preprocessor(numeric=NUMERIC, categorical=CATEGORICAL, missing="unknown"):
    """Cria o ColumnTransformer.

    missing:
      - "unknown": faltantes viram a categoria "Unknown" (estratégia escolhida)
      - "mode":    faltantes recebem a moda (categoria mais frequente)
    """
    skewed = [c for c in numeric if c in SKEWED]
    regular = [c for c in numeric if c not in SKEWED]

    if missing == "unknown":
        imputer = SimpleImputer(strategy="constant", fill_value="Unknown")
    elif missing == "mode":
        imputer = SimpleImputer(strategy="most_frequent")
    else:
        raise ValueError(missing)

    cat_pipe = Pipeline([
        ("to_obj", FunctionTransformer(_to_object, feature_names_out="one-to-one")),
        ("impute", imputer),
        # categorias raras (<20 ocorrências no treino, ex.: países pouco frequentes)
        # são agrupadas em uma coluna "infrequent"
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20,
                                 sparse_output=False)),
    ])
    transformers = [
        ("num", StandardScaler(), regular),
        ("cat", cat_pipe, categorical),
    ]
    if skewed:
        transformers.insert(1, ("skew", Pipeline([
            ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
        ]), skewed))
    return ColumnTransformer(transformers, verbose_feature_names_out=False)
