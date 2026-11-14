"""Carregamento e limpeza do dataset Adult Income (UCI)."""
import numpy as np
import pandas as pd

from .config import COLUMNS, DATA_RAW, POSITIVE, TARGET


def load_raw() -> pd.DataFrame:
    """Lê adult.data e adult.test SEM nenhuma transformação (para a investigação)."""
    train = pd.read_csv(DATA_RAW / "adult.data", names=COLUMNS, skipinitialspace=True)
    # adult.test tem uma 1ª linha espúria ("|1x3 Cross validator")
    test = pd.read_csv(DATA_RAW / "adult.test", names=COLUMNS, skipinitialspace=True, skiprows=1)
    train["source"] = "adult.data"
    test["source"] = "adult.test"
    return pd.concat([train, test], ignore_index=True)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Corrige as inconsistências encontradas na investigação.

    1. Rótulos do arquivo de teste vêm com ponto final (">50K.") -> remove o ponto.
    2. Espaços extras nas strings -> strip.
    3. "?" representa valor faltante -> NaN.
    4. Linhas duplicadas -> removidas (não agregam informação e inflam a CV).
    """
    df = df.copy()
    obj_cols = df.select_dtypes(include=["object", "string"]).columns
    for c in obj_cols:
        df[c] = df[c].astype(str).str.strip()
    df[TARGET] = df[TARGET].str.rstrip(".")
    df = df.replace("?", np.nan)
    df = df.drop(columns=["source"]).drop_duplicates().reset_index(drop=True)
    return df


def load_clean():
    """Retorna X (DataFrame) e y (0/1, 1 = >50K)."""
    df = clean(load_raw())
    y = (df[TARGET] == POSITIVE).astype(int).to_numpy()
    X = df.drop(columns=[TARGET])
    return X, y
