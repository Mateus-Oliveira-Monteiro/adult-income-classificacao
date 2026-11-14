"""Configurações globais do projeto (caminhos, semente, paleta)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
FIGURES = ROOT / "figures"
RESULTS = ROOT / "results"

# Semente aleatória fixa usada em TODOS os pontos estocásticos
# (folds da validação cruzada, árvores, florestas, boosting, SMOTE, undersampling).
RANDOM_STATE = 42
N_FOLDS = 10
N_JOBS = -1

COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education-num",
    "marital-status", "occupation", "relationship", "race", "sex",
    "capital-gain", "capital-loss", "hours-per-week", "native-country", "income",
]
TARGET = "income"
POSITIVE = ">50K"

NUMERIC_ALL = ["age", "fnlwgt", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
CATEGORICAL_ALL = ["workclass", "education", "marital-status", "occupation",
                   "relationship", "race", "sex", "native-country"]

# Atributos removidos após a investigação (ver relatório, seção de seleção de atributos):
#  - education: redundante (mapeamento 1:1 com education-num)
#  - fnlwgt: peso amostral do censo, não é característica do indivíduo
DROPPED = ["education", "fnlwgt"]
NUMERIC = [c for c in NUMERIC_ALL if c not in DROPPED]
CATEGORICAL = [c for c in CATEGORICAL_ALL if c not in DROPPED]

# Paleta sóbria (validada para daltonismo: azul x laranja; demais em cinza)
C_NEG = "#2a78d6"      # classe <=50K / destaque principal
C_POS = "#eb6834"      # classe >50K / destaque secundário
C_GREY = "#a3a8b0"
C_DARK = "#2b2f36"
C_MUTED = "#6b717a"
C_GRID = "#e6e8eb"
SEQ_CMAP = ["#f4f8fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
