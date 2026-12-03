"""Carga y preparacion de datos del proyecto (SMS spam)."""
import pandas as pd
from sklearn.model_selection import train_test_split

COLUMNA_TEXTO = "texto"
COLUMNA_OBJETIVO = "spam"   # 1 = spam, 0 = ham


def cargar(ruta: str) -> pd.DataFrame:
    """Lee el CSV limpio y valida que tenga el texto y la columna objetivo."""
    df = pd.read_csv(ruta)
    for col in (COLUMNA_TEXTO, COLUMNA_OBJETIVO):
        if col not in df.columns:
            raise ValueError(f"Falta la columna '{col}'")
    return df


def separar(df: pd.DataFrame, semilla: int = 42):
    """Devuelve X_train, X_test, y_train, y_test (80/20, estratificado)."""
    X = df[COLUMNA_TEXTO]
    y = df[COLUMNA_OBJETIVO]
    return train_test_split(X, y, test_size=0.2, random_state=semilla, stratify=y)
