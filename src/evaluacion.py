"""Metricas y comparacion de modelos (clase positiva = spam)."""
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)

METRICAS = {"exactitud": "accuracy", "precision": "precision",
            "recall": "recall", "f1": "f1"}


def evaluar_clasificacion(modelo, X_test, y_test) -> dict:
    """Metricas sobre una particion de prueba ya separada."""
    pred = modelo.predict(X_test)
    return {
        "exactitud": round(accuracy_score(y_test, pred), 4),
        "precision": round(precision_score(y_test, pred), 4),
        "recall": round(recall_score(y_test, pred), 4),
        "f1": round(f1_score(y_test, pred), 4),
    }


def validacion_cruzada(modelo, X, y, k: int = 5, semilla: int = 42) -> dict:
    """Media de cada metrica en k pliegues estratificados."""
    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=semilla)
    r = cross_validate(modelo, X, y, cv=cv, scoring=METRICAS)
    return {
        "exactitud": r["test_exactitud"].mean(),
        "precision": r["test_precision"].mean(),
        "recall": r["test_recall"].mean(),
        "f1": r["test_f1"].mean(),
        "f1_desv": r["test_f1"].std(),
        "seg_entrenamiento": r["fit_time"].mean(),
    }


def predicciones_cruzadas(modelo, X, y, k: int = 5, semilla: int = 42):
    """Prediccion de cada mensaje cuando estaba fuera del entrenamiento."""
    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=semilla)
    return cross_val_predict(modelo, X, y, cv=cv)


def matriz(y, pred):
    """Filas = real, columnas = predicho. Orden: ham (0), spam (1)."""
    return confusion_matrix(y, pred, labels=[0, 1])


def tabla_comparativa(resultados: dict) -> pd.DataFrame:
    """resultados: {nombre_modelo: dict_de_metricas}"""
    tabla = pd.DataFrame(resultados).T.round(4)
    return tabla.sort_values("f1", ascending=False)
