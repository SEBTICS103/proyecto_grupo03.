"""Métricas del clasificador de heladas y elección justificada del umbral.

El error más costoso es el FALSO NEGATIVO: decir «tranquilo» y que la helada llegue.
Por eso la métrica principal es el recall de la clase «helada» (y F2, que pesa el recall
el doble que la precisión), no la exactitud (accuracy): un modelo que nunca avisa
tendría ~77 % de accuracy y 0 % de recall.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix


def evaluar(y_true, y_pred, probabilidades=None) -> dict:
    """Calcula la matriz de confusión y las métricas orientadas al error costoso.

    Args:
        y_true: etiquetas reales (0/1).
        y_pred: predicciones binarias (0/1).
        probabilidades: probabilidades de la clase 1 (opcional, para PR-AUC).

    Returns:
        Diccionario con tp, fp, fn, tn, recall, precision, f2, accuracy y pr_auc.
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    f2 = 5 * precision * recall / (4 * precision + recall) if (4 * precision + recall) else 0.0
    resultado = {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "recall": round(float(recall), 4),
        "precision": round(float(precision), 4),
        "f2": round(float(f2), 4),
        "accuracy": round(float((tp + tn) / len(y_true)), 4),
    }
    if probabilidades is not None and len(set(y_true.tolist())) == 2:
        resultado["pr_auc"] = round(float(average_precision_score(y_true, probabilidades)), 4)
    return resultado


def elegir_umbral(y_true, probabilidades, recall_objetivo: float = 0.90) -> tuple[float, str]:
    """Elige el umbral de decisión SOBRE VALIDACIÓN (nunca sobre prueba).

    Criterio: entre los umbrales que alcanzan ``recall_objetivo`` en validación, el de
    mayor precisión (menos falsas alarmas). Si ninguno lo alcanza, el que maximiza F2.

    Returns:
        (umbral, criterio) donde criterio describe cómo se eligió.
    """
    y_true = np.asarray(y_true).astype(int)
    prob = np.asarray(probabilidades, dtype=float).ravel()
    candidatos = np.round(np.arange(0.02, 0.99, 0.01), 2)
    mejor_umbral, mejor_precision = None, -1.0
    mejor_f2, umbral_f2 = -1.0, 0.5
    for u in candidatos:
        m = evaluar(y_true, (prob >= u).astype(int))
        if m["f2"] > mejor_f2:
            mejor_f2, umbral_f2 = m["f2"], float(u)
        if m["recall"] >= recall_objetivo and m["precision"] >= mejor_precision:
            mejor_precision, mejor_umbral = m["precision"], float(u)
    if mejor_umbral is not None:
        return mejor_umbral, f"mayor precisión con recall >= {recall_objetivo:.0%} en validación"
    return umbral_f2, "maximiza F2 en validación (no se alcanzó el recall objetivo)"
