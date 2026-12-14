import numpy as np
import pytest

from heladas.metricas import elegir_umbral, evaluar


def test_evaluar_calcula_matriz_y_metricas():
    m = evaluar([1, 1, 1, 0, 0, 0], [1, 1, 0, 1, 0, 0])
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (2, 1, 1, 2)
    assert m["recall"] == pytest.approx(2 / 3, abs=1e-3)
    assert m["precision"] == pytest.approx(2 / 3, abs=1e-3)


def test_modelo_trivial_tiene_buena_accuracy_pero_recall_cero():
    """Por eso la métrica justificada NO es accuracy."""
    y = np.array([1] * 20 + [0] * 80)
    m = evaluar(y, np.zeros_like(y))
    assert m["accuracy"] == pytest.approx(0.8)
    assert m["recall"] == 0.0 and m["fn"] == 20


def test_elegir_umbral_alcanza_el_recall_objetivo_en_validacion():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    prob = np.clip(y * 0.35 + rng.random(500) * 0.65, 0, 1)
    umbral, criterio = elegir_umbral(y, prob, recall_objetivo=0.9)
    assert evaluar(y, (prob >= umbral).astype(int))["recall"] >= 0.9
    assert "recall" in criterio


def test_elegir_umbral_baja_si_se_exige_mas_recall():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 500)
    prob = np.clip(y * 0.3 + rng.random(500) * 0.7, 0, 1)
    u_90, _ = elegir_umbral(y, prob, 0.90)
    u_99, _ = elegir_umbral(y, prob, 0.99)
    assert u_99 <= u_90
