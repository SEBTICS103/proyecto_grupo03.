import json

import joblib
import numpy as np
import pytest

from heladas.caracteristicas import features_desde_dataframe
from heladas.config import FEATURES
from heladas.datos import agregar_objetivo, particion_temporal, validar_dataset
from heladas.entrenar import NOMBRE_ESCALADOR, NOMBRE_FICHA, NOMBRE_MODELO
from heladas.predictor import ModeloNoCargado, Predictor, nivel_de_riesgo


def test_se_guardan_modelo_escalador_y_ficha(modelo_entrenado):
    carpeta, _ = modelo_entrenado
    for nombre in (NOMBRE_MODELO, NOMBRE_ESCALADOR, NOMBRE_FICHA):
        assert (carpeta / nombre).exists()


def test_ficha_declara_datos_metrica_umbral_y_limitaciones(modelo_entrenado):
    _, ficha = modelo_entrenado
    assert ficha["datos"]["fuente"] == "sintetico"
    assert "SINTÉTICOS" in ficha["datos"]["declaracion"]
    assert "recall" in ficha["metrica_principal"]["nombre"]
    assert 0 < ficha["umbral"]["valor"] < 1
    assert ficha["caracteristicas"] == FEATURES
    assert len(ficha["limitaciones"]) >= 3


def test_ficha_en_disco_es_json_valido_y_coincide(modelo_entrenado):
    carpeta, ficha = modelo_entrenado
    assert json.loads((carpeta / NOMBRE_FICHA).read_text(encoding="utf-8"))["version"] == ficha["version"]


def test_hay_lineas_base_trivial_y_simple_ademas_de_la_red(modelo_entrenado):
    _, ficha = modelo_entrenado
    assert {"trivial", "persistencia", "regresion_logistica", "mlp"} <= set(ficha["metricas_prueba"])


def test_la_red_supera_a_la_linea_base_trivial_en_recall(modelo_entrenado):
    m = modelo_entrenado[1]["metricas_prueba"]
    assert m["trivial"]["recall"] == 0.0
    assert m["mlp"]["recall"] > 0.5


def test_particion_temporal_en_la_ficha(modelo_entrenado):
    p = modelo_entrenado[1]["particion"]
    assert "temporal" in p["tipo"] and p["escalador_ajustado_con"] == "solo entrenamiento"
    assert p["entrenamiento"] > p["validacion"] > 0 and p["prueba"] > 0


def test_el_escalador_se_ajusto_solo_con_entrenamiento(modelo_entrenado, df_pequeno):
    """Anti-fuga: la media del escalador debe ser la de entrenamiento, no la de todo el dataset."""
    carpeta, _ = modelo_entrenado
    escalador = joblib.load(carpeta / NOMBRE_ESCALADOR)
    datos = agregar_objetivo(validar_dataset(df_pequeno))
    entrenamiento, _, _ = particion_temporal(datos)
    media_train = features_desde_dataframe(entrenamiento).mean(axis=0)
    media_todo = features_desde_dataframe(datos).mean(axis=0)
    np.testing.assert_allclose(escalador.mean_, media_train, rtol=1e-3, atol=1e-3)
    assert not np.allclose(escalador.mean_, media_todo, rtol=1e-4, atol=1e-4)


# --- Predictor ----------------------------------------------------------------------------------
def test_predictor_devuelve_probabilidad_y_nivel(predictor):
    r = predictor.predecir("Huancayo", 18, -1, 10, 3, 6)
    assert 0.0 <= r["probabilidad"] <= 1.0
    assert r["nivel"] in {"alerta", "vigilancia", "bajo"}
    assert r["fuente_datos"] == "sintetico"


def test_noche_fria_y_despejada_es_mas_riesgosa_que_noche_templada_y_nublada(predictor):
    fria = predictor.predecir("Huancayo", 18, -2, 10, 3, 6)["probabilidad"]
    templada = predictor.predecir("Huancayo", 17, 6, 90, 18, 1)["probabilidad"]
    assert fria > 0.5 > templada


def test_predictor_rechaza_zona_desconocida(predictor):
    with pytest.raises(ValueError, match="Zona desconocida"):
        predictor.predecir("Lima", 18, 0, 10, 3, 6)


def test_predictor_sin_artefactos_da_error_claro(tmp_path):
    with pytest.raises(ModeloNoCargado, match="heladas.entrenar"):
        Predictor(tmp_path).predecir("Huancayo", 18, 0, 10, 3, 6)


@pytest.mark.parametrize(
    "prob,esperado", [(0.9, "alerta"), (0.4, "alerta"), (0.3, "vigilancia"), (0.2, "vigilancia"), (0.1, "bajo")]
)
def test_nivel_de_riesgo(prob, esperado):
    assert nivel_de_riesgo(prob, 0.4) == esperado
