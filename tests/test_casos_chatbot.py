"""Evaluación del chatbot con los casos de datos/casos_prueba_chatbot.json (mínimo 20 exigidos)."""

import datetime as dt

import pytest

from heladas.evaluar_chatbot import cargar_casos, ejecutar_caso, evaluar

CASOS = cargar_casos()
FECHA = dt.date.fromisoformat(CASOS["fecha_fija"])


def test_hay_al_menos_20_casos_de_prueba():
    assert len(CASOS["casos"]) >= 20


def test_los_casos_cubren_las_categorias_exigidas():
    categorias = {c["categoria"] for c in CASOS["casos"]}
    assert {"camino_feliz", "fallback", "derivacion", "conocimiento", "seguimiento", "prueba_del_cable", "error_datos"} <= categorias


@pytest.mark.parametrize("caso", CASOS["casos"], ids=[c["id"] for c in CASOS["casos"]])
def test_caso(caso):
    resultado = ejecutar_caso(caso, FECHA)
    assert resultado["paso"], f"{caso['id']} {caso['descripcion']}: {resultado['fallas']}"


def test_metricas_agregadas_existen_y_son_razonables():
    reporte = evaluar()
    assert reporte["casos_aprobados"] == reporte["casos"]
    for clave in ("tasa_resolucion", "tasa_fallback", "tasa_derivacion"):
        assert 0.0 <= reporte[clave] <= 1.0
