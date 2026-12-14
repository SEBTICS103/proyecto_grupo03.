"""PRUEBA DEL CABLE: si se desconecta un componente, el otro debe notarlo.

Se usa la API REAL (con el modelo entrenado) conectada al chatbot real; luego se «corta el cable».
"""

import re

import pytest
from fastapi.testclient import TestClient

from heladas.api import crear_app
from heladas.chatbot import Chatbot, Sesion
from heladas.cliente_modelo import ClienteModelo, ModeloNoDisponible

CONSULTA = "¿va a helar? Huancayo, papa, floración, mínima -1, máxima 17, despejado, calmo"


@pytest.fixture(scope="module")
def api(predictor):
    with TestClient(crear_app(predictor)) as c:
        yield c


def _porcentaje(texto):
    return int(re.search(r"Probabilidad de helada: \*\*(\d+) %", texto).group(1))


def test_el_chatbot_muestra_exactamente_lo_que_calcula_la_red_neuronal(api, predictor, hoy_fijo):
    bot = Chatbot(ClienteModelo(base_url="", session=api), hoy=hoy_fijo)
    s = Sesion()
    bot.responder(s, CONSULTA)
    respuesta = bot.responder(s, "sí")
    directo = predictor.predecir("Huancayo", 17, -1, 10, 3, 6)  # mismo cálculo, sin chatbot
    assert _porcentaje(respuesta) == round(directo["probabilidad"] * 100)


def test_cambiar_el_modelo_cambia_la_respuesta_del_chatbot(api, hoy_fijo):
    """Si nada cambiara al cambiar el modelo, no estarían integrados."""
    bot = Chatbot(ClienteModelo(base_url="", session=api), hoy=hoy_fijo)
    s1, s2 = Sesion(), Sesion()
    bot.responder(s1, CONSULTA)
    bot.responder(s2, CONSULTA.replace("-1", "7").replace("despejado", "nublado"))
    p_frio = _porcentaje(bot.responder(s1, "sí"))
    p_templado = _porcentaje(bot.responder(s2, "sí"))
    assert p_frio > p_templado + 20


def test_cortar_el_cable_hace_que_el_chatbot_lo_detecte_y_no_invente(hoy_fijo):
    # puerto 1: nadie escucha (API apagada)
    bot = Chatbot(ClienteModelo(base_url="http://127.0.0.1:1", timeout=1.0), hoy=hoy_fijo)
    s = Sesion()
    bot.responder(s, CONSULTA)
    respuesta = bot.responder(s, "sí")
    assert "no voy a darte una estimación" in respuesta
    assert "Probabilidad de helada" not in respuesta
    assert s.metricas["errores_modelo"] == 1


def test_el_cliente_lanza_modelo_no_disponible_si_la_api_esta_apagada():
    with pytest.raises(ModeloNoDisponible):
        ClienteModelo(base_url="http://127.0.0.1:1", timeout=1.0).predecir("Huancayo", 17, -1, 10, 3, 6)


def test_api_sin_modelo_cargado_tambien_corta_el_cable(tmp_path, hoy_fijo):
    from heladas.predictor import Predictor

    with TestClient(crear_app(Predictor(tmp_path))) as c:
        bot = Chatbot(ClienteModelo(base_url="", session=c), hoy=hoy_fijo)
        s = Sesion()
        bot.responder(s, CONSULTA)
        assert "no voy a darte una estimación" in bot.responder(s, "sí")
