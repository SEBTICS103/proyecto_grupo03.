import pytest

gr = pytest.importorskip("gradio")

from heladas.app_gradio import construir_interfaz, estado_componentes
from heladas.chatbot import Chatbot
from heladas.simulacion import ModeloCaido, ModeloSimulado


def test_la_interfaz_se_construye():
    assert isinstance(construir_interfaz(Chatbot(ModeloSimulado())), gr.Blocks)


def test_el_estado_avisa_si_la_api_esta_apagada():
    assert "APAGADA" in estado_componentes(Chatbot(ModeloCaido()))
    assert "conectada" in estado_componentes(Chatbot(ModeloSimulado()))
