"""Pruebas del cliente de Ollama con un servidor FALSO (no requiere Ollama instalado)."""

import pytest
import requests

from heladas.ollama_cliente import LLMNoDisponible, OllamaCliente


class Resp:
    def __init__(self, datos, codigo=200):
        self._d, self.status_code = datos, codigo

    def json(self):
        return self._d

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(str(self.status_code))


class SesionFalsa:
    def __init__(self, modelos, contenido="Hola", falla=False):
        self.modelos, self.contenido, self.falla, self.enviado = modelos, contenido, falla, None

    def get(self, url, timeout=None):
        if self.falla:
            raise requests.exceptions.ConnectionError("apagado")
        return Resp({"models": [{"name": m} for m in self.modelos]})

    def post(self, url, json=None, timeout=None):
        if self.falla:
            raise requests.exceptions.ConnectionError("apagado")
        self.enviado = json
        return Resp({"message": {"content": self.contenido}})


def test_detecta_automaticamente_un_modelo_qwen():
    c = OllamaCliente(session=SesionFalsa(["llama3.2:3b", "qwen2.5:3b"]), modelo=None)
    assert c.elegir_modelo() == "qwen2.5:3b"


def test_respeta_el_modelo_pedido_si_esta_instalado():
    c = OllamaCliente(session=SesionFalsa(["llama3.2:3b", "qwen2.5:3b"]), modelo="llama3.2:3b")
    assert c.elegir_modelo() == "llama3.2:3b"


def test_si_el_pedido_no_existe_usa_otro_instalado():
    c = OllamaCliente(session=SesionFalsa(["qwen3:4b"]), modelo="no-existe")
    assert c.elegir_modelo() == "qwen3:4b"


def test_sin_modelos_no_esta_disponible():
    c = OllamaCliente(session=SesionFalsa([]))
    assert not c.disponible(cache_segundos=0)
    with pytest.raises(LLMNoDisponible):
        c.chat([{"role": "user", "content": "hola"}])


def test_ollama_apagado_no_esta_disponible_y_chat_falla_con_error_claro():
    c = OllamaCliente(session=SesionFalsa([], falla=True))
    assert not c.disponible(cache_segundos=0)
    with pytest.raises(LLMNoDisponible):
        c.chat([{"role": "user", "content": "hola"}])


def test_quita_el_razonamiento_interno_think():
    c = OllamaCliente(session=SesionFalsa(["qwen3:4b"], contenido="<think>pienso...</think>Respuesta final"))
    assert c.chat([{"role": "user", "content": "hola"}]) == "Respuesta final"


def test_qwen3_se_pide_sin_razonamiento_largo():
    sesion = SesionFalsa(["qwen3:4b"])
    OllamaCliente(session=sesion).chat([{"role": "user", "content": "hola"}])
    assert sesion.enviado["think"] is False


def test_chat_json_devuelve_dict_vacio_si_no_es_json():
    c = OllamaCliente(session=SesionFalsa(["qwen2.5:3b"], contenido="esto no es json"))
    assert c.chat_json([{"role": "user", "content": "x"}]) == {}


def test_chat_json_parsea_json_valido():
    c = OllamaCliente(session=SesionFalsa(["qwen2.5:3b"], contenido='{"intent": "iniciar"}'))
    assert c.chat_json([{"role": "user", "content": "x"}]) == {"intent": "iniciar"}
