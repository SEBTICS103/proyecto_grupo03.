"""Cliente mínimo de Ollama (modelo de lenguaje local, sin API key).

- Detecta automáticamente qué modelos hay instalados (prefiere Qwen), así no hace falta
  recordar el nombre exacto: ``ollama list`` lo muestra.
- Si Ollama no está disponible, lanza ``LLMNoDisponible`` y el chatbot sigue funcionando
  con reglas (degradación elegante).
"""

from __future__ import annotations

import json
import re
import time

import requests

from heladas.config import OLLAMA_MODELO, OLLAMA_URL


class LLMNoDisponible(RuntimeError):
    """Ollama no responde o no tiene modelos instalados."""


class OllamaCliente:
    """Habla con el servidor de Ollama por HTTP (``/api/tags`` y ``/api/chat``)."""

    def __init__(
        self,
        url: str = OLLAMA_URL,
        modelo: str | None = OLLAMA_MODELO,
        timeout: float = 90.0,
        session=None,
    ) -> None:
        self.url = url.rstrip("/")
        self.modelo_preferido = modelo
        self.timeout = timeout
        self.session = session or requests
        self._modelo_elegido: str | None = None
        self._ultimo_chequeo = 0.0
        self._ultimo_estado = False

    # --- Descubrimiento de modelos -------------------------------------------------------
    def modelos_instalados(self) -> list[str]:
        """Lista los modelos instalados en Ollama (vacía si no responde)."""
        try:
            r = self.session.get(f"{self.url}/api/tags", timeout=3)
            r.raise_for_status()
            return [m["name"] for m in r.json().get("models", [])]
        except (requests.exceptions.RequestException, ValueError, KeyError):
            return []

    def elegir_modelo(self) -> str | None:
        """Elige el modelo: el pedido si existe; si no, uno de Qwen; si no, el primero."""
        if self._modelo_elegido:
            return self._modelo_elegido
        instalados = self.modelos_instalados()
        if not instalados:
            return None
        pedido = self.modelo_preferido
        if pedido:
            exacto = [m for m in instalados if m == pedido or m.split(":")[0] == pedido]
            if exacto:
                self._modelo_elegido = exacto[0]
                return self._modelo_elegido
        qwen = [m for m in instalados if "qwen" in m.lower()]
        self._modelo_elegido = (qwen or instalados)[0]
        return self._modelo_elegido

    def disponible(self, cache_segundos: float = 20.0) -> bool:
        """¿Hay un modelo listo? (con caché corta para no consultar en cada mensaje)."""
        ahora = time.monotonic()
        if ahora - self._ultimo_chequeo < cache_segundos:
            return self._ultimo_estado
        self._ultimo_chequeo = ahora
        self._ultimo_estado = self.elegir_modelo() is not None
        return self._ultimo_estado

    # --- Chat --------------------------------------------------------------------------------
    def chat(
        self,
        mensajes: list[dict],
        formato_json: bool = False,
        temperatura: float = 0.2,
        max_tokens: int = 300,
    ) -> str:
        """Envía mensajes al modelo y devuelve el texto de la respuesta.

        Raises:
            LLMNoDisponible: si Ollama no responde, no hay modelo o la respuesta es inválida.
        """
        modelo = self.elegir_modelo()
        if modelo is None:
            raise LLMNoDisponible("Ollama no responde o no hay modelos instalados (ollama list).")
        carga = {
            "model": modelo,
            "messages": mensajes,
            "stream": False,
            "options": {"temperature": temperatura, "num_predict": max_tokens},
        }
        if formato_json:
            carga["format"] = "json"
        if any(p in modelo.lower() for p in ("qwen3", "deepseek-r1")):
            carga["think"] = False  # evita el «razonamiento» largo en modelos que lo traen
        try:
            r = self.session.post(f"{self.url}/api/chat", json=carga, timeout=self.timeout)
            r.raise_for_status()
            texto = r.json()["message"]["content"]
        except (requests.exceptions.RequestException, ValueError, KeyError) as error:
            self._ultimo_estado = False
            raise LLMNoDisponible(f"Falló la consulta a Ollama: {error}") from error
        return re.sub(r"<think>.*?</think>", "", texto, flags=re.DOTALL).strip()

    def chat_json(self, mensajes: list[dict]) -> dict:
        """Como ``chat`` pero exige y parsea JSON; devuelve ``{}`` si no es válido."""
        texto = self.chat(mensajes, formato_json=True, temperatura=0.0, max_tokens=200)
        try:
            valor = json.loads(texto)
            return valor if isinstance(valor, dict) else {}
        except ValueError:
            return {}
