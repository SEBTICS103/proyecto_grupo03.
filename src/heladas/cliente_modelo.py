"""Cliente de la API del modelo (el «cable» entre chatbot y red neuronal).

Si la API no responde, lanza ``ModeloNoDisponible``. El chatbot NUNCA debe inventar una
predicción cuando esto ocurre: debe avisar y ofrecer una alternativa.
"""

from __future__ import annotations

import requests

from heladas.config import API_URL


class ModeloNoDisponible(RuntimeError):
    """La API del modelo no responde o devolvió un error de servidor."""


class ClienteModelo:
    """Consulta ``/predecir``, ``/ficha`` y ``/salud`` de la API."""

    def __init__(self, base_url: str = API_URL, timeout: float = 8.0, session=None) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = session or requests

    def _pedir(self, metodo: str, ruta: str, **kwargs):
        try:
            respuesta = getattr(self.session, metodo)(
                f"{self.base_url}{ruta}", timeout=self.timeout, **kwargs
            )
        except Exception as error:  # noqa: BLE001 - cualquier fallo de red = no disponible
            raise ModeloNoDisponible(f"No se pudo contactar a la API del modelo: {error}") from error
        if respuesta.status_code >= 500:
            raise ModeloNoDisponible(f"La API respondió con error {respuesta.status_code}")
        return respuesta

    def predecir(
        self, zona: str, temp_max: float, temp_min: float, nubosidad: float, viento: float, mes: int
    ) -> dict:
        """Pide una predicción. Devuelve el JSON de la API."""
        cuerpo = {
            "zona": zona,
            "temp_max": temp_max,
            "temp_min": temp_min,
            "nubosidad": nubosidad,
            "viento": viento,
            "mes": mes,
        }
        respuesta = self._pedir("post", "/predecir", json=cuerpo)
        if respuesta.status_code != 200:
            raise ValueError(f"La API rechazó los datos ({respuesta.status_code}): {respuesta.text[:200]}")
        return respuesta.json()

    def ficha(self) -> dict | None:
        """Ficha del modelo, o ``None`` si no se puede obtener."""
        try:
            respuesta = self._pedir("get", "/ficha")
            return respuesta.json() if respuesta.status_code == 200 else None
        except ModeloNoDisponible:
            return None

    def salud(self) -> bool:
        """¿La API está arriba y con el modelo cargado?"""
        try:
            return self._pedir("get", "/salud").json().get("estado") == "ok"
        except (ModeloNoDisponible, ValueError):
            return False
