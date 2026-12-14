"""Carga del modelo guardado y predicción de una observación.

El predictor usa la MISMA función de características y el MISMO escalador del
entrenamiento, y toma el umbral desde la ficha (no está escrito en el código).
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib

from heladas.caracteristicas import matriz_features
from heladas.config import DIR_MODELOS, ZONAS
from heladas.entrenar import NOMBRE_ESCALADOR, NOMBRE_FICHA, NOMBRE_MODELO


class ModeloNoCargado(RuntimeError):
    """No se pudo cargar el modelo (falta entrenarlo o es incompatible)."""


def nivel_de_riesgo(probabilidad: float, umbral: float) -> str:
    """Traduce la probabilidad a un nivel comprensible.

    - ``alerta``: probabilidad >= umbral de decisión del modelo.
    - ``vigilancia``: entre la mitad del umbral y el umbral.
    - ``bajo``: menos de la mitad del umbral (no es garantía de que no habrá helada).
    """
    if probabilidad >= umbral:
        return "alerta"
    if probabilidad >= umbral / 2.0:
        return "vigilancia"
    return "bajo"


class Predictor:
    """Envuelve modelo + escalador + ficha. La carga es perezosa (al primer uso)."""

    def __init__(self, dir_modelos: Path | str | None = None) -> None:
        self.dir_modelos = Path(dir_modelos) if dir_modelos else DIR_MODELOS
        self._modelo = None
        self._escalador = None
        self._ficha: dict | None = None

    def cargar(self) -> None:
        """Carga los artefactos; lanza ``ModeloNoCargado`` con un mensaje claro si falla."""
        if self._modelo is not None:
            return
        rutas = [self.dir_modelos / n for n in (NOMBRE_MODELO, NOMBRE_ESCALADOR, NOMBRE_FICHA)]
        faltan = [r.name for r in rutas if not r.exists()]
        if faltan:
            raise ModeloNoCargado(
                f"Faltan {faltan} en {self.dir_modelos}. Ejecute: python -m heladas.entrenar"
            )
        try:
            from tensorflow import keras

            self._ficha = json.loads(rutas[2].read_text(encoding="utf-8"))
            self._escalador = joblib.load(rutas[1])
            self._modelo = keras.models.load_model(rutas[0])
        except Exception as error:  # noqa: BLE001 - se re-lanza con contexto
            self._modelo = None
            raise ModeloNoCargado(
                f"No se pudo cargar el modelo ({error}). Vuelva a entrenarlo: python -m heladas.entrenar"
            ) from error

    @property
    def ficha(self) -> dict:
        """Ficha del modelo (carga los artefactos si hace falta)."""
        self.cargar()
        assert self._ficha is not None
        return self._ficha

    def zonas(self) -> dict[str, int]:
        """Zonas y altitudes con las que se entrenó el modelo."""
        try:
            return dict(self.ficha.get("zonas", ZONAS))
        except ModeloNoCargado:
            return dict(ZONAS)

    def predecir(
        self, zona: str, temp_max: float, temp_min: float, nubosidad: float, viento: float, mes: int
    ) -> dict:
        """Predice la probabilidad de helada para la próxima noche.

        Returns:
            Diccionario con ``probabilidad``, ``helada_probable``, ``umbral``, ``nivel``,
            ``fuente_datos`` y ``version_modelo``.

        Raises:
            ValueError: zona desconocida.
            ModeloNoCargado: faltan los artefactos del modelo.
        """
        self.cargar()
        zonas = self.zonas()
        if zona not in zonas:
            raise ValueError(f"Zona desconocida: {zona!r}. Zonas válidas: {sorted(zonas)}")
        x = matriz_features(temp_max, temp_min, nubosidad, viento, zonas[zona], mes)
        z = self._escalador.transform(x)
        probabilidad = float(self._modelo(z, training=False).numpy().ravel()[0])
        umbral = float(self.ficha["umbral"]["valor"])
        return {
            "probabilidad": round(probabilidad, 4),
            "helada_probable": bool(probabilidad >= umbral),
            "umbral": umbral,
            "nivel": nivel_de_riesgo(probabilidad, umbral),
            "fuente_datos": self.ficha["datos"]["fuente"],
            "version_modelo": self.ficha["version"],
        }
