"""Sustitutos deterministas SOLO PARA PRUEBAS (no se usan en la demostración real).

``ModeloSimulado`` imita la interfaz de ``ClienteModelo`` con una fórmula logística simple,
para poder probar el chatbot sin TensorFlow ni la API. ``ModeloCaido`` simula la API apagada
(prueba del cable).
"""

from __future__ import annotations

import math

from heladas.cliente_modelo import ModeloNoDisponible
from heladas.predictor import nivel_de_riesgo


class ModeloSimulado:
    """Fórmula logística: más helada con mínima baja, cielo despejado y poco viento."""

    def __init__(self, umbral: float = 0.40, fuente: str = "sintetico") -> None:
        self.umbral = umbral
        self.fuente = fuente
        self.llamadas: list[dict] = []

    def predecir(self, zona, temp_max, temp_min, nubosidad, viento, mes) -> dict:
        self.llamadas.append(
            {"zona": zona, "temp_max": temp_max, "temp_min": temp_min,
             "nubosidad": nubosidad, "viento": viento, "mes": mes}
        )
        z = 1.2 - 0.9 * temp_min - 0.02 * nubosidad - 0.05 * viento
        probabilidad = round(1.0 / (1.0 + math.exp(-z)), 4)
        return {
            "probabilidad": probabilidad,
            "helada_probable": probabilidad >= self.umbral,
            "umbral": self.umbral,
            "nivel": nivel_de_riesgo(probabilidad, self.umbral),
            "fuente_datos": self.fuente,
            "version_modelo": "simulado",
        }

    def ficha(self) -> dict:
        return {
            "version": "simulado",
            "datos": {"fuente": self.fuente, "declaracion": "Modelo simulado para pruebas."},
            "umbral": {"valor": self.umbral},
            "metricas_prueba": {"mlp": {"recall": 0.88, "precision": 0.46, "fn": 77}},
        }

    def salud(self) -> bool:
        return True


class ModeloCaido:
    """Simula la API apagada: toda consulta falla (prueba del cable)."""

    def predecir(self, *args, **kwargs) -> dict:
        raise ModeloNoDisponible("API apagada (simulación de la prueba del cable)")

    def ficha(self):
        return None

    def salud(self) -> bool:
        return False
