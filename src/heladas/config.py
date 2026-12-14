"""Configuración central: rutas, constantes del problema y parámetros de servicios.

Todo lo que pueda cambiar según la computadora (URL de la API, modelo de Ollama)
se lee de variables de entorno, nunca se escribe en el código (higiene del proyecto).
"""

from __future__ import annotations

import os
from pathlib import Path

# --- Rutas -------------------------------------------------------------------
RAIZ = Path(os.environ.get("HELADAS_RAIZ", Path(__file__).resolve().parents[2]))
DIR_DATOS = RAIZ / "datos"
DIR_MODELOS = Path(os.environ.get("HELADAS_MODELOS_DIR", RAIZ / "modelos"))
DIR_DOCS = RAIZ / "docs"
DIR_EVIDENCIAS = RAIZ / "evidencias"

ARCHIVO_DATOS_SINTETICOS = DIR_DATOS / "heladas_sintetico.csv"
ARCHIVO_DATOS_REALES = DIR_DATOS / "heladas_real_openmeteo.csv"
ARCHIVO_CONOCIMIENTO = DIR_DATOS / "conocimiento.json"
ARCHIVO_CULTIVOS = DIR_DATOS / "cultivos.json"
ARCHIVO_CASOS_CHATBOT = DIR_DATOS / "casos_prueba_chatbot.json"

# --- Definición del problema ---------------------------------------------------
# Helada meteorológica: temperatura mínima del aire <= 0 °C (SENAMHI-FAO, 2010).
UMBRAL_HELADA_C = 0.0
SEMILLA = 42

# Zonas del Valle del Mantaro con altitud aproximada (m s. n. m.) y coordenadas.
ZONAS: dict[str, int] = {
    "Huancayo": 3259,
    "Jauja": 3390,
    "Concepción": 3283,
    "Chupaca": 3263,
}
COORDENADAS: dict[str, tuple[float, float]] = {
    "Huancayo": (-12.07, -75.21),
    "Jauja": (-11.78, -75.50),
    "Concepción": (-11.92, -75.31),
    "Chupaca": (-12.06, -75.29),
}

# Características que recibe la red (el orden importa y se guarda en la ficha).
FEATURES = [
    "temp_max",
    "temp_min",
    "amplitud",
    "nubosidad",
    "viento",
    "altitud_m",
    "mes_sen",
    "mes_cos",
]

# Traducción de lo que dice el agricultor a las variables numéricas del modelo.
CIELO_A_NUBOSIDAD = {"despejado": 10.0, "parcial": 50.0, "nublado": 90.0}  # % de cielo cubierto
VIENTO_A_KMH = {"calmo": 3.0, "suave": 8.0, "fuerte": 18.0}  # km/h (promedio diario)

# --- Servicios -----------------------------------------------------------------
API_URL = os.environ.get("HELADAS_API_URL", "http://127.0.0.1:8000")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
# Si no se define OLLAMA_MODEL, se detecta automáticamente un modelo instalado (prefiere qwen).
OLLAMA_MODELO = os.environ.get("OLLAMA_MODEL") or None

# Persona de contacto para la derivación (CONFIGURAR con el contacto real antes de la defensa).
CONTACTO_HUMANO = os.environ.get(
    "HELADAS_CONTACTO",
    "el técnico de tu agencia agraria o municipalidad (configura el contacto real en HELADAS_CONTACTO)",
)
SENAMHI_WEB = "www.senamhi.gob.pe"
