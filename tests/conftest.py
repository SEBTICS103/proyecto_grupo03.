"""Fixtures compartidas. El modelo de prueba se entrena UNA vez en una carpeta temporal,
así las pruebas no dependen de los archivos de modelos/ ni se rompen si cambian."""

import datetime as dt
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import pytest

from heladas.datos import generar_sintetico


@pytest.fixture(scope="session")
def df_pequeno():
    """4 años de datos sintéticos: suficiente para probar rápido."""
    return generar_sintetico(anios=4, inicio="2014-01-01", semilla=7)


@pytest.fixture(scope="session")
def modelo_entrenado(tmp_path_factory, df_pequeno):
    """Entrena un MLP pequeño en una carpeta temporal y devuelve (carpeta, ficha)."""
    from heladas.entrenar import entrenar

    carpeta = tmp_path_factory.mktemp("modelos")
    ficha = entrenar(df_pequeno, dir_modelos=carpeta, dir_docs=None, epocas=25, semilla=7)
    return carpeta, ficha


@pytest.fixture(scope="session")
def predictor(modelo_entrenado):
    from heladas.predictor import Predictor

    return Predictor(modelo_entrenado[0])


@pytest.fixture()
def hoy_fijo():
    """Fecha fija (junio) para que los mensajes del chatbot sean reproducibles."""
    return lambda: dt.date(2026, 6, 15)
