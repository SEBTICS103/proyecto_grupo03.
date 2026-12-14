"""Construcción de las características de la red.

Una sola función se usa tanto al entrenar como al predecir. Así se evita el
«desfase entre entrenamiento y servicio» (train/serve skew), un error clásico
cuando el escalado o las columnas se calculan distinto en cada lado.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from heladas.config import FEATURES


def matriz_features(temp_max, temp_min, nubosidad, viento, altitud_m, mes) -> np.ndarray:
    """Devuelve la matriz (n, 8) de características en el orden de ``config.FEATURES``.

    Args:
        temp_max: temperatura máxima del día (°C). Escalar o arreglo.
        temp_min: temperatura mínima del día (°C).
        nubosidad: cielo cubierto (0 a 100 %).
        viento: velocidad media del viento (km/h).
        altitud_m: altitud de la zona (m s. n. m.).
        mes: mes del año (1 a 12). Se codifica de forma cíclica (seno/coseno)
            para que diciembre y enero queden «cerca».

    Returns:
        Arreglo float32 de forma (n, 8).
    """
    tmax = np.atleast_1d(np.asarray(temp_max, dtype=float))
    tmin = np.atleast_1d(np.asarray(temp_min, dtype=float))
    nub = np.atleast_1d(np.asarray(nubosidad, dtype=float))
    vie = np.atleast_1d(np.asarray(viento, dtype=float))
    alt = np.atleast_1d(np.asarray(altitud_m, dtype=float))
    mes_arr = np.atleast_1d(np.asarray(mes, dtype=float))
    angulo = 2.0 * np.pi * (mes_arr - 1.0) / 12.0
    columnas = [tmax, tmin, tmax - tmin, nub, vie, alt, np.sin(angulo), np.cos(angulo)]
    return np.column_stack(columnas).astype(np.float32)


def features_desde_dataframe(df: pd.DataFrame) -> np.ndarray:
    """Construye la matriz de características desde un DataFrame con fecha y variables."""
    meses = pd.to_datetime(df["fecha"]).dt.month.to_numpy()
    matriz = matriz_features(
        df["temp_max"].to_numpy(),
        df["temp_min"].to_numpy(),
        df["nubosidad"].to_numpy(),
        df["viento"].to_numpy(),
        df["altitud_m"].to_numpy(),
        meses,
    )
    assert matriz.shape[1] == len(FEATURES)
    return matriz
