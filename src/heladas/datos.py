"""Datos del proyecto: generador sintético declarado, variable objetivo y partición.

IMPORTANTE (honestidad de datos): ``generar_sintetico`` crea datos ARTIFICIALES con
una física simplificada (heladas por enfriamiento radiativo: noches despejadas y
calmas, más frecuentes en la época seca y a mayor altitud). No son mediciones de
ninguna estación. Para datos reales use ``python -m heladas.descargar_datos``.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from heladas.config import (
    ARCHIVO_DATOS_SINTETICOS,
    SEMILLA,
    UMBRAL_HELADA_C,
    ZONAS,
)

COLUMNAS_BASE = ["fecha", "zona", "altitud_m", "temp_max", "temp_min", "nubosidad", "viento"]
OBJETIVO = "helada_manana"


def calcular_helada(temp_min: float) -> int:
    """Devuelve 1 si la temperatura mínima indica helada meteorológica, 0 en caso contrario.

    Args:
        temp_min: temperatura mínima del aire (°C).

    Returns:
        1 si ``temp_min <= 0 °C``; 0 en caso contrario.
    """
    return int(temp_min <= UMBRAL_HELADA_C)


def _ar1(rng: np.random.Generator, n: int, phi: float) -> np.ndarray:
    """Serie AR(1) de varianza unitaria (estado del tiempo con persistencia)."""
    sigma = np.sqrt(1.0 - phi**2)
    x = np.zeros(n)
    x[0] = rng.normal()
    ruido = rng.normal(0.0, sigma, n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + ruido[t]
    return x


def generar_sintetico(
    anios: float = 12, inicio: str = "2014-01-01", semilla: int = SEMILLA
) -> pd.DataFrame:
    """Genera un historial diario SINTÉTICO para las zonas del Valle del Mantaro.

    El modelo físico simplificado es: la claridad del cielo (variable latente con
    persistencia de varios días) enfría las noches; el efecto crece en la época seca
    (mayo a agosto) y cuando el viento es débil; a mayor altitud hace más frío.

    Args:
        anios: años de historial.
        inicio: fecha inicial (AAAA-MM-DD).
        semilla: semilla del generador (reproducibilidad).

    Returns:
        DataFrame con ``COLUMNAS_BASE``, una fila por zona y día.
    """
    rng = np.random.default_rng(semilla)
    fechas = pd.date_range(inicio, periods=int(round(anios * 365.25)), freq="D")
    n = len(fechas)
    doy = fechas.dayofyear.to_numpy()
    # 0 = pleno verano lluvioso (enero), 1 = pleno invierno seco (julio)
    seca = 0.5 - 0.5 * np.cos(2.0 * np.pi * (doy - 15) / 365.25)
    claridad_regional = _ar1(rng, n, 0.65)
    viento_regional = _ar1(rng, n, 0.5)
    altitud_ref = ZONAS["Huancayo"]

    bloques = []
    for zona, altitud in ZONAS.items():
        claridad = claridad_regional + rng.normal(0.0, 0.3, n)
        nubosidad = np.clip(72 - 42 * seca - 20 * claridad + rng.normal(0, 8, n), 0, 100)
        viento = np.clip(7 + 3 * seca + 2 * viento_regional - 1.2 * claridad + rng.normal(0, 1.2, n), 0.5, 35)
        enfriamiento = (nubosidad < 30).astype(float) * (viento < 7).astype(float)  # noche despejada y calma
        gradiente = 0.65 * (altitud - altitud_ref) / 100.0  # °C que se pierden por altitud
        temp_max = 17.5 + 2.5 * seca + 1.8 * claridad + rng.normal(0, 1.0, n) - gradiente
        temp_min = (
            6.0 - 6.2 * seca - 2.0 * claridad - 1.4 * enfriamiento + rng.normal(0, 1.1, n) - gradiente
        )
        temp_max = np.maximum(temp_max, temp_min + 2.0)  # coherencia física: máx > mín
        bloques.append(
            pd.DataFrame(
                {
                    "fecha": fechas,
                    "zona": zona,
                    "altitud_m": altitud,
                    "temp_max": temp_max.round(1),
                    "temp_min": temp_min.round(1),
                    "nubosidad": nubosidad.round(0),
                    "viento": viento.round(1),
                }
            )
        )
    return pd.concat(bloques, ignore_index=True)[COLUMNAS_BASE]


def validar_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Valida columnas, nulos y rangos físicos; devuelve el DataFrame sin filas inválidas.

    Raises:
        ValueError: si faltan columnas o quedan muy pocas filas.
    """
    faltan = [c for c in COLUMNAS_BASE if c not in df.columns]
    if faltan:
        raise ValueError(f"Faltan columnas en el dataset: {faltan}")
    limpio = df[COLUMNAS_BASE].dropna().copy()
    limpio["fecha"] = pd.to_datetime(limpio["fecha"])
    rangos = (
        limpio["temp_min"].between(-30, 30)
        & limpio["temp_max"].between(-30, 40)
        & (limpio["temp_max"] >= limpio["temp_min"])
        & limpio["nubosidad"].between(0, 100)
        & limpio["viento"].between(0, 150)
    )
    limpio = limpio[rangos]
    if len(limpio) < 30:
        raise ValueError("Muy pocas filas válidas (se necesitan al menos 30).")
    return limpio.reset_index(drop=True)


def agregar_objetivo(df: pd.DataFrame) -> pd.DataFrame:
    """Añade ``helada_manana``: 1 si la mínima del día SIGUIENTE (misma zona) es <= 0 °C.

    Solo se conservan las filas cuyo día siguiente existe y es consecutivo. La última
    fila de cada zona se descarta porque su objetivo no se conoce (evita fuga y nulos).
    """
    partes = []
    for _, grupo in df.sort_values(["zona", "fecha"]).groupby("zona"):
        grupo = grupo.copy()
        sig_min = grupo["temp_min"].shift(-1)
        sig_fecha = grupo["fecha"].shift(-1)
        consecutivo = (sig_fecha - grupo["fecha"]) == pd.Timedelta(days=1)
        grupo[OBJETIVO] = (sig_min <= UMBRAL_HELADA_C).astype(int)
        partes.append(grupo[consecutivo])
    return pd.concat(partes, ignore_index=True)


def particion_temporal(
    df: pd.DataFrame, frac_val: float = 0.15, frac_test: float = 0.15, hueco_dias: int = 1
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Parte el historial en entrenamiento/validación/prueba POR FECHA (sin mezclar el tiempo).

    Una partición aleatoria filtraría información: días vecinos son casi idénticos, así que
    el modelo «vería» el futuro. Aquí todo lo de validación y prueba es posterior al
    entrenamiento, con ``hueco_dias`` de separación porque el objetivo de un día depende
    del día siguiente.
    """
    fechas = np.sort(df["fecha"].unique())
    n = len(fechas)
    i_val = int(n * (1.0 - frac_val - frac_test))
    i_test = int(n * (1.0 - frac_test))
    corte_val = fechas[i_val]
    corte_test = fechas[i_test]
    hueco = np.timedelta64(hueco_dias, "D")
    entrenamiento = df[df["fecha"] < corte_val - hueco]
    validacion = df[(df["fecha"] >= corte_val) & (df["fecha"] < corte_test - hueco)]
    prueba = df[df["fecha"] >= corte_test]
    return entrenamiento.copy(), validacion.copy(), prueba.copy()


def main_sintetico() -> None:
    """Genera ``datos/heladas_sintetico.csv`` (datos artificiales declarados)."""
    parser = argparse.ArgumentParser(description="Genera el dataset sintético de heladas.")
    parser.add_argument("--anios", type=float, default=12)
    parser.add_argument("--salida", default=str(ARCHIVO_DATOS_SINTETICOS))
    args = parser.parse_args()
    df = generar_sintetico(anios=args.anios)
    df.to_csv(args.salida, index=False)
    con_objetivo = agregar_objetivo(df)
    tasa = con_objetivo[OBJETIVO].mean()
    print(f"Archivo creado: {args.salida}")
    print(f"Filas: {len(df)} | Rango: {df['fecha'].min().date()} a {df['fecha'].max().date()}")
    print(f"Proporción de noches con helada (objetivo): {tasa:.1%}")
    print("RECUERDA: son datos SINTÉTICOS de demostración, no mediciones reales.")


if __name__ == "__main__":
    main_sintetico()
