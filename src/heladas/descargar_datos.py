"""Descarga el historial REAL (reanálisis ERA5 vía Open-Meteo) de las zonas del Valle del Mantaro.

Uso (requiere internet; la API no necesita clave):
    python -m heladas.descargar_datos --anios 10

Genera ``datos/heladas_real_openmeteo.csv`` con las mismas columnas que el dataset sintético,
así que luego basta ejecutar ``python -m heladas.entrenar`` (usa el real si existe).

Limitación que debe declararse en el informe: es un REANÁLISIS en una grilla de varios
kilómetros, no una estación meteorológica. Tiende a suavizar las mínimas extremas del fondo
de valle, así que puede subestimar la frecuencia de heladas reales.
"""

from __future__ import annotations

import argparse
import datetime as dt
import time

import pandas as pd
import requests

from heladas.config import ARCHIVO_DATOS_REALES, COORDENADAS, ZONAS
from heladas.datos import COLUMNAS_BASE

URL_HISTORICO = "https://archive-api.open-meteo.com/v1/archive"
DIAS_REZAGO = 7  # el archivo histórico tiene algunos días de retraso (Lab 04)


def agregar_diario(respuesta: dict, zona: str) -> pd.DataFrame:
    """Convierte la respuesta JSON de Open-Meteo en filas diarias de ``COLUMNAS_BASE``.

    Las temperaturas vienen en bloque diario; nubosidad (%) y viento (km/h) vienen por hora
    y se promedian por día.
    """
    diario = pd.DataFrame(
        {
            "fecha": pd.to_datetime(respuesta["daily"]["time"]),
            "temp_max": respuesta["daily"]["temperature_2m_max"],
            "temp_min": respuesta["daily"]["temperature_2m_min"],
        }
    )
    horario = pd.DataFrame(
        {
            "momento": pd.to_datetime(respuesta["hourly"]["time"]),
            "nubosidad": respuesta["hourly"]["cloud_cover"],
            "viento": respuesta["hourly"]["wind_speed_10m"],
        }
    )
    horario["fecha"] = horario["momento"].dt.normalize()
    medias = horario.groupby("fecha")[["nubosidad", "viento"]].mean().round(1).reset_index()
    resultado = diario.merge(medias, on="fecha", how="left")
    resultado["zona"] = zona
    resultado["altitud_m"] = ZONAS[zona]
    return resultado[COLUMNAS_BASE]


def descargar_zona(zona: str, inicio: dt.date, fin: dt.date, session=None, pausa: float = 1.0) -> pd.DataFrame:
    """Descarga una zona año por año (evita respuestas enormes) con reintentos simples."""
    sesion = session or requests
    latitud, longitud = COORDENADAS[zona]
    partes = []
    anio = inicio.year
    while anio <= fin.year:
        desde = max(inicio, dt.date(anio, 1, 1))
        hasta = min(fin, dt.date(anio, 12, 31))
        parametros = {
            "latitude": latitud,
            "longitude": longitud,
            "start_date": desde.isoformat(),
            "end_date": hasta.isoformat(),
            "daily": "temperature_2m_max,temperature_2m_min",
            "hourly": "cloud_cover,wind_speed_10m",
            "timezone": "America/Lima",
        }
        for intento in range(1, 4):
            try:
                r = sesion.get(URL_HISTORICO, params=parametros, timeout=60)
                r.raise_for_status()
                partes.append(agregar_diario(r.json(), zona))
                break
            except (requests.exceptions.RequestException, KeyError, ValueError) as error:
                if intento == 3:
                    raise SystemExit(f"No se pudo descargar {zona} {anio}: {error}") from error
                time.sleep(2 * intento)
        print(f"  {zona} {anio}: ok")
        time.sleep(pausa)
        anio += 1
    return pd.concat(partes, ignore_index=True)


def main() -> None:
    """Línea de comandos de descarga."""
    parser = argparse.ArgumentParser(description="Descarga datos reales de Open-Meteo.")
    parser.add_argument("--anios", type=int, default=10)
    parser.add_argument("--salida", default=str(ARCHIVO_DATOS_REALES))
    args = parser.parse_args()
    fin = dt.date.today() - dt.timedelta(days=DIAS_REZAGO)
    inicio = fin - dt.timedelta(days=365 * args.anios)
    print(f"Descargando {inicio} a {fin} para {list(ZONAS)} ...")
    df = pd.concat([descargar_zona(z, inicio, fin) for z in ZONAS], ignore_index=True)
    df.to_csv(args.salida, index=False)
    print(f"\nArchivo creado: {args.salida} ({len(df)} filas)")
    print("Ahora ejecuta: python -m heladas.entrenar   (usará estos datos reales)")


if __name__ == "__main__":
    main()
