"""La descarga real necesita internet; aquí se prueba el procesamiento con una respuesta simulada."""

import datetime as dt

import pandas as pd
import pytest

from heladas.datos import COLUMNAS_BASE
from heladas.descargar_datos import agregar_diario, descargar_zona


def _respuesta(dias=2):
    fechas = [f"2023-06-{d:02d}" for d in range(1, dias + 1)]
    horas = [f"{f}T{h:02d}:00" for f in fechas for h in range(24)]
    return {
        "daily": {"time": fechas, "temperature_2m_max": [18.0] * dias, "temperature_2m_min": [-1.5, 2.0][:dias]},
        "hourly": {"time": horas, "cloud_cover": [20] * (24 * dias), "wind_speed_10m": [6.0] * (24 * dias)},
    }


def test_agregar_diario_produce_las_columnas_del_dataset():
    df = agregar_diario(_respuesta(), "Jauja")
    assert list(df.columns) == COLUMNAS_BASE
    assert len(df) == 2 and df["altitud_m"].iloc[0] == 3390
    assert df["nubosidad"].iloc[0] == pytest.approx(20.0) and df["viento"].iloc[0] == pytest.approx(6.0)
    assert df["temp_min"].tolist() == [-1.5, 2.0]


class SesionFalsa:
    def __init__(self):
        self.llamadas = []

    def get(self, url, params=None, timeout=None):
        self.llamadas.append(params)
        sesion = self

        class R:
            def raise_for_status(self):
                pass

            def json(self):
                return _respuesta()

        return R()


def test_descargar_zona_pide_un_anio_por_llamada():
    sesion = SesionFalsa()
    df = descargar_zona("Huancayo", dt.date(2022, 12, 1), dt.date(2023, 1, 31), session=sesion, pausa=0)
    assert len(sesion.llamadas) == 2  # 2022 y 2023
    assert sesion.llamadas[0]["start_date"] == "2022-12-01" and sesion.llamadas[1]["end_date"] == "2023-01-31"
    assert isinstance(df, pd.DataFrame) and set(df["zona"]) == {"Huancayo"}
