import numpy as np
import pandas as pd
import pytest

from heladas.caracteristicas import features_desde_dataframe, matriz_features
from heladas.config import FEATURES
from heladas.datos import (
    OBJETIVO,
    agregar_objetivo,
    calcular_helada,
    generar_sintetico,
    particion_temporal,
    validar_dataset,
)


# --- Variable objetivo (misma idea que calcular_dia_lluvioso del Lab 04) -------------
def test_minima_bajo_cero_es_helada():
    assert calcular_helada(-2.5) == 1


def test_minima_exactamente_cero_es_helada():
    # Caso borde: la definición es temp_min <= 0 °C
    assert calcular_helada(0.0) == 1


def test_minima_positiva_no_es_helada():
    assert calcular_helada(3.2) == 0


# --- Generador sintético ----------------------------------------------------------------
def test_sintetico_es_reproducible_con_la_misma_semilla():
    a = generar_sintetico(anios=1, semilla=1)
    b = generar_sintetico(anios=1, semilla=1)
    pd.testing.assert_frame_equal(a, b)


def test_sintetico_cumple_rangos_fisicos(df_pequeno):
    assert (df_pequeno["temp_max"] > df_pequeno["temp_min"]).all()
    assert df_pequeno["nubosidad"].between(0, 100).all()
    assert (df_pequeno["viento"] >= 0).all()
    assert df_pequeno["zona"].nunique() == 4


def test_sintetico_tiene_mas_heladas_en_junio_que_en_enero(df_pequeno):
    d = agregar_objetivo(df_pequeno)
    por_mes = d.groupby(d["fecha"].dt.month)[OBJETIVO].mean()
    assert por_mes[6] > por_mes[1] + 0.3


# --- Objetivo sin fuga ----------------------------------------------------------------------
def _mini(minimas, zona="Huancayo", inicio="2020-06-01"):
    n = len(minimas)
    return pd.DataFrame(
        {
            "fecha": pd.date_range(inicio, periods=n),
            "zona": zona,
            "altitud_m": 3259,
            "temp_max": [m + 15 for m in minimas],
            "temp_min": minimas,
            "nubosidad": 20.0,
            "viento": 5.0,
        }
    )


def test_objetivo_usa_la_minima_del_dia_siguiente():
    d = agregar_objetivo(_mini([5.0, -1.0, 4.0, 3.0]))
    # fila del día 1 -> mañana -1 (helada); día 2 -> mañana 4; día 3 -> mañana 3
    assert d[OBJETIVO].tolist() == [1, 0, 0]


def test_objetivo_descarta_ultimo_dia_de_cada_zona():
    d = pd.concat([_mini([1.0, 2.0, 3.0], "Huancayo"), _mini([1.0, 2.0, 3.0], "Jauja")])
    assert len(agregar_objetivo(d)) == 4


def test_objetivo_no_mezcla_dias_no_consecutivos():
    base = _mini([5.0, 5.0, 5.0, 5.0])
    base = base.drop(index=1)  # falta un día: el salto no debe usarse como «mañana»
    d = agregar_objetivo(base)
    # quedan los días 1, 3 y 4 de junio: solo el 3 tiene un «mañana» consecutivo (el 4)
    assert d["fecha"].dt.day.tolist() == [3]


# --- Partición temporal --------------------------------------------------------------------------
def test_particion_es_cronologica_y_sin_solapamiento(df_pequeno):
    d = agregar_objetivo(df_pequeno)
    tr, va, te = particion_temporal(d)
    assert tr["fecha"].max() < va["fecha"].min() < va["fecha"].max() < te["fecha"].min()
    assert len(tr) + len(va) + len(te) <= len(d)
    assert len(tr) > len(va) and len(tr) > len(te)


def test_particion_deja_hueco_entre_entrenamiento_y_validacion(df_pequeno):
    d = agregar_objetivo(df_pequeno)
    tr, va, _ = particion_temporal(d, hueco_dias=1)
    assert (va["fecha"].min() - tr["fecha"].max()).days >= 2


# --- Validación ------------------------------------------------------------------------------------
def test_validar_rechaza_columnas_faltantes():
    with pytest.raises(ValueError, match="Faltan columnas"):
        validar_dataset(pd.DataFrame({"fecha": ["2020-01-01"]}))


def test_validar_elimina_filas_fisicamente_imposibles(df_pequeno):
    sucio = df_pequeno.copy()
    sucio.loc[0, "nubosidad"] = 250
    sucio.loc[1, "temp_min"] = np.nan
    limpio = validar_dataset(sucio)
    assert len(limpio) == len(df_pequeno) - 2


def test_validar_rechaza_datasets_muy_pequenos():
    with pytest.raises(ValueError, match="Muy pocas filas"):
        validar_dataset(_mini([1.0, 2.0, 3.0]))


# --- Características compartidas -------------------------------------------------------------------
def test_features_tienen_el_orden_y_la_forma_de_config():
    x = matriz_features(18.0, 2.0, 30.0, 5.0, 3259, 6)
    assert x.shape == (1, len(FEATURES))
    assert x[0, FEATURES.index("amplitud")] == pytest.approx(16.0)


def test_mes_es_ciclico_diciembre_cerca_de_enero():
    dic = matriz_features(18, 2, 30, 5, 3259, 12)[0, -2:]
    ene = matriz_features(18, 2, 30, 5, 3259, 1)[0, -2:]
    jun = matriz_features(18, 2, 30, 5, 3259, 6)[0, -2:]
    assert np.linalg.norm(dic - ene) < np.linalg.norm(jun - ene)


def test_features_desde_dataframe_coincide_con_la_funcion_escalar(df_pequeno):
    fila = df_pequeno.iloc[0]
    desde_df = features_desde_dataframe(df_pequeno.iloc[[0]])
    directo = matriz_features(
        fila["temp_max"], fila["temp_min"], fila["nubosidad"], fila["viento"], fila["altitud_m"], fila["fecha"].month
    )
    np.testing.assert_allclose(desde_df, directo, rtol=1e-6)
