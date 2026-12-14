import pytest

from heladas.usabilidad import COLUMNAS_CSV, puntaje_sus, resumir


def test_sus_maximo_y_minimo():
    mejor = [5, 1, 5, 1, 5, 1, 5, 1, 5, 1]
    peor = [1, 5, 1, 5, 1, 5, 1, 5, 1, 5]
    assert puntaje_sus(mejor) == 100.0 and puntaje_sus(peor) == 0.0


def test_sus_neutro_es_50():
    assert puntaje_sus([3] * 10) == 50.0


@pytest.mark.parametrize("malo", [[3] * 9, [3] * 11, [6] + [3] * 9, [0] + [3] * 9])
def test_sus_rechaza_respuestas_invalidas(malo):
    with pytest.raises(ValueError):
        puntaje_sus(malo)


def test_resumir_calcula_exito_tiempo_y_sus(tmp_path):
    filas = [",".join(COLUMNAS_CSV)]
    for i, (ok, t) in enumerate([(1, 60), (1, 90), (0, 200), (1, 75), (1, 80)], start=1):
        filas.append(f"P{i},{ok},{t}," + ",".join(["5", "1"] * 5) + ",ninguno")
    ruta = tmp_path / "pruebas.csv"
    ruta.write_text("\n".join(filas), encoding="utf-8")
    r = resumir(ruta)
    assert r["personas"] == 5 and r["cumple_minimo_5_personas"]
    assert r["tasa_exito"] == pytest.approx(0.8) and r["tiempo_mediano_s"] == 80
    assert r["sus_promedio"] == 100.0
