import pytest
from fastapi.testclient import TestClient

from heladas.api import crear_app
from heladas.predictor import Predictor

VALIDO = {"zona": "Huancayo", "temp_max": 18, "temp_min": -1, "nubosidad": 10, "viento": 3, "mes": 6}


@pytest.fixture(scope="module")
def cliente(predictor):
    with TestClient(crear_app(predictor)) as c:
        yield c


def test_salud_ok_con_modelo(cliente):
    r = cliente.get("/salud")
    assert r.status_code == 200 and r.json()["estado"] == "ok"


def test_predecir_devuelve_el_contrato_esperado(cliente):
    r = cliente.post("/predecir", json=VALIDO)
    assert r.status_code == 200
    cuerpo = r.json()
    assert set(cuerpo) == {"probabilidad", "helada_probable", "umbral", "nivel", "fuente_datos", "version_modelo"}


def test_ficha_expone_metricas_y_limitaciones(cliente):
    r = cliente.get("/ficha")
    assert r.status_code == 200 and "limitaciones" in r.json()


@pytest.mark.parametrize(
    "cambio",
    [
        {"temp_min": 25, "temp_max": 10},  # mínima mayor que máxima
        {"nubosidad": 150},
        {"mes": 13},
        {"viento": -3},
        {"zona": "Lima"},
        {"temp_min": -80},
    ],
)
def test_entradas_invalidas_se_rechazan_con_422(cliente, cambio):
    assert cliente.post("/predecir", json={**VALIDO, **cambio}).status_code == 422


def test_faltan_campos_da_422(cliente):
    assert cliente.post("/predecir", json={"zona": "Huancayo"}).status_code == 422


def test_sin_modelo_la_api_avisa_en_vez_de_inventar(tmp_path):
    with TestClient(crear_app(Predictor(tmp_path))) as c:
        assert c.get("/salud").json()["estado"] == "sin_modelo"
        assert c.post("/predecir", json=VALIDO).status_code == 503
