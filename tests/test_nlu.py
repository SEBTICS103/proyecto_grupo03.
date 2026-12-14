import pytest

from heladas.conocimiento import cargar_cultivos
from heladas.nlu import Interprete


@pytest.fixture(scope="module")
def nlu():
    return Interprete(cargar_cultivos())


@pytest.mark.parametrize(
    "texto,esperando,esperado",
    [
        ("En Jauja, papa en floración, mínima 3 y máxima 18", None,
         {"zona": "Jauja", "cultivo": "papa", "etapa": "floracion", "temp_min": 3.0, "temp_max": 18.0}),
        ("la mínima fue -2 y la máxima 17.5", None, {"temp_min": -2.0, "temp_max": 17.5}),
        ("2", "temp_min", {"temp_min": 2.0}),
        ("menos 1", "temp_min", {"temp_min": -1.0}),
        ("−3", "temp_min", {"temp_min": -3.0}),
        ("2 y 17", "temp_min", {"temp_min": 2.0, "temp_max": 17.0}),
        ("el cielo está despejado y no hay viento", None, {"cielo": "despejado", "viento": "calmo"}),
        ("está medio nublado", None, {"cielo": "parcial"}),
        ("no está nublado", None, {"cielo": "despejado"}),
        ("hay un poco de viento", None, {"viento": "suave"}),
        ("fuerte", "viento", {"viento": "fuerte"}),
        ("Chupaca, haba, recién sembré", None, {"zona": "Chupaca", "cultivo": "haba", "etapa": "emergencia"}),
        ("choclo", None, {"cultivo": "maiz"}),
        ("12 km/h", None, {"viento": "suave"}),
        ("hola buenas", None, {}),
    ],
)
def test_extraer_datos(nlu, texto, esperando, esperado):
    assert nlu.extraer_datos(texto, esperando) == esperado


def test_un_numero_suelto_se_ignora_si_no_se_pregunto_por_temperatura(nlu):
    assert nlu.extraer_datos("2", None) == {}


@pytest.mark.parametrize(
    "texto,intent",
    [
        ("hola", "saludar"),
        ("quiero hablar con una persona", "solicitar_persona"),
        ("necesito un técnico", "solicitar_persona"),
        ("persona", "solicitar_persona"),
        ("adiós", "despedirse"),
        ("gracias", "agradecer"),
        ("no sé", "no_se"),
        ("sí", "afirmar"),
        ("claro", "afirmar"),
        ("no", "negar"),
        ("¿por qué?", "explicar"),
        ("¿qué hago?", "acciones"),
        ("¿y si está nublado?", "simular"),
        ("¿y con viento fuerte?", "simular"),
        ("¿qué tan confiable eres?", "modelo"),
        ("empezar de nuevo", "iniciar"),
        ("¿va a helar esta noche?", "iniciar"),
        ("ayuda", "ayuda"),
        ("me da frío", None),
    ],
)
def test_detectar_intent(nlu, texto, intent):
    assert nlu.detectar_intent(texto) == intent


def test_llm_con_salida_invalida_se_descarta_por_validacion(nlu):
    class LLMFalso:
        def chat_json(self, mensajes):
            return {"intent": "iniciar", "zona": "Lima", "cultivo": "oro", "temp_min": 999, "cielo": "tormenta", "viento": "fuerte"}

    intent, datos = nlu.interpretar_con_llm("algo", LLMFalso())
    assert intent == "iniciar"
    assert datos == {"viento": "fuerte"}  # lo demás no era un valor permitido


def test_llm_caido_no_rompe_el_interprete(nlu):
    class LLMRoto:
        def chat_json(self, mensajes):
            raise RuntimeError("sin red")

    assert nlu.interpretar_con_llm("algo", LLMRoto()) == (None, {})
