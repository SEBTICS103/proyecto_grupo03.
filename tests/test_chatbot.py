import pytest

from heladas.chatbot import Chatbot, Sesion
from heladas.simulacion import ModeloCaido, ModeloSimulado

DATOS_COMPLETOS = "Huancayo, papa, crecimiento, mínima -1, máxima 17, despejado, calmo"


@pytest.fixture()
def modelo():
    return ModeloSimulado()


@pytest.fixture()
def bot(modelo, hoy_fijo):
    return Chatbot(modelo, hoy=hoy_fijo, contacto="el técnico de la agencia")


def conversar(bot, mensajes, sesion=None):
    sesion = sesion or Sesion()
    return sesion, [bot.responder(sesion, m) for m in mensajes]


# --- Las 5 reglas de diseño -----------------------------------------------------------------
def test_se_presenta_como_bot_y_ofrece_salida_a_una_persona(bot):
    saludo = bot.saludo().lower()
    assert "asistente virtual" in saludo and "no una persona" in saludo
    assert "persona" in saludo


def test_hace_una_sola_pregunta_a_la_vez(bot):
    _, respuestas = conversar(bot, ["empezar", "Jauja", "papa", "floración", "2", "17", "despejado"])
    for r in respuestas:
        assert r.count("?") == 1, r


def test_confirma_antes_de_consultar_al_modelo(bot, modelo):
    s, r = conversar(bot, ["¿va a helar? " + DATOS_COMPLETOS])
    assert "¿Es correcto?" in r[-1]
    assert modelo.llamadas == []  # todavía no se consultó
    bot.responder(s, "sí")
    assert len(modelo.llamadas) == 1


def test_la_derivacion_a_una_persona_funciona_en_cualquier_estado(bot):
    for previo in ([], ["empezar"], ["empezar", "Jauja"], ["¿va a helar? " + DATOS_COMPLETOS]):
        s, _ = conversar(bot, previo)
        r = bot.responder(s, "quiero hablar con una persona")
        assert "el técnico de la agencia" in r and "SENAMHI" in r


# --- Traducción de lo que dice el agricultor a lo que recibe el modelo ----------------------
def test_las_categorias_se_traducen_a_las_variables_del_modelo(bot, modelo):
    conversar(bot, ["¿va a helar? " + DATOS_COMPLETOS, "sí"])
    llamada = modelo.llamadas[0]
    assert llamada == {"zona": "Huancayo", "temp_max": 17.0, "temp_min": -1.0,
                       "nubosidad": 10.0, "viento": 3.0, "mes": 6}


def test_el_mes_sale_de_la_fecha_y_no_se_pregunta(bot):
    s, r = conversar(bot, ["empezar", "Jauja", "papa", "floración", "2", "17", "despejado", "calmo"])
    assert "Mes: junio" in r[-1]


# --- Resultado anclado a la API ---------------------------------------------------------------
def test_el_porcentaje_mostrado_es_el_que_devolvio_el_modelo(bot, modelo):
    s, r = conversar(bot, ["¿va a helar? " + DATOS_COMPLETOS, "sí"])
    p = round(modelo.predecir("Huancayo", 17, -1, 10, 3, 6)["probabilidad"] * 100)
    assert f"**{p} %**" in r[-1]


def test_declara_que_los_datos_son_sinteticos(bot):
    _, r = conversar(bot, ["¿va a helar? " + DATOS_COMPLETOS, "sí"])
    assert "sintéticos" in r[-1]


def test_no_inventa_el_umbral_de_dano_si_no_esta_en_el_catalogo(bot):
    _, r = conversar(bot, ["¿va a helar? " + DATOS_COMPLETOS, "sí"])
    assert "No tengo registrado el umbral de daño" in r[-1]


def test_usa_el_umbral_de_dano_si_el_grupo_lo_completo(modelo, hoy_fijo):
    from heladas.conocimiento import cargar_cultivos

    catalogo = cargar_cultivos()
    catalogo["cultivos"]["papa"]["temp_critica_c"]["crecimiento"] = -2.0
    bot = Chatbot(modelo, catalogo=catalogo, hoy=hoy_fijo)
    _, r = conversar(bot, ["¿va a helar? " + DATOS_COMPLETOS, "sí"])
    assert "daño desde -2 °C" in r[-1]


# --- Seguimiento ---------------------------------------------------------------------------------
def test_simular_no_cambia_los_datos_reales(bot):
    s, _ = conversar(bot, ["¿va a helar? " + DATOS_COMPLETOS, "sí", "¿y si está nublado?"])
    assert s.datos["cielo"] == "despejado"
    assert s.resultado["probabilidad"] > 0.5  # sigue siendo el resultado original


def test_explicar_consulta_al_modelo_varias_veces(bot, modelo):
    s, _ = conversar(bot, ["¿va a helar? " + DATOS_COMPLETOS, "sí"])
    antes = len(modelo.llamadas)
    bot.responder(s, "¿por qué?")
    assert len(modelo.llamadas) == antes + 3  # cielo, viento y mínima +2


def test_una_pregunta_general_durante_la_consulta_no_pierde_el_hilo(bot):
    s, r = conversar(bot, ["empezar", "Jauja", "¿qué es una helada?"])
    assert "0 °C" in r[-1] and "cultivo" in r[-1]
    assert s.estado == "recolectando" and s.datos == {"zona": "Jauja"}


def test_nueva_consulta_borra_los_datos_anteriores(bot):
    s, _ = conversar(bot, ["¿va a helar? " + DATOS_COMPLETOS, "sí", "empezar de nuevo"])
    assert s.datos == {} and s.estado == "recolectando"


# --- Prueba del cable (a nivel de lógica) --------------------------------------------------------
def test_si_el_modelo_cae_no_inventa_y_permite_reintentar(hoy_fijo):
    bot = Chatbot(ModeloCaido(), hoy=hoy_fijo)
    s, r = conversar(bot, ["¿va a helar? " + DATOS_COMPLETOS, "sí"])
    assert "no voy a darte una estimación" in r[-1]
    assert "Probabilidad de helada" not in r[-1]
    assert s.estado == "confirmando"  # un «sí» posterior reintenta


def test_reintento_exitoso_cuando_el_modelo_vuelve(hoy_fijo):
    bot = Chatbot(ModeloCaido(), hoy=hoy_fijo)
    s, _ = conversar(bot, ["¿va a helar? " + DATOS_COMPLETOS, "sí"])
    bot.modelo = ModeloSimulado()  # la API «vuelve»
    assert "Probabilidad de helada" in bot.responder(s, "sí")


# --- LLM: redacción validada ------------------------------------------------------------------------
class LLMFijo:
    def __init__(self, texto):
        self.texto = texto

    def disponible(self, cache_segundos=20.0):
        return True

    def chat(self, mensajes, **kwargs):
        return self.texto

    def chat_json(self, mensajes):
        return {}


def test_acepta_texto_del_llm_si_no_introduce_numeros_nuevos(modelo, hoy_fijo):
    bot = Chatbot(modelo, llm=LLMFijo("Las heladas se dan más entre mayo y agosto."), hoy=hoy_fijo)
    r = bot.responder(Sesion(), "¿cuándo hay heladas?")
    assert r == "Las heladas se dan más entre mayo y agosto."


def test_rechaza_texto_del_llm_que_inventa_cifras(modelo, hoy_fijo):
    bot = Chatbot(modelo, llm=LLMFijo("Hay heladas 300 días al año."), hoy=hoy_fijo)
    r = bot.responder(Sesion(), "¿cuándo hay heladas?")
    assert "300" not in r and "mayo y agosto" in r


def test_rechaza_texto_del_llm_en_otro_idioma(modelo, hoy_fijo):
    bot = Chatbot(modelo, llm=LLMFijo("霜冻在五月到八月最常见。"), hoy=hoy_fijo)
    assert "mayo y agosto" in bot.responder(Sesion(), "¿cuándo hay heladas?")


def test_si_el_llm_falla_el_chatbot_sigue_con_reglas(modelo, hoy_fijo):
    class LLMRoto(LLMFijo):
        def chat(self, mensajes, **kwargs):
            raise RuntimeError("Ollama apagado")

    bot = Chatbot(modelo, llm=LLMRoto(""), hoy=hoy_fijo)
    assert "mayo y agosto" in bot.responder(Sesion(), "¿cuándo hay heladas?")


def test_los_datos_criticos_nunca_pasan_por_el_llm(modelo, hoy_fijo):
    bot = Chatbot(modelo, llm=LLMFijo("Seguro no hiela, tranquilo."), hoy=hoy_fijo)
    _, r = conversar(bot, ["¿va a helar? " + DATOS_COMPLETOS, "sí"])
    assert "Probabilidad de helada" in r[-1] and "Seguro no hiela" not in r[-1]


def test_el_llm_de_respaldo_entiende_una_frase_libre(modelo, hoy_fijo):
    class LLMNlu(LLMFijo):
        def chat_json(self, mensajes):
            return {"intent": "iniciar", "zona": "Jauja"}

    bot = Chatbot(modelo, llm=LLMNlu(""), hoy=hoy_fijo)
    s = Sesion()
    r = bot.responder(s, "se me va a morir mi sembrío esta noche, qué dices")
    assert s.datos == {"zona": "Jauja"} and "cultivo" in r
