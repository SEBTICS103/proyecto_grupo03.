"""Comprensión del mensaje del agricultor: intenciones y datos.

Estrategia (regla de oro de la Semana 7: combinar métodos):
    1. REGLAS primero: rápidas, predecibles y sin riesgo de inventar.
    2. LLM como respaldo, solo para frases que las reglas no entienden. Su salida JSON se
       VALIDA contra valores permitidos; lo que no cumpla se descarta.
"""

from __future__ import annotations

import re

from heladas.config import ZONAS
from heladas.conocimiento import normalizar

NUM = r"(-?\s?\d+(?:[.,]\d+)?)"

INTENTS_LLM = [
    "iniciar", "saludar", "despedirse", "ayuda", "solicitar_persona",
    "explicar", "acciones", "afirmar", "negar", "otro",
]
CIELOS = ("despejado", "parcial", "nublado")
VIENTOS = ("calmo", "suave", "fuerte")


def _a_numero(texto: str) -> float:
    return float(texto.replace(" ", "").replace(",", "."))


class Interprete:
    """Extrae datos e intenciones de un mensaje en español."""

    def __init__(self, catalogo: dict, zonas: dict[str, int] | None = None) -> None:
        self.catalogo = catalogo
        zonas = zonas or ZONAS
        self.alias_zonas = {normalizar(z): z for z in zonas}
        self.alias_cultivos = {
            normalizar(a): nombre for nombre, c in catalogo["cultivos"].items() for a in c["alias"]
        }
        self.alias_etapas = {
            normalizar(a): nombre for nombre, c in catalogo["etapas"].items() for a in c["alias"]
        }

    # ------------------------------------------------------------------ datos (slots)
    def _buscar_alias(self, t: str, alias: dict[str, str]) -> str | None:
        # las frases más largas primero ("en flor" antes que "flor")
        for a in sorted(alias, key=len, reverse=True):
            if re.search(rf"\b{re.escape(a)}\b", t):
                return alias[a]
        return None

    def extraer_datos(self, texto: str, esperando: str | None = None) -> dict:
        """Devuelve los datos que se pueden leer del mensaje.

        Claves posibles: zona, cultivo, etapa, temp_min, temp_max, cielo, viento.
        ``esperando`` es el dato por el que se acaba de preguntar; permite entender
        respuestas cortas como «2» o «despejado».
        """
        t = normalizar(texto)
        t = re.sub(r"\bmenos\s*(\d)", r"-\1", t)
        datos: dict = {}

        for clave, alias in (("zona", self.alias_zonas), ("cultivo", self.alias_cultivos), ("etapa", self.alias_etapas)):
            valor = self._buscar_alias(t, alias)
            if valor:
                datos[clave] = valor

        # --- cielo
        if re.search(r"no (esta|hay|se ve|veo)\s*(nublado|nubes|cubierto)|sin nubes", t):
            datos["cielo"] = "despejado"
        elif re.search(r"(poco|algo|medio|parcialmente|medianamente|semi)\s*(nublado|cubierto)|nubes (dispersas|aisladas)|algunas nubes|pocas nubes|parcial", t):
            datos["cielo"] = "parcial"
        elif re.search(r"despejad|cielo (claro|limpio)|\bclaro\b|sereno|estrellad|limpio", t):
            datos["cielo"] = "despejado"
        elif re.search(r"nublad|cubiert|muchas nubes|con nubes|cerrado", t):
            datos["cielo"] = "nublado"

        # --- viento
        if re.search(r"sin viento|no hay viento|no (sopla|corre|hay) (el )?viento|\bcalm[oa]\b|tranquil|sin brisa|aire quieto|no hay nada de viento", t):
            datos["viento"] = "calmo"
        elif re.search(r"viento fuerte|mucho viento|ventoso|ventarron|fuerte viento|bastante viento", t):
            datos["viento"] = "fuerte"
        elif re.search(r"brisa|viento suave|poco viento|un poco de viento|algo de viento|viento ligero|viento leve|viento moderado", t):
            datos["viento"] = "suave"
        else:
            m = re.search(rf"{NUM}\s*(?:km/h|kmh|km por hora)", t)
            if m:
                v = _a_numero(m.group(1))
                datos["viento"] = "calmo" if v < 5 else ("suave" if v < 13 else "fuerte")

        # respuestas de una palabra a la pregunta pendiente
        if esperando == "cielo" and "cielo" not in datos:
            if re.fullmatch(r"(nada|claro)", t):
                datos["cielo"] = "despejado"
        if esperando == "viento" and "viento" not in datos:
            sencillo = {"nada": "calmo", "poco": "suave", "mucho": "fuerte", "fuerte": "fuerte", "suave": "suave", "bastante": "fuerte"}
            if t in sencillo:
                datos["viento"] = sencillo[t]

        # --- temperaturas (con palabra clave)
        m = re.search(rf"\b(?:min(?:ima)?|minimo)\b[^\d\-]{{0,18}}{NUM}", t)
        if not m:
            m = re.search(rf"{NUM}\s*(?:grados|°c|°|c)?\s*(?:de\s+)?(?:la\s+)?\b(?:min(?:ima)?|minimo)\b", t)
        if m:
            datos["temp_min"] = _a_numero(m.group(1))
        m = re.search(rf"\b(?:max(?:ima)?|maximo)\b[^\d\-]{{0,18}}{NUM}", t)
        if not m:
            m = re.search(rf"{NUM}\s*(?:grados|°c|°|c)?\s*(?:de\s+)?(?:la\s+)?\b(?:max(?:ima)?|maximo)\b", t)
        if m:
            datos["temp_max"] = _a_numero(m.group(1))

        # --- números sueltos como respuesta a la pregunta pendiente
        if esperando in ("temp_min", "temp_max") and esperando not in datos:
            sin_unidades = re.sub(r"km/h|kmh", " ", t)
            numeros = [_a_numero(n) for n in re.findall(NUM, sin_unidades)]
            if len(numeros) == 1:
                datos[esperando] = numeros[0]
            elif len(numeros) == 2 and esperando == "temp_min" and "temp_max" not in datos:
                datos["temp_min"], datos["temp_max"] = min(numeros), max(numeros)
        return datos

    # ------------------------------------------------------------------ intenciones
    @staticmethod
    def detectar_intent(texto: str) -> str | None:
        """Intención por reglas; ``None`` si ninguna regla la reconoce."""
        t = normalizar(texto)
        palabras = t.split()
        if not palabras:
            return None

        if re.search(
            r"(hablar|comunicar\w*|contactar\w*|pasa\w*|deriv\w*|llam\w*|conectar\w*|quiero|necesito|prefiero|atienda).{0,30}\b(persona|humano|tecnico|asesor|ingeniero|agente|operador|especialista|encargado)\b"
            r"|\b(persona|humano|asesor|agente) (real|de verdad)\b|^(persona|humano|asesor|tecnico|agente)$",
            t,
        ):
            return "solicitar_persona"
        if re.search(r"\b(adios|chau|chao|hasta luego|hasta pronto|nos vemos|me despido|eso es todo|nada mas|ya no necesito)\b", t):
            return "despedirse"
        if re.search(r"\b(gracias|te agradezco|agradecido|agradecida)\b", t):
            return "agradecer"
        if re.search(r"^(no se|no lo se|ni idea|no tengo idea|no se cual|no sabria|no tengo termometro|no tengo el dato)\b", t):
            return "no_se"
        if len(palabras) <= 4 and re.search(r"^(hola|holi|buenas|buenos dias|buenas tardes|buenas noches|hey|saludos|que tal|buen dia)\b", t):
            return "saludar"
        if re.search(r"\b(que tan (confiable|preciso|seguro|bueno|exacto)|confiable|confianza|exactitud|con que datos|datos sinteticos|sinteticos|red neuronal|el modelo|tu modelo|umbral|recall|que tan bien|cuanto aciertas|aciertas|te equivocas)\b", t):
            return "modelo"
        if re.search(r"\b(y si|que pasaria si|que pasa si|que tal si|si estuviera|si hubiera|si fuera|simula\w*|probar con)\b|^y (con|en|sin|para|cuando)\b", t):
            return "simular"
        if re.search(r"\b(que hago|que puedo hacer|que debo hacer|que (me )?recomiendas|que recomendaciones|como (lo |las |los )?(protejo|proteger|cuido|evito|salvo)|que medidas|medidas|proteger|proteccion)\b", t):
            return "acciones"
        if re.search(r"\b(por que|porque|explica\w*|razon|motivo|como (lo )?(calculas|calculaste|sale|llegaste)|de donde sale|en que te basas|en que se basa)\b", t):
            return "explicar"
        if re.search(r"(empez\w+|comenz\w+|iniciar|reiniciar).{0,15}(de nuevo|otra vez|desde cero)|\b(nueva consulta|otra consulta|desde cero|reinicia\w*)\b", t):
            return "iniciar"
        if len(palabras) <= 4 and re.search(r"^(empezar|comenzar|iniciar|empecemos|nueva|inicio)\b", t):
            return "iniciar"
        if re.search(r"\b(ayuda|ayudame|que puedes hacer|que haces|que sabes hacer|como funcionas|como te uso|menu|opciones|instrucciones|para que sirves)\b", t):
            return "ayuda"
        if re.search(r"(va a helar|vaya a helar|helara|habra (helada|heladas)|hay riesgo|riesgo de (helada|heladas|helar)|peligro de (helada|heladas)|prediccion|predecir|pronostico|pronosticar|estimar|estimacion|quiero (saber|consultar)|necesito (saber|consultar)|quisiera (saber|consultar)|consultar|alerta de helada)", t):
            return "iniciar"
        # confirmaciones y negaciones cortas
        if palabras[0] in ("no", "nop", "nel", "incorrecto", "mal") and len(palabras) <= 4:
            return "negar"
        if re.search(r"^(esta mal|no es correcto|corregir|cambiar|me equivoque|quiero cambiar)\b", t):
            return "negar"
        if len(palabras) <= 4 and (
            palabras[0] in ("si", "claro", "correcto", "ok", "okay", "dale", "exacto", "confirmo", "perfecto", "listo", "va", "afirmativo", "sip", "seguro")
            or t in ("asi es", "esta bien", "de acuerdo", "por favor", "esta correcto")
        ):
            return "afirmar"
        return None

    # ------------------------------------------------------------------ respaldo con LLM
    def interpretar_con_llm(self, texto: str, llm) -> tuple[str | None, dict]:
        """Pide al LLM clasificar el mensaje y VALIDA lo que devuelve.

        Returns:
            (intent, datos) con valores permitidos; ``(None, {})`` si falla o no es válido.
        """
        sistema = (
            "Eres un clasificador de mensajes de agricultores del Valle del Mantaro (Perú) para un asistente "
            "de heladas. Responde SOLO un JSON con las claves: intent, zona, cultivo, etapa, temp_min, "
            "temp_max, cielo, viento. Usa null si el dato no aparece. "
            f"intent debe ser uno de {INTENTS_LLM}. zona: {list(self.alias_zonas.values())}. "
            f"cultivo: {sorted(set(self.alias_cultivos.values()))}. etapa: {sorted(set(self.alias_etapas.values()))}. "
            f"cielo: {list(CIELOS)}. viento: {list(VIENTOS)}. temp_min y temp_max son números en °C. No inventes datos."
        )
        try:
            bruto = llm.chat_json([{"role": "system", "content": sistema}, {"role": "user", "content": texto}])
        except Exception:  # noqa: BLE001 - cualquier fallo del LLM = sin respaldo
            return None, {}
        datos: dict = {}
        if bruto.get("zona") in self.alias_zonas.values():
            datos["zona"] = bruto["zona"]
        if bruto.get("cultivo") in set(self.alias_cultivos.values()):
            datos["cultivo"] = bruto["cultivo"]
        if bruto.get("etapa") in set(self.alias_etapas.values()):
            datos["etapa"] = bruto["etapa"]
        if bruto.get("cielo") in CIELOS:
            datos["cielo"] = bruto["cielo"]
        if bruto.get("viento") in VIENTOS:
            datos["viento"] = bruto["viento"]
        for clave, (bajo, alto) in (("temp_min", (-30, 30)), ("temp_max", (-30, 40))):
            valor = bruto.get(clave)
            if isinstance(valor, (int, float)) and not isinstance(valor, bool) and bajo <= valor <= alto:
                datos[clave] = float(valor)
        intent = bruto.get("intent")
        if intent not in INTENTS_LLM or intent == "otro":
            intent = None
        return intent, datos
