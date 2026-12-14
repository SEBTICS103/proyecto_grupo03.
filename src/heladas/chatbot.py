"""Chatbot de alerta de heladas (pregunta-respuesta conversacional).

Principios de diseño (Semana 7):
    * Reglas para los datos críticos (probabilidad, nivel, umbral: salen de la API, nunca
      del LLM) y LLM para entender frases libres y redactar explicaciones.
    * Respuestas ANCLADAS: el riesgo viene de la API; el conocimiento general, de
      ``datos/conocimiento.json``. El texto que escribe el LLM se valida (no puede
      introducir números nuevos) y, si falla, se usa el texto base.
    * Las 5 reglas: se presenta como bot, una pregunta a la vez, mensajes cortos,
      confirma antes de actuar y ofrece siempre una salida a una persona.
    * Si la API del modelo no responde, NO inventa: avisa y ofrece alternativas.
"""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass, field

from heladas.cliente_modelo import ModeloNoDisponible
from heladas.config import CIELO_A_NUBOSIDAD, CONTACTO_HUMANO, SENAMHI_WEB, VIENTO_A_KMH
from heladas.conocimiento import buscar, cargar_conocimiento, cargar_cultivos
from heladas.nlu import Interprete

ORDEN_SLOTS = ["zona", "cultivo", "etapa", "temp_min", "temp_max", "cielo", "viento"]
MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
         "septiembre", "octubre", "noviembre", "diciembre"]
MOSTRAR = {"maiz": "maíz", "floracion": "floración", "maduracion": "maduración", "parcial": "parcialmente nublado"}
NIVELES = {"alerta": "ALERTA", "vigilancia": "VIGILANCIA", "bajo": "BAJO"}
RANGOS = {"temp_min": (-25.0, 25.0), "temp_max": (-10.0, 35.0)}


def _m(valor: str) -> str:
    """Nombre legible de un valor interno (maiz -> maíz)."""
    return MOSTRAR.get(valor, valor)


def _numeros(texto: str) -> set[str]:
    return {n.replace(",", ".") for n in re.findall(r"\d+(?:[.,]\d+)?", texto)}


@dataclass
class Sesion:
    """Estado de UNA conversación (vive en memoria; no se guarda en disco)."""

    estado: str = "inicio"  # inicio | recolectando | confirmando | listo | fin
    datos: dict = field(default_factory=dict)
    pendiente: str | None = None
    resultado: dict | None = None
    intentos: dict = field(default_factory=dict)
    fallos_seguidos: int = 0
    esperando_simulacion: bool = False
    metricas: dict = field(
        default_factory=lambda: {
            "turnos": 0, "fallbacks": 0, "derivaciones": 0,
            "consultas_modelo": 0, "resueltas": 0, "errores_modelo": 0, "llm_usado": 0,
        }
    )
    historial: list = field(default_factory=list)


class Chatbot:
    """Orquesta la conversación. No guarda estado propio: todo vive en ``Sesion``."""

    def __init__(
        self,
        modelo,
        llm=None,
        conocimiento: list[dict] | None = None,
        catalogo: dict | None = None,
        hoy=None,
        contacto: str = CONTACTO_HUMANO,
        usar_llm_redaccion: bool = True,
    ) -> None:
        self.modelo = modelo
        self.llm = llm
        self.faq = conocimiento if conocimiento is not None else cargar_conocimiento()
        self.catalogo = catalogo if catalogo is not None else cargar_cultivos()
        self.nlu = Interprete(self.catalogo)
        self._hoy = hoy or dt.date.today
        self.contacto = contacto
        self.usar_llm_redaccion = usar_llm_redaccion

    # ------------------------------------------------------------------ textos fijos
    def saludo(self) -> str:
        return (
            "¡Hola! Soy un **asistente virtual** (un programa, no una persona) para estimar si esta noche "
            "puede **helar** en tu chacra del Valle del Mantaro.\n\n"
            "Te haré unas preguntas cortas, una por una. No te pediré datos personales. "
            "En cualquier momento escribe **persona** para hablar con alguien.\n\n"
            "¿Empezamos con tu consulta?"
        )

    def ayuda(self) -> str:
        return (
            "Puedo ayudarte con esto:\n"
            "• **Estimar el riesgo de helada** de esta noche (escribe «empezar»).\n"
            "• **Explicarte el resultado** y qué hacer («¿por qué?», «¿qué hago?»).\n"
            "• **Probar escenarios** («¿y si está nublado?»).\n"
            "• **Responder dudas generales** («¿qué es una helada?», «¿cuándo hay heladas?»).\n"
            "• Contarte **qué tan confiable** es el modelo («¿qué tan confiable eres?»).\n"
            "Si prefieres una persona, escribe **persona**."
        )

    def _pregunta(self, slot: str) -> str:
        cultivos = ", ".join(_m(c) for c in self.catalogo["cultivos"])
        etapas = ", ".join(_m(e) for e in self.catalogo["etapas"])
        preguntas = {
            "zona": "¿En qué zona está tu chacra? (Huancayo, Jauja, Concepción o Chupaca)",
            "cultivo": f"¿Qué cultivo quieres proteger? ({cultivos})",
            "etapa": f"¿En qué etapa está? ({etapas})",
            "temp_min": "¿Qué temperatura **mínima** marcó el termómetro hoy? (en °C, por ejemplo 2 o -1)",
            "temp_max": "¿Y la temperatura **máxima** de hoy? (en °C)",
            "cielo": "¿Cómo está el cielo ahora? (despejado, parcialmente nublado o nublado)",
            "viento": "¿Hay viento? (calmo, suave o fuerte)",
        }
        return preguntas[slot]

    def _pista(self, slot: str) -> str:
        pistas = {
            "temp_min": "Sin la mínima de hoy no puedo estimar bien. Si tienes un termómetro, mira el valor más bajo de esta madrugada.",
            "temp_max": "Es la temperatura más alta del día; si no la tienes, usa un valor aproximado de la tarde.",
            "cielo": "Mira hacia arriba: ¿se ven muchas nubes (nublado), pocas (parcial) o casi ninguna (despejado)?",
            "viento": "Fíjate en las hojas o la ropa tendida: ¿casi no se mueven (calmo), se mueven poco (suave) o bastante (fuerte)?",
            "zona": "Elige la zona más cercana a tu chacra.",
            "cultivo": "Por ahora solo manejo los cultivos de la lista.",
            "etapa": "Elige la etapa que más se parezca a tu cultivo hoy.",
        }
        return pistas.get(slot, "")

    # ------------------------------------------------------------------ utilidades
    def _derivar(self, s: Sesion) -> str:
        s.metricas["derivaciones"] += 1
        s.fallos_seguidos = 0
        s.estado = "inicio" if s.estado != "listo" else s.estado
        return (
            f"Entendido. Para esto te conviene hablar con una persona: {self.contacto}.\n"
            f"Para avisos oficiales de heladas consulta al SENAMHI ({SENAMHI_WEB}).\n"
            "Si quieres seguir conmigo, escribe **empezar**."
        )

    def _fallback(self, s: Sesion) -> str:
        s.fallos_seguidos += 1
        s.metricas["fallbacks"] += 1
        if s.fallos_seguidos >= 3:
            return self._derivar(s)
        if s.fallos_seguidos == 2:
            return (
                "Sigo sin entender. Para no hacerte perder tiempo, te recomiendo hablar con una persona: "
                f"{self.contacto}.\nO escribe **empezar** para una consulta guiada."
            )
        return (
            "No te entendí bien. Puedo estimar el riesgo de helada de esta noche, explicarte el resultado "
            "o responder dudas generales sobre heladas.\n"
            "Escribe **empezar** para una consulta, **ayuda** para ver opciones o **persona** para hablar con alguien."
        )

    def _pulir(self, s: Sesion, base: str) -> str:
        """Pide al LLM redactar ``base`` en lenguaje sencillo; lo valida o devuelve ``base``."""
        if not (self.llm and self.usar_llm_redaccion and self.llm.disponible()):
            return base
        sistema = (
            "Eres un asistente para agricultores del Valle del Mantaro (Perú). Reescribe el TEXTO BASE en "
            "español sencillo, cálido y breve (máximo 90 palabras). Reglas estrictas: usa SOLO la información "
            "del texto base; no agregues datos, cifras, nombres ni recomendaciones nuevas; conserva los números "
            "tal cual y escríbelos con dígitos; no uses emojis; no afirmes que la helada seguro ocurrirá o no."
        )
        try:
            salida = self.llm.chat(
                [{"role": "system", "content": sistema}, {"role": "user", "content": f"TEXTO BASE:\n{base}"}],
                temperatura=0.2, max_tokens=260,
            )
        except Exception:  # noqa: BLE001 - sin LLM seguimos con el texto base
            return base
        s.metricas["llm_usado"] += 1
        permitido = _numeros(base)
        if (
            not salida
            or len(salida) > 1200
            or re.search(r"[\u4e00-\u9fff]", salida)  # texto en chino
            or not _numeros(salida) <= permitido  # introdujo cifras que no están en el texto base
        ):
            return base
        return salida

    # ------------------------------------------------------------------ flujo principal
    def responder(self, s: Sesion, texto: str) -> str:
        """Procesa un mensaje del usuario y devuelve la respuesta del bot."""
        s.metricas["turnos"] += 1
        respuesta = self._procesar(s, (texto or "").strip())
        s.historial.append((texto, respuesta))
        return respuesta

    def _procesar(self, s: Sesion, texto: str) -> str:
        if not texto:
            return "No recibí ningún mensaje. Escribe **empezar** para una consulta o **ayuda** para ver opciones."
        if s.estado == "fin":
            s.estado = "inicio"

        datos = self.nlu.extraer_datos(texto, s.pendiente)
        intent = self.nlu.detectar_intent(texto)
        faq, puntaje = buscar(texto, self.faq)

        if intent == "solicitar_persona":
            return self._derivar(s)
        if intent == "despedirse":
            s.estado, s.fallos_seguidos = "fin", 0
            return "Gracias por usar el asistente. ¡Cuida tu chacra! Si necesitas otra consulta, escribe **empezar**."
        if intent == "agradecer":
            s.fallos_seguidos = 0
            return "¡De nada! Si quieres, puedes seguir preguntando o escribir **empezar** para otra consulta."
        if intent in ("afirmar", "negar") and datos:
            intent = None  # «no está nublado» o «quiero cambiar la máxima a 20» traen datos

        # respaldo con LLM solo si las reglas no entendieron nada
        if intent is None and not datos and not (faq and puntaje >= 1) and self.llm and self.llm.disponible():
            intent_llm, datos_llm = self.nlu.interpretar_con_llm(texto, self.llm)
            s.metricas["llm_usado"] += 1
            if intent_llm or datos_llm:
                intent, datos = intent_llm, datos_llm
                if intent in ("afirmar", "negar") and datos:
                    intent = None

        if intent == "saludar":
            s.fallos_seguidos = 0
            if s.estado in ("recolectando", "confirmando"):
                return "¡Hola! Seguimos con tu consulta. " + self._reanudar(s)
            return self.saludo()
        if intent == "ayuda":
            s.fallos_seguidos = 0
            return self.ayuda()
        if intent == "modelo":
            return self._explicar_modelo(s)
        if intent == "iniciar":
            return self._iniciar(s, datos)

        if s.estado == "confirmando":
            return self._en_confirmacion(s, intent, datos)
        if s.estado == "recolectando":
            return self._en_recoleccion(s, intent, datos, faq, puntaje)
        if s.estado == "listo":
            return self._en_listo(s, intent, datos, faq, puntaje)
        return self._en_inicio(s, intent, datos, faq, puntaje)

    # ------------------------------------------------------------------ estados
    def _en_inicio(self, s, intent, datos, faq, puntaje) -> str:
        if faq and puntaje >= 1:
            return self._responder_faq(s, faq)
        if intent == "afirmar" or datos:
            return self._iniciar(s, datos)
        return self._fallback(s)

    def _iniciar(self, s: Sesion, datos: dict) -> str:
        s.estado, s.datos, s.resultado = "recolectando", {}, None
        s.intentos, s.pendiente, s.esperando_simulacion = {}, None, False
        s.fallos_seguidos = 0
        avisos = self._fusionar(s, datos)[1] if datos else []
        return "\n".join(avisos + [self._avanzar(s)]) if avisos else self._avanzar(s, introduccion=True)

    def _reanudar(self, s: Sesion) -> str:
        return self._avanzar(s)

    def _avanzar(self, s: Sesion, introduccion: bool = False) -> str:
        """Pregunta por el primer dato que falta, o pasa a confirmar si ya están todos."""
        for slot in ORDEN_SLOTS:
            if slot not in s.datos:
                s.pendiente, s.estado = slot, "recolectando"
                if introduccion:
                    return "Perfecto, empecemos. " + self._pregunta(slot)
                return self._pregunta(slot)
        s.pendiente, s.estado = None, "confirmando"
        return self._resumen(s)

    def _resumen(self, s: Sesion) -> str:
        d = s.datos
        mes = MESES[self._hoy().month - 1]
        return (
            "Voy a consultar con estos datos:\n"
            f"• Zona: {d['zona']}\n"
            f"• Cultivo: {_m(d['cultivo'])} ({_m(d['etapa'])})\n"
            f"• Mínima de hoy: {d['temp_min']:g} °C\n"
            f"• Máxima de hoy: {d['temp_max']:g} °C\n"
            f"• Cielo: {_m(d['cielo'])}\n"
            f"• Viento: {d['viento']}\n"
            f"• Mes: {mes}\n"
            "¿Es correcto? (sí / no)"
        )

    def _fusionar(self, s: Sesion, datos: dict) -> tuple[list[str], list[str]]:
        """Guarda los datos válidos. Devuelve (cambios, avisos de error)."""
        cambios, avisos = [], []
        for clave, valor in datos.items():
            if clave in RANGOS:
                bajo, alto = RANGOS[clave]
                if not (bajo <= valor <= alto):
                    nombre = "mínima" if clave == "temp_min" else "máxima"
                    avisos.append(f"Ese valor de {nombre} ({valor:g} °C) no parece correcto. Debe estar entre {bajo:g} y {alto:g} °C.")
                    continue
            if s.datos.get(clave) != valor:
                cambios.append(clave)
            s.datos[clave] = valor
        if "temp_min" in s.datos and "temp_max" in s.datos and s.datos["temp_min"] > s.datos["temp_max"]:
            s.datos.pop("temp_min"), s.datos.pop("temp_max")
            avisos.append("La mínima no puede ser mayor que la máxima. Revisemos las dos temperaturas.")
        return cambios, avisos

    def _en_recoleccion(self, s, intent, datos, faq, puntaje) -> str:
        if intent == "no_se" and s.pendiente:
            return self._no_se(s)
        if datos and puntaje < 3:
            s.fallos_seguidos = 0
            _, avisos = self._fusionar(s, datos)
            s.intentos.pop(s.pendiente, None)
            siguiente = self._avanzar(s)
            return "\n".join(avisos + [siguiente])
        if faq and puntaje >= 1:
            return self._responder_faq(s, faq) + "\n\nVolviendo a tu consulta: " + self._avanzar(s)
        if intent in ("afirmar", "negar") and s.pendiente is None:
            return self._avanzar(s)
        # no entendió la respuesta al dato pendiente
        if s.pendiente is None:
            return "¿Qué dato quieres corregir? Por ejemplo: «la mínima es 2» o «el cielo está nublado»."
        s.metricas["fallbacks"] += 1
        n = s.intentos.get(s.pendiente, 0) + 1
        s.intentos[s.pendiente] = n
        if n >= 3:
            return self._derivar(s)
        if n == 2:
            return (
                f"Todavía no logro entender ese dato. {self._pista(s.pendiente)}\n{self._pregunta(s.pendiente)}\n"
                f"Si prefieres, escribe **persona** y te derivo a: {self.contacto}."
            )
        return f"No te entendí. {self._pregunta(s.pendiente)}"

    def _no_se(self, s: Sesion) -> str:
        n = s.intentos.get(s.pendiente, 0) + 1
        s.intentos[s.pendiente] = n
        if n >= 2:
            s.metricas["fallbacks"] += 1
            return self._derivar(s)
        return f"{self._pista(s.pendiente)}\n{self._pregunta(s.pendiente)}"

    def _en_confirmacion(self, s, intent, datos) -> str:
        if datos:
            _, avisos = self._fusionar(s, datos)
            return "\n".join(avisos + ["Listo, actualicé los datos.", self._avanzar(s)])
        if intent == "afirmar":
            s.fallos_seguidos = 0
            return self._consultar(s)
        if intent == "negar":
            s.estado, s.pendiente = "recolectando", None
            return "Dime qué dato corregir. Por ejemplo: «la mínima es 2» o «el cielo está nublado»."
        return "¿Los datos están bien? Responde **sí** para consultar o **no** para corregir.\n\n" + self._resumen(s)

    def _en_listo(self, s, intent, datos, faq, puntaje) -> str:
        if intent == "simular" or (s.esperando_simulacion and datos):
            return self._simular(s, datos)
        if datos and puntaje < 3:
            _, avisos = self._fusionar(s, datos)
            if not all(k in s.datos for k in ORDEN_SLOTS):
                return "\n".join(avisos + [self._avanzar(s)])
            return "\n".join(avisos + ["Actualicé tus datos y consulto de nuevo.", self._consultar(s)])
        if intent == "explicar":
            return self._explicar(s)
        if intent == "acciones":
            return self._acciones(s)
        if faq and puntaje >= 1:
            return self._responder_faq(s, faq)
        if intent in ("afirmar", "negar"):
            return (
                "Puedes preguntarme **¿por qué?**, **¿qué hago?**, probar un escenario («¿y si está nublado?») "
                "o escribir **empezar** para una nueva consulta."
            )
        return self._fallback(s)

    # ------------------------------------------------------------------ consulta al modelo
    def _payload(self, d: dict) -> tuple:
        return (
            d["zona"], d["temp_max"], d["temp_min"],
            CIELO_A_NUBOSIDAD[d["cielo"]], VIENTO_A_KMH[d["viento"]], self._hoy().month,
        )

    def _mensaje_modelo_caido(self) -> str:
        return (
            "No puedo consultar el modelo de heladas en este momento, así que **no voy a darte una estimación** "
            "(no quiero inventarla).\n"
            "Puedes escribir **sí** para reintentar en unos segundos, o hablar con una persona: "
            f"{self.contacto}.\n"
            f"Para avisos oficiales consulta al SENAMHI ({SENAMHI_WEB})."
        )

    def _consultar(self, s: Sesion) -> str:
        try:
            resultado = self.modelo.predecir(*self._payload(s.datos))
        except ModeloNoDisponible:
            s.metricas["errores_modelo"] += 1
            s.estado = "confirmando"  # al decir «sí» se reintenta
            return self._mensaje_modelo_caido()
        except ValueError as error:
            s.estado, s.pendiente = "recolectando", None
            return f"El modelo rechazó los datos ({error}). Revisa lo que me diste. ¿Qué dato quieres corregir?"
        s.resultado, s.estado, s.pendiente = resultado, "listo", None
        s.esperando_simulacion = False
        s.metricas["consultas_modelo"] += 1
        s.metricas["resueltas"] += 1
        return self._texto_resultado(s)

    def _info_etapa(self, s: Sesion) -> str:
        d = s.datos
        etapa = self.catalogo["etapas"][d["etapa"]]
        critica = self.catalogo["cultivos"][d["cultivo"]]["temp_critica_c"].get(d["etapa"])
        if critica is None:
            return (
                f"No tengo registrado el umbral de daño exacto de {_m(d['cultivo'])} en {_m(d['etapa'])}: "
                "consúltalo en el Atlas de Heladas del Perú (SENAMHI-FAO) o con un técnico."
            )
        return f"Para {_m(d['cultivo'])} en {_m(d['etapa'])} se considera daño desde {critica:g} °C (valor referencial)."

    def _texto_resultado(self, s: Sesion) -> str:
        r, d = s.resultado, s.datos
        prob, umbral = round(r["probabilidad"] * 100), round(r["umbral"] * 100)
        nivel = r["nivel"]
        sensible = self.catalogo["etapas"][d["etapa"]]["sensibilidad"] == "alta"
        frases = {
            "alerta": "Es probable que hiele esta noche. Conviene proteger el cultivo antes de que anochezca.",
            "vigilancia": "Hay un riesgo intermedio. Mantente atento y ten lista la protección.",
            "bajo": "El riesgo es bajo, pero no es una garantía. Si la noche se pone muy despejada y fría, vuelve a consultarme.",
        }
        lineas = [
            f"**Resultado para tu {_m(d['cultivo'])} en {d['zona']} (esta noche):**",
            f"• Probabilidad de helada: **{prob} %**",
            f"• Nivel: **{NIVELES[nivel]}** (aviso desde {umbral} %)",
            frases[nivel],
        ]
        if sensible and nivel != "bajo":
            nota = self.catalogo["etapas"][d["etapa"]]["nota"]
            lineas.append(f"Ojo: {nota}" + (" Trátalo como alerta." if nivel == "vigilancia" else ""))
        lineas.append(self._info_etapa(s))
        if r.get("fuente_datos") == "sintetico":
            lineas.append("⚠️ Este modelo se entrenó con datos **sintéticos** de demostración: es un prototipo, no un aviso real.")
        lineas.append(f"No reemplaza los avisos del SENAMHI ({SENAMHI_WEB}).")
        lineas.append("¿Quieres saber **por qué**, **qué hacer** o probar otro escenario (por ejemplo «¿y si está nublado?»)?")
        return "\n".join(lineas)

    # ------------------------------------------------------------------ seguimiento (Q&A)
    def _variar(self, s: Sesion, cambios: dict) -> dict | None:
        """Consulta el modelo con los datos de la sesión modificados por ``cambios``."""
        d = dict(s.datos)
        d.update(cambios)
        try:
            return self.modelo.predecir(*self._payload(d))
        except (ModeloNoDisponible, ValueError):
            return None

    def _explicar(self, s: Sesion) -> str:
        d, base = s.datos, s.resultado
        p0 = round(base["probabilidad"] * 100)
        escenarios = []
        cielo_alt = "nublado" if d["cielo"] != "nublado" else "despejado"
        viento_alt = "fuerte" if d["viento"] != "fuerte" else "calmo"
        for etiqueta, cambio in (
            (f"con el cielo {cielo_alt}", {"cielo": cielo_alt}),
            (f"con viento {viento_alt}", {"viento": viento_alt}),
            ("con la mínima 2 °C más alta", {"temp_min": d["temp_min"] + 2}),
        ):
            if "temp_min" in cambio and cambio["temp_min"] > d["temp_max"]:
                continue
            r = self._variar(s, cambio)
            if r:
                escenarios.append(f"• {etiqueta}: {round(r['probabilidad'] * 100)} %")
        if not escenarios:
            return self._mensaje_modelo_caido()
        causa, _ = buscar("tipos de helada", self.faq)
        texto = (
            f"Con tus datos el modelo calcula {p0} %. Para ver qué pesa más, probé el mismo modelo cambiando un dato a la vez:\n"
            + "\n".join(escenarios)
        )
        if causa:
            texto += "\n" + causa.get("resumen", causa["texto"]) + f" (Fuente: {causa['fuente']})"
        s.metricas["resueltas"] += 1
        return self._pulir(s, texto) if self.llm else texto

    def _acciones(self, s: Sesion) -> str:
        entrada, _ = buscar("que hago medidas", self.faq)
        nivel = s.resultado["nivel"]
        apertura = {
            "alerta": "Con riesgo de ALERTA, lo recomendable es actuar antes del anochecer.",
            "vigilancia": "Con riesgo de VIGILANCIA, prepara la protección por si baja la temperatura.",
            "bajo": "Con riesgo BAJO no hace falta una acción especial, pero conviene estar atento.",
        }[nivel]
        texto = f"{apertura}\n{entrada['texto']}\n(Fuente: {entrada['fuente']})"
        s.metricas["resueltas"] += 1
        return self._pulir(s, texto)

    def _simular(self, s: Sesion, datos: dict) -> str:
        cambios = {k: v for k, v in datos.items() if k in ("cielo", "viento", "temp_min", "temp_max", "zona")}
        if not cambios:
            s.esperando_simulacion = True
            return "¿Qué quieres cambiar? Por ejemplo: «¿y si está nublado?», «¿y con viento fuerte?» o «¿y si la mínima fuera 3?»."
        s.esperando_simulacion = False
        r = self._variar(s, cambios)
        if r is None:
            return self._mensaje_modelo_caido()
        antes, despues = round(s.resultado["probabilidad"] * 100), round(r["probabilidad"] * 100)
        etiquetas = ", ".join(
            f"{k.replace('temp_min', 'mínima').replace('temp_max', 'máxima')} = {_m(v) if isinstance(v, str) else format(v, 'g')}"
            for k, v in cambios.items()
        )
        s.metricas["resueltas"] += 1
        return (
            f"Simulación ({etiquetas}): la probabilidad pasaría de {antes} % a **{despues} %** (nivel {NIVELES[r['nivel']]}).\n"
            "Es solo un escenario hipotético; tus datos reales no cambiaron. "
            "Puedes probar otro o escribir **empezar** para una nueva consulta."
        )

    def _responder_faq(self, s: Sesion, entrada: dict) -> str:
        s.fallos_seguidos = 0
        s.metricas["resueltas"] += 1
        texto = f"{entrada['texto']}\n(Fuente: {entrada['fuente']})"
        return self._pulir(s, texto)

    def _explicar_modelo(self, s: Sesion) -> str:
        ficha = self.modelo.ficha()
        s.fallos_seguidos = 0
        if not ficha or "metricas_prueba" not in ficha:
            s.metricas["errores_modelo"] += 1
            return "Ahora no puedo leer la ficha del modelo. Puedes reintentar en un momento o hablar con una persona: " + self.contacto
        m = ficha["metricas_prueba"]["mlp"]
        recall = round(m["recall"] * 100)
        falsas = round((1 - m["precision"]) * 10)
        s.metricas["resueltas"] += 1
        return (
            "El modelo es una **red neuronal pequeña**. En una prueba con datos que nunca había visto detectó "
            f"cerca de **{recall} %** de las heladas. Se ajustó para **no dejar pasar heladas**, por eso a veces avisa de más: "
            f"de cada 10 avisos, unos {falsas} no terminaban en helada.\n"
            f"Datos de entrenamiento: {ficha['datos']['declaracion']}\n"
            "Es un prototipo de apoyo; no reemplaza al SENAMHI."
        )
