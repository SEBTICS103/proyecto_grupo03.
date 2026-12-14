"""Genera ``informe.pdf`` (borrador, máximo 10 páginas) con las cifras REALES del proyecto.

Las partes que solo el grupo puede completar (pruebas con personas, contribuciones, resultados con
su Qwen y con datos reales) salen marcadas en ROJO como [COMPLETAR]. Edite los textos de este archivo
y vuelva a ejecutar ``python -m heladas.informe`` para regenerar el PDF.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from heladas.config import DIR_DOCS, DIR_EVIDENCIAS, DIR_MODELOS, RAIZ

FUENTE, FUENTE_NEGRITA = "Helvetica", "Helvetica-Bold"
for base in ("/usr/share/fonts/truetype/dejavu", "C:/Windows/Fonts"):
    regular, negrita = Path(base) / "DejaVuSans.ttf", Path(base) / "DejaVuSans-Bold.ttf"
    if regular.exists() and negrita.exists():
        pdfmetrics.registerFont(TTFont("DejaVu", str(regular)))
        pdfmetrics.registerFont(TTFont("DejaVu-Bold", str(negrita)))
        FUENTE, FUENTE_NEGRITA = "DejaVu", "DejaVu-Bold"
        break

AZUL = colors.HexColor("#0b2a5b")
estilos = getSampleStyleSheet()
CUERPO = ParagraphStyle("cuerpo", parent=estilos["BodyText"], fontName=FUENTE, fontSize=9.6, leading=12.8, alignment=TA_JUSTIFY, spaceAfter=3.5)
H1 = ParagraphStyle("h1", parent=estilos["Heading1"], fontName=FUENTE_NEGRITA, fontSize=12, textColor=AZUL, spaceBefore=8, spaceAfter=4)
H2 = ParagraphStyle("h2", parent=estilos["Heading2"], fontName=FUENTE_NEGRITA, fontSize=9.4, textColor=AZUL, spaceBefore=5, spaceAfter=2)
TITULO = ParagraphStyle("titulo", parent=estilos["Title"], fontName=FUENTE_NEGRITA, fontSize=16, textColor=AZUL, leading=20)
PIE = ParagraphStyle("pie", parent=CUERPO, fontSize=8, leading=10, alignment=0)
CELDA = ParagraphStyle("celda", parent=CUERPO, fontSize=8.5, leading=10.4, alignment=0, spaceAfter=0)


def P(texto: str, estilo=CUERPO) -> Paragraph:
    """Párrafo; ``[COMPLETAR: ...]`` se pinta de rojo para que no pase desapercibido."""
    texto = re.sub(r"\[COMPLETAR([^\]]*)\]", r'<font color="#c0392b"><b>[COMPLETAR\1]</b></font>', texto)
    return Paragraph(texto, estilo)


def tabla(filas: list[list[str]], anchos: list[float], encabezado: bool = True) -> Table:
    datos = [[P(str(c), CELDA) for c in fila] for fila in filas]
    t = Table(datos, colWidths=[a * cm for a in anchos], repeatRows=1 if encabezado else 0)
    estilo = [
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#9aa7bd")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]
    if encabezado:
        estilo.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dbe6f7")))
    t.setStyle(TableStyle(estilo))
    return t


def figura(nombre: str, ancho_cm: float, pie: str):
    ruta = DIR_DOCS / nombre
    if not ruta.exists():
        return [P(f"[COMPLETAR: falta la figura {nombre}; ejecute python -m heladas.diagramas]")]
    from PIL import Image as PIL

    ancho, alto = PIL.open(ruta).size
    img = Image(str(ruta), width=ancho_cm * cm, height=ancho_cm * cm * alto / ancho)
    return [KeepTogether([img, P(pie, PIE)])]


def _cargar(ruta: Path):
    return json.loads(ruta.read_text(encoding="utf-8")) if ruta.exists() else None


def _pct(x: float) -> str:
    return f"{x * 100:.1f} %"


def construir(salida: Path | None = None) -> Path:
    """Arma el PDF y devuelve su ruta."""
    salida = salida or RAIZ / "informe.pdf"
    ficha = _cargar(DIR_MODELOS / "ficha_modelo.json")
    chat = _cargar(DIR_EVIDENCIAS / "metricas_chatbot.json")
    usab = _cargar(DIR_EVIDENCIAS / "resumen_usabilidad.json")
    pytest_txt = (DIR_EVIDENCIAS / "resultado_pytest.txt")
    n_pruebas = None
    if pytest_txt.exists():
        m = re.search(r"(\d+) passed", pytest_txt.read_text(encoding="utf-8"))
        n_pruebas = int(m.group(1)) if m else None
    if ficha is None or chat is None:
        raise SystemExit("Faltan modelos/ficha_modelo.json o evidencias/metricas_chatbot.json: entrene y evalúe primero.")
    mt = ficha["metricas_prueba"]
    sintetico = ficha["datos"]["fuente"] == "sintetico"
    lat = chat.get("latencia_integrada") or {}

    h = []  # historia del documento
    h += [P("Alerta de heladas para cultivos del Valle del Mantaro", TITULO),
          P("<b>Proyecto Final · Tecnologías Emergentes (ISO46B)</b> · Facultad de Ingeniería de Sistemas, UNCP · <b>Grupo 3</b><br/>"
            "Huatuco Buendía Sebastián · Barzola Chancasanampa Marlit · Palacios Meza Briyid<br/>"
            "Escenario 1 · Ruta D: red neuronal → chatbot", PIE), Spacer(1, 4)]

    # ---------------------------------------------------------------- 1
    h += [P("1. Problema y usuarios", H1),
          P("<b>Problema.</b> Las heladas dañan cultivos del Valle del Mantaro y se concentran en la época seca (mayo a agosto en la sierra central) [1][2]. "
            "Un agricultor necesita decidir al caer la tarde si protege o no su cultivo esa noche. <b>Persona usuaria:</b> agricultor o agricultora de Huancayo, "
            "Jauja, Concepción o Chupaca con un celular o computadora y poca formación técnica, que sabe leer un termómetro y mirar el cielo. "
            "<b>Decisión que apoya:</b> proteger (regar, cubrir) o no el cultivo esta noche."),
          P("<b>Error más costoso:</b> el <i>falso negativo</i> (decir «tranquilo» y que llegue la helada: se pierde la cosecha). Una falsa alarma cuesta un poco de trabajo. "
            "Por eso la métrica del modelo es el <b>recall</b> de la clase helada (y F2), no la exactitud: un modelo que nunca avisa tiene "
            f"{_pct(mt['trivial']['accuracy'])} de exactitud y 0 % de recall."),
          P("<b>Métrica de éxito del sistema completo:</b> (a) el modelo detecta al menos el 90 % de las heladas en validación; (b) el chatbot nunca presenta una predicción que la API no calculó "
            "(0 casos en la prueba del cable y en los 32 casos); (c) al menos 80 % de personas ajenas completa la tarea solas, en menos de 3 minutos, con SUS ≥ 68 [COMPLETAR: resultado real de las pruebas, ver sección 6]."),
          P("<b>Riesgos éticos propios del escenario.</b> (1) <i>Falsa tranquilidad</i>: el nivel «bajo» siempre se acompaña de «no es una garantía». "
            "(2) <i>Datos sintéticos que parezcan reales</i>: el chatbot y la ficha lo declaran en cada resultado. (3) <i>No reemplaza al SENAMHI</i>: se avisa en cada respuesta. "
            "(4) <i>Privacidad</i>: no se piden nombre, DNI ni teléfono; el LLM es local (Ollama) y la conversación no se guarda; se sigue el principio de datos mínimos de la Ley N.° 29733 [9]. "
            "(5) <i>Microclimas y sesgo</i>: el modelo no conoce el microclima de cada chacra. (6) <i>Inclusión</i>: solo español; el quechua queda como mejora futura.")]

    # ---------------------------------------------------------------- 2
    h += [P("2. Estado del arte", H1),
          P("<b>Heladas.</b> Una helada meteorológica es el descenso de la temperatura del aire a 0 °C o menos; en agronomía se habla de heladas hasta 6 °C porque muchos cultivos se dañan antes de llegar a 0 °C [1][3]. "
            "Se distinguen la helada por <i>radiación</i> (noche despejada, aire seco y viento en calma) y por <i>advección</i> (entrada de aire polar) [1][2]. El Atlas SENAMHI-FAO clasifica la intensidad "
            "en alta (−6 a −3 °C), moderada (−3 a 0 °C) y baja o muy baja (heladas agronómicas, 0 a 6 °C) [1][3]. Entre las medidas, la FAO describe el riego previo y las coberturas [4], y CONDESAN "
            "recomienda ajustar la fecha de siembra y preferir cultivos tolerantes [5]."),
          P("<b>Datos y modelos.</b> Open-Meteo ofrece historial meteorológico basado en reanálisis ERA5 [6][7], que no es una estación y puede suavizar las mínimas extremas del fondo de valle. "
            "Con clases desbalanceadas, la curva precisión-recall es más informativa que ROC o la exactitud [8]. <b>Chatbots.</b> Los LLM conversan con naturalidad pero pueden «alucinar» [10]; "
            "una forma de mitigarlo es anclar las respuestas a datos o herramientas del sistema [11]. Seguimos la regla de la Semana 7: reglas para datos críticos, LLM para entender y redactar, y derivación a una persona [12]."),
          P("<b>Referencias</b>", H2)]
    refs = [
        "[1] SENAMHI-FAO (2010). <i>Atlas de Heladas del Perú</i>. Lima: SENAMHI.",
        "[2] SENAMHI. Material sobre heladas, vía SINIA-MINAM: sinia.minam.gob.pe (documento 4291.pdf).",
        "[3] SENAMHI (2005). <i>Atlas de heladas del Perú</i>, tabla de intensidad, citada en PreventionWeb, documento 11569 (11569_Atlas11Cuandohiela1.pdf).",
        "[4] Snyder, R. L. y de Melo-Abreu, J. P. (2005). <i>Frost protection: fundamentals, practice and economics</i>. FAO, Roma.",
        "[5] CONDESAN. <i>Las bajas temperaturas en la agrometeorología</i>. condesan.org (BajasTemperaturasFormatoDigital.pdf).",
        "[6] Zippenfenig, P. <i>Open-Meteo.com Weather API</i>. open-meteo.com.",
        "[7] Hersbach, H. et al. (2020). The ERA5 global reanalysis. <i>Quarterly Journal of the Royal Meteorological Society</i>, 146(730), 1999-2049.",
        "[8] Saito, T. y Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. <i>PLoS ONE</i>, 10(3), e0118432.",
        "[9] Congreso de la República del Perú (2011). Ley N.° 29733, Ley de Protección de Datos Personales.",
        "[10] Ji, Z. et al. (2023). Survey of hallucination in natural language generation. <i>ACM Computing Surveys</i>, 55(12), 1-38.",
        "[11] Lewis, P. et al. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. <i>NeurIPS</i> 33.",
        "[12] Weizenbaum, J. (1966). ELIZA. <i>Communications of the ACM</i>, 9(1), 36-45; Jurafsky, D. y Martin, J. H. <i>Speech and Language Processing</i> (material de la Semana 7). "
        "Brooke, J. (1996). SUS: a «quick and dirty» usability scale (para la escala SUS usada en la sección 6).",
    ]
    h += [P(r, PIE) for r in refs]
    h += [P("[COMPLETAR: verifique cada referencia abriéndola y agregue fuentes locales (SENAMHI, INIA, Dirección Regional de Agricultura Junín).]", PIE)]

    # ---------------------------------------------------------------- 3
    h += [P("3. Arquitectura e integración", H1),
          P("El agricultor escribe en una interfaz web (Gradio). El <b>chatbot</b> interpreta el mensaje, pregunta los datos de a uno, los valida, pide confirmación y consulta a la <b>API FastAPI</b>, "
            "que carga la <b>red neuronal</b> guardada, su escalador y su ficha. Un <b>LLM local (Ollama/Qwen)</b> entiende frases libres y redacta explicaciones; la probabilidad y el nivel de riesgo "
            "salen solo de la red, nunca del LLM.")]
    h += figura("arquitectura.png", 16.8, "Figura 1. Componentes, datos que viajan (JSON) y comportamiento ante fallas.")
    h += [P("<b>Qué viaja y en qué formato.</b> Chatbot → API: JSON con <font face='Courier'>zona, temp_max, temp_min, nubosidad (%), viento (km/h), mes</font>. API → chatbot: "
            "<font face='Courier'>probabilidad, nivel, umbral, helada_probable, fuente_datos</font>. El chatbot traduce el cielo (despejado/parcial/nublado) a 10/50/90 % y el viento (calmo/suave/fuerte) a 3/8/18 km/h. "
            "<b>Si un componente falla:</b> con la API apagada el chatbot no inventa y ofrece reintentar o una persona; con Ollama apagado sigue con reglas; si el LLM introduce cifras nuevas o cambia de idioma, se descarta su texto."),
          P("<b>Prueba del cable.</b> Las pruebas <font face='Courier'>test_prueba_del_cable.py</font> usan la API real: (1) el porcentaje que muestra el chatbot es exactamente el que calcula la red; "
            "(2) con un caso frío-despejado y otro templado-nublado el chatbot responde distinto (si nada cambiara no habría integración); (3) al cortar la API el chatbot lo detecta, no muestra probabilidad y registra el error.")]
    h += figura("flujo_chatbot.png", 15.2, "Figura 2. Flujo conversacional: camino feliz, alternativo y de error, con fallback en 3 niveles.")

    # ---------------------------------------------------------------- 4
    d = ficha["datos"]
    h += [P("4. Capacidad principal: red neuronal", H1),
          P(f"<b>Datos.</b> {d['declaracion']} {d['filas_modelables']} filas (4 zonas, {d['rango_fechas'][0]} a {d['rango_fechas'][1]}); {_pct(d['proporcion_helada'])} de las noches con helada. "
            "El generador usa una física simplificada (heladas por radiación: noches despejadas y calmas, más frecuentes en época seca y a mayor altitud). "
            + ("<font color='#c0392b'><b>Las métricas siguientes NO describen el mundo real</b></font>; el script <font face='Courier'>descargar_datos.py</font> baja datos reales de Open-Meteo para reentrenar "
               "[COMPLETAR: reemplace esta sección con las métricas del entrenamiento sobre datos reales]." if sintetico else "")),
          P("<b>Objetivo y características.</b> ¿La mínima de la próxima noche será ≤ 0 °C? Entradas: temperatura máxima y mínima de hoy, amplitud térmica, nubosidad, viento, altitud y mes (codificado con seno y coseno). "
            "Una sola función construye las características al entrenar y al predecir, para evitar el desfase entre ambos."),
          P("<b>Partición sin fuga de información.</b> División <i>temporal</i> (entrenamiento < validación < prueba, con 1 día de hueco), porque días vecinos son casi idénticos y una partición aleatoria dejaría al modelo «ver el futuro». "
            f"El escalador se ajusta solo con entrenamiento (verificado por prueba automática). Filas: {ficha['particion']['entrenamiento']} / {ficha['particion']['validacion']} / {ficha['particion']['prueba']}. "
            "La validación de Keras usa la validación cronológica, no un <i>validation_split</i> aleatorio."),
          P(f"<b>Modelos.</b> Línea base trivial (nunca avisa), línea base simple (si la mínima de hoy ya fue helada, mañana también) y regresión logística; luego un MLP "
            f"(Dense 16-ReLU, Dense 8-ReLU, Dense 1-sigmoide; {ficha['arquitectura']['parametros']} parámetros; Adam; parada temprana; peso {ficha['arquitectura']['peso_clase_helada']} para la clase helada). "
            f"<b>Umbral:</b> {ficha['umbral']['valor']:.2f}, elegido en validación ({ficha['umbral']['criterio']}); nunca sobre prueba.")]
    filas = [["Modelo (conjunto de prueba)", "Recall", "Precisión", "F2", "Exactitud", "Heladas no detectadas"]]
    nombres = {"trivial": "Trivial (nunca avisa)", "persistencia": "Persistencia (mín. hoy ≤ 0)", "regresion_logistica": "Regresión logística", "mlp": "Red neuronal (MLP)"}
    for clave, titulo in nombres.items():
        m = mt[clave]
        filas.append([titulo, _pct(m["recall"]), _pct(m["precision"]), f"{m['f2']:.3f}", _pct(m["accuracy"]), str(m["fn"])])
    h += [tabla(filas, [5.2, 1.9, 2.1, 1.6, 2.0, 3.6]), Spacer(1, 3)]
    h += [P(f"<b>Lectura honesta.</b> La red detecta {_pct(mt['mlp']['recall'])} de las heladas, casi lo mismo que la regresión logística ({_pct(mt['regresion_logistica']['recall'])}): "
            "con datos sintéticos de relaciones casi lineales la red no aporta ventaja, como anticipa el Laboratorio 04. Se despliega la red porque la consigna lo exige y como hipótesis para datos reales, que se decidirá con las métricas reales. "
            f"Además, el recall en prueba ({_pct(mt['mlp']['recall'])}) quedó por debajo del objetivo de 90 % fijado en validación: un umbral elegido en validación no garantiza el mismo recall en datos posteriores. "
            f"Con precisión de {_pct(mt['mlp']['precision'])}, más de la mitad de los avisos son falsas alarmas: es el precio de no dejar pasar heladas."),
          P("<b>Versión guardada y consumo.</b> <font face='Courier'>modelos/modelo_helada.keras</font>, <font face='Courier'>escalador.joblib</font> y <font face='Courier'>ficha_modelo.json</font> "
            "(datos, partición, métrica justificada, umbral, métricas por modelo, limitaciones y versiones de las librerías). El modelo es consumido por la API (<font face='Courier'>predictor.py</font>) y, a través de ella, por el chatbot.")]
    h += figura("comparacion_modelos.png", 10.0, "Figura 3. Recall, precisión y F2 por modelo en el conjunto de prueba.")

    # ---------------------------------------------------------------- 5
    h += [P("5. Capacidad secundaria: chatbot", H1),
          P("<b>Modelo de lenguaje.</b> Ollama local con un modelo Qwen (detectado automáticamente entre los instalados). Se usa para: (a) <i>entender</i> frases libres que las reglas no reconocen, "
            "devolviendo un JSON que se valida contra valores permitidos; (b) <i>redactar</i> explicaciones a partir de un texto base ya calculado, con la restricción de no introducir números nuevos. "
            "Si el LLM falla, se usa el texto base: el sistema degrada con elegancia."),
          P("<b>Diseño (Semana 7).</b> Cuatro preguntas: ¿quién lo usará? (agricultor); ¿qué necesita? (saber si hielará esta noche y qué hacer); ¿qué hará y qué no? (estima riesgo, explica, simula escenarios y responde dudas con fuente; no emite avisos oficiales ni da recomendaciones agronómicas personalizadas); "
            "¿cómo sabremos que funcionó? (sección 6). Cumple las 5 reglas: se presenta como bot, una pregunta a la vez, mensajes cortos, confirma antes de consultar y ofrece siempre una persona."),
          P("<b>Conversación con seguimiento.</b> Tras el resultado se puede preguntar «¿por qué?» (el chatbot reconsulta a la red cambiando un dato a la vez: cielo, viento, mínima), «¿qué hago?», «¿y si está nublado?» (simulación que no altera los datos reales), "
            "«¿qué tan confiable eres?» (lee la ficha) y dudas generales, que se responden solo con <font face='Courier'>conocimiento.json</font> y su fuente. Si algo no está en la base, no inventa: admite que no sabe."),
          P("<b>Anclaje.</b> El riesgo viene de la API; el conocimiento, de la base con fuentes; los umbrales de daño por cultivo no se inventan (están vacíos hasta completar el Atlas) y el chatbot lo dice. "
            "<b>Lo que no entiende:</b> fallback en 3 niveles (admite, recuerda qué sí puede hacer y ofrece una persona; recomienda una persona; deriva), re-pregunta de datos con pistas, y «persona» funciona en cualquier estado."),
          P(f"<b>Evaluación.</b> {chat['casos']} casos de prueba (mínimo exigido: 20) con modelo simulado determinista: {chat['casos_aprobados']}/{chat['casos']} aprobados. "
            f"Tasa de resolución {_pct(chat['tasa_resolucion'])} (baja a propósito: muchos casos son errores deliberados), tasa de fallback {_pct(chat['tasa_fallback'])} por turno y tasa de derivación {_pct(chat['tasa_derivacion'])}. "
            "Estos casos los escribió la misma herramienta que el código, así que no son adversariales. "
            "[COMPLETAR: agregue casos propios con frases reales y los resultados de <font face='Courier'>python -m heladas.evaluar_chatbot --con-llm</font> con su Qwen.]")]

    # ---------------------------------------------------------------- 6
    h += [P("6. Evaluación del sistema y pruebas de usuario", H1)]
    filas = [["Métrica del sistema integrado", "Resultado", "Cómo se midió"]]
    filas.append(["Pruebas automáticas", f"{n_pruebas} aprobadas" if n_pruebas else "[COMPLETAR]", "pytest (datos, modelo, API, chatbot, 32 casos, prueba del cable)"])
    if lat:
        filas.append(["Latencia chatbot + API + red", f"{lat['mediana_ms']} ms (mediana)", f"{lat['repeticiones']} repeticiones, sin red de por medio, en el equipo de desarrollo"])
    filas.append(["Predicciones inventadas con API caída", "0", "prueba del cable y caso C26"])
    filas.append(["Recall de la red en prueba", _pct(mt["mlp"]["recall"]), "ficha_modelo.json" + (" (datos sintéticos)" if sintetico else "")])
    h += [tabla(filas, [5.0, 3.6, 7.8]), Spacer(1, 4)]
    if usab:
        h += [P(f"<b>Pruebas con personas ajenas al grupo.</b> Tarea: averiguar si hiela esta noche en una chacra de papa en floración de Jauja y qué hacer. {usab['personas']} personas; "
                f"tasa de éxito {_pct(usab['tasa_exito'])}; tiempo mediano {usab['tiempo_mediano_s']} s; SUS promedio {usab['sus_promedio']} (de 100) [12].")]
    else:
        h += [P("<b>Pruebas con personas ajenas al grupo.</b> [COMPLETAR: mínimo 5 personas; tarea concreta; tasa de éxito; tiempo; SUS (Brooke, 1996). Siga evidencias/plantilla_prueba_usuarios.md y ejecute "
                "python -m heladas.usabilidad.] "),
              tabla([["Persona", "¿Completó?", "Tiempo (s)", "SUS"], ["P1…P5", "[COMPLETAR]", "[COMPLETAR]", "[COMPLETAR]"]], [3, 3.5, 3.5, 3.5])]
    h += [P("<b>Mejoras hechas a partir de lo observado.</b> [COMPLETAR: lista de cambios con su evidencia (commit o captura).] Durante el desarrollo ya se corrigieron fallas halladas por las pruebas (ver bitacora_ia.md).")]

    # ---------------------------------------------------------------- 7
    h += [P("7. Limitaciones y ética", H1),
          P("• <b>Datos:</b> " + ("las métricas actuales vienen de datos sintéticos; con datos reales (reanálisis, no estación) pueden cambiar y subestimar heladas del fondo de valle. " if sintetico else "los datos son un reanálisis, no mediciones de estación. ")
            + "• <b>Modelo:</b> no modela advección ni microclimas; usa solo la mínima de hoy y descripciones simples del cielo y el viento; el recall en prueba fue menor que el objetivo. "
            "• <b>Chatbot:</b> solo español; las pruebas no son adversariales; los umbrales de daño por cultivo están pendientes (Atlas, Tabla 2.2). "
            "• <b>Ética:</b> no reemplaza al SENAMHI; el nivel «bajo» no es garantía; privacidad por diseño (sin datos personales, LLM local, conversación no guardada); "
            "transparencia (se presenta como bot y declara que los datos son sintéticos); un error de «falsa tranquilidad» podría costar una cosecha, por eso se prioriza el recall y se avisa en cada respuesta. "
            "• <b>Uso de IA generativa:</b> documentado en bitacora_ia.md.")]

    # ---------------------------------------------------------------- 8
    h += [P("8. Contribución de cada integrante", H1),
          tabla([["Integrante", "Contribución (qué hizo, con evidencia)"],
                 ["Huatuco Buendía Sebastián", "[COMPLETAR]"],
                 ["Barzola Chancasanampa Marlit", "[COMPLETAR]"],
                 ["Palacios Meza Briyid", "[COMPLETAR]"]], [5.2, 11.2])]

    doc = SimpleDocTemplate(str(salida), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.7 * cm, bottomMargin=1.6 * cm,
                            title="Alerta de heladas del Valle del Mantaro - Informe técnico (Grupo 3)", author="Grupo 3 - ISO46B")

    def pie_de_pagina(canvas, _doc):
        canvas.saveState()
        canvas.setFont(FUENTE, 7)
        canvas.setFillColor(colors.grey)
        canvas.drawString(2 * cm, 1.0 * cm, "Grupo 3 · Tecnologías Emergentes (ISO46B) · UNCP · BORRADOR: complete las partes en rojo")
        canvas.drawRightString(A4[0] - 2 * cm, 1.0 * cm, f"Página {_doc.page}")
        canvas.restoreState()

    doc.build(h, onFirstPage=pie_de_pagina, onLaterPages=pie_de_pagina)
    return salida


def main() -> None:
    """Genera el informe y avisa cuántas páginas tiene (máximo 10 sin anexos)."""
    ruta = construir()
    try:
        from pypdf import PdfReader

        paginas = len(PdfReader(str(ruta)).pages)
        print(f"Informe generado: {ruta} ({paginas} páginas; máximo permitido: 10)")
    except ImportError:
        print(f"Informe generado: {ruta}")


if __name__ == "__main__":
    main()
