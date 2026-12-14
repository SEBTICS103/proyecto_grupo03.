"""Genera ``docs/arquitectura.png`` y ``docs/flujo_chatbot.png`` (python -m heladas.diagramas)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon

from heladas.config import DIR_DOCS

AZUL, CELESTE, GRIS, ROJO, VERDE = "#0b2a5b", "#d9eefa", "#eeeeee", "#c0392b", "#2e7d32"


def _caja(ax, x, y, w, h, texto, fondo=CELESTE, borde=AZUL, tam=9, negrita=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fondo, ec=borde, lw=1.6))
    ax.text(x + w / 2, y + h / 2, texto, ha="center", va="center", fontsize=tam, color="#111",
            fontweight="bold" if negrita else "normal", wrap=True)


def _flecha(ax, p1, p2, texto="", color=AZUL, estilo="-|>", ls="-", dx=0.0, dy=0.12, tam=7.5, curva=0.0):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle=estilo, mutation_scale=14, color=color, lw=1.5,
                                 linestyle=ls, connectionstyle=f"arc3,rad={curva}"))
    if texto:
        ax.text((p1[0] + p2[0]) / 2 + dx, (p1[1] + p2[1]) / 2 + dy, texto, ha="center", va="bottom", fontsize=tam, color=color)


def diagrama_arquitectura(ruta: Path) -> None:
    """Componentes, datos que viajan entre ellos y qué pasa si uno falla."""
    fig, ax = plt.subplots(figsize=(13, 7.2))
    ax.set_xlim(0, 13), ax.set_ylim(0, 7.2), ax.axis("off")
    ax.text(6.5, 6.95, "Arquitectura: alerta de heladas (red neuronal → chatbot, ruta D)", ha="center", fontsize=13, fontweight="bold", color=AZUL)

    _caja(ax, 0.2, 3.1, 1.9, 1.2, "Agricultor\n(navegador)", GRIS)
    _caja(ax, 2.7, 3.1, 2.1, 1.2, "Interfaz web\nGradio\n(app_gradio.py)")
    _caja(ax, 5.4, 2.7, 2.5, 2.0, "CHATBOT\nchatbot.py + nlu.py\n• preguntas de a una\n• confirma antes de actuar\n• valida datos", CELESTE, tam=8.5, negrita=True)
    _caja(ax, 8.6, 3.1, 2.1, 1.2, "ClienteModelo\n(HTTP + JSON)")
    _caja(ax, 11.0, 2.7, 1.9, 2.0, "API FastAPI\napi.py\nPOST /predecir\nGET /salud, /ficha", "#fff3cd", tam=8.5, negrita=True)

    _caja(ax, 10.6, 0.3, 2.3, 1.7, "RED NEURONAL\nMLP Keras (.keras)\n+ escalador + ficha.json\n(predictor.py)", "#fff3cd", tam=8.5, negrita=True)
    _caja(ax, 5.6, 5.3, 2.1, 1.0, "LLM local: Ollama\n(Qwen) entender/redactar", "#e8e0f5")
    _caja(ax, 2.7, 5.3, 2.4, 1.0, "datos/conocimiento.json\ndatos/cultivos.json\n(FAQ con fuentes)", GRIS, tam=8)
    _caja(ax, 5.6, 0.3, 2.1, 1.0, "Persona (técnico)\nderivación", "#fde8e8", borde=ROJO)

    _flecha(ax, (2.1, 3.7), (2.7, 3.7)), _flecha(ax, (2.7, 3.5), (2.1, 3.5), color=AZUL)
    _flecha(ax, (4.8, 3.7), (5.4, 3.7), "texto"), _flecha(ax, (5.4, 3.4), (4.8, 3.4), "respuesta", dy=-0.35)
    _flecha(ax, (7.9, 3.9), (8.6, 3.9), "datos\ndel día", dy=0.05)
    _flecha(ax, (10.7, 3.9), (11.0, 3.9))
    _flecha(ax, (11.95, 2.7), (11.95, 2.0), "features", dx=0.55, dy=0.0)
    _flecha(ax, (11.5, 2.0), (11.5, 2.7), color=VERDE)
    _flecha(ax, (6.65, 4.7), (6.65, 5.3), "frase libre ⇄ JSON validado", dx=1.25, dy=-0.1, color="#6a4c93", estilo="<|-|>")
    _flecha(ax, (5.1, 5.7), (5.6, 5.7), "", color="#555", estilo="-")
    _flecha(ax, (5.4, 4.3), (4.8, 5.3), "búsqueda por\npalabras clave", dx=-0.9, dy=0.05, color="#555", estilo="<|-|>")
    _flecha(ax, (6.65, 2.7), (6.65, 1.3), "«persona» o 3 fallos", dx=1.0, dy=-0.05, color=ROJO)

    ax.text(7.95, 2.35, "Qué viaja (JSON)", fontsize=9.5, fontweight="bold", color=AZUL)
    ax.text(7.95, 2.05, "→ {zona, temp_max, temp_min,\n    nubosidad %, viento km/h, mes}", fontsize=7.6, va="top", family="monospace")
    ax.text(7.95, 1.2, "← {probabilidad, nivel, umbral,\n    helada_probable, fuente_datos}", fontsize=7.6, va="top", family="monospace", color=VERDE)

    ax.add_patch(FancyBboxPatch((0.2, 0.2), 5.0, 2.0, boxstyle="round,pad=0.02,rounding_size=0.1", fc="#fff8e1", ec="#b8860b", lw=1.2))
    ax.text(0.35, 2.05, "¿Qué pasa si un componente falla?", fontsize=9.5, fontweight="bold", va="top", color="#7a5a00")
    ax.text(0.35, 1.72,
            "• API caída / modelo no cargado → el chatbot lo detecta, NO inventa\n"
            "   la predicción, avisa y ofrece reintentar o hablar con una persona.\n"
            "• Ollama caído → el chatbot sigue con reglas (sin redacción del LLM).\n"
            "• El LLM no puede cambiar cifras: se valida que no invente números.\n"
            "• Entrada inválida → la API responde 422 y el chatbot re-pregunta.",
            fontsize=8, va="top", color="#222")
    fig.tight_layout()
    fig.savefig(ruta, dpi=130)
    plt.close(fig)


def diagrama_flujo(ruta: Path) -> None:
    """Flujo conversacional con camino feliz, alternativo y de error (Semana 7)."""
    fig, ax = plt.subplots(figsize=(13, 8.4))
    ax.set_xlim(0, 13), ax.set_ylim(0, 8.4), ax.axis("off")
    ax.text(6.5, 8.15, "Flujo conversacional del chatbot de heladas", ha="center", fontsize=13, fontweight="bold", color=AZUL)

    def ovalo(x, y, w, h, t, fondo="#ffffff", borde=AZUL):
        ax.add_patch(Ellipse((x, y), w, h, fc=fondo, ec=borde, lw=1.6))
        ax.text(x, y, t, ha="center", va="center", fontsize=8.5)

    def rombo(x, y, w, h, t):
        ax.add_patch(Polygon([(x, y + h / 2), (x + w / 2, y), (x, y - h / 2), (x - w / 2, y)], fc="#fff3cd", ec=AZUL, lw=1.6))
        ax.text(x, y, t, ha="center", va="center", fontsize=8)

    ovalo(1.2, 7.4, 1.8, 0.7, "Inicio")
    _caja(ax, 2.5, 7.05, 2.7, 0.75, "Saludo: «soy un bot»,\n¿empezamos?", tam=8)
    _caja(ax, 6.0, 7.05, 3.0, 0.75, "Pregunta de a una:\nzona → cultivo → etapa →\nmín → máx → cielo → viento", tam=7.5)
    rombo(10.9, 7.42, 2.6, 1.0, "¿entendió\nel dato?")
    _caja(ax, 5.8, 5.55, 3.4, 0.85, "Resumen de datos\n«¿Es correcto? (sí/no)»", tam=8.5)
    rombo(7.5, 4.55, 2.4, 1.0, "¿confirma?")
    _caja(ax, 3.55, 4.2, 2.3, 0.7, "«¿Qué dato\ncorregir?»", tam=8.5)
    _caja(ax, 5.9, 3.0, 3.2, 0.75, "Consulta a la API\n(red neuronal)", "#fff3cd", tam=8.5, negrita=True)
    rombo(7.5, 2.15, 2.3, 0.9, "¿API\nresponde?")
    _caja(ax, 2.2, 1.75, 3.6, 0.8, "NO inventa: avisa, ofrece\nreintentar o persona", "#fde8e8", ROJO, tam=8)
    _caja(ax, 9.3, 1.7, 3.5, 0.95, "Resultado: % + nivel +\nlímites del modelo +\naviso «datos sintéticos»", "#e3f4e1", VERDE, tam=8.2)
    _caja(ax, 9.3, 0.25, 3.5, 1.0, "Seguimiento: ¿por qué? · ¿qué hago?\n¿y si…? · dudas (FAQ con fuente)\n¿qué tan confiable eres?", tam=8)
    ovalo(2.0, 0.55, 2.4, 0.8, "Persona (técnico)", "#fde8e8", ROJO)
    ovalo(5.9, 0.55, 2.0, 0.7, "Fin")

    _flecha(ax, (2.1, 7.4), (2.5, 7.4)), _flecha(ax, (5.2, 7.4), (6.0, 7.4), "sí")
    _flecha(ax, (9.0, 7.42), (9.6, 7.42))
    _flecha(ax, (10.9, 6.92), (10.9, 6.6), "", color=ROJO), ax.text(11.0, 6.7, "no → re-pregunta\n(2 veces) → persona", fontsize=7.5, color=ROJO, va="top")
    _flecha(ax, (10.4, 7.0), (9.0, 6.4), "sí\n(siguiente dato)", dx=0.5, dy=0.1, color=VERDE)
    _flecha(ax, (7.5, 7.05), (7.5, 6.4), "7 datos listos", dx=0.9, dy=-0.15)
    _flecha(ax, (7.5, 5.55), (7.5, 5.05))
    _flecha(ax, (6.3, 4.55), (5.85, 4.55), "no", dx=0, dy=0.05, color=ROJO)
    _flecha(ax, (4.7, 4.9), (5.8, 5.9), "", color="#555"), ax.text(3.55, 5.55, "corrige y vuelve\nal resumen", fontsize=7.5, color="#555")
    _flecha(ax, (7.5, 4.05), (7.5, 3.75), "sí", dx=0.25, dy=-0.05, color=VERDE)
    _flecha(ax, (7.5, 3.0), (7.5, 2.6))
    _flecha(ax, (8.65, 2.15), (9.3, 2.15), "sí", dy=0.05, color=VERDE)
    _flecha(ax, (6.35, 2.15), (5.8, 2.15), "no", dy=0.05, color=ROJO)
    _flecha(ax, (11.05, 1.7), (11.05, 1.25))
    _flecha(ax, (3.0, 1.75), (2.4, 0.95), "", color=ROJO), _flecha(ax, (5.0, 2.55), (5.95, 3.2), "", color="#555"), ax.text(3.45, 2.95, "«sí» reintenta la consulta", fontsize=7.5, color="#555")
    _flecha(ax, (9.3, 0.75), (6.9, 0.6), "«adiós»", dy=0.05)

    ax.add_patch(FancyBboxPatch((0.2, 5.55), 3.0, 1.25, boxstyle="round,pad=0.02,rounding_size=0.1", fc=GRIS, ec=AZUL, lw=1.2))
    ax.text(0.35, 6.72, "Leyenda", fontsize=9, fontweight="bold", va="top")
    ax.text(0.35, 6.48, "Óvalo = inicio / fin / humano\nRectángulo = mensaje del bot\nRombo = decisión\nAzul = camino feliz · Rojo = error", fontsize=7.4, va="top")
    ax.add_patch(FancyBboxPatch((0.2, 3.65), 3.0, 1.7, boxstyle="round,pad=0.02,rounding_size=0.1", fc="#fff8e1", ec="#b8860b", lw=1.2))
    ax.text(0.35, 5.27, "Fallback (3 niveles)", fontsize=9, fontweight="bold", va="top", color="#7a5a00")
    ax.text(0.35, 4.98, "En cualquier momento:\n1.º no entiende: admite, recuerda qué\n   sí puede hacer, ofrece persona\n2.º sigue sin entender: recomienda\n   hablar con una persona\n3.º deriva. «persona» siempre funciona", fontsize=7.2, va="top")
    fig.tight_layout()
    fig.savefig(ruta, dpi=130)
    plt.close(fig)


def main() -> None:
    """Genera ambos diagramas en ``docs/``."""
    DIR_DOCS.mkdir(exist_ok=True)
    diagrama_arquitectura(DIR_DOCS / "arquitectura.png")
    diagrama_flujo(DIR_DOCS / "flujo_chatbot.png")
    print("Diagramas guardados en", DIR_DOCS)


if __name__ == "__main__":
    main()
