"""Interfaz web del chatbot (Gradio). Ejecutar: ``python -m heladas.app_gradio``.

La interfaz solo muestra el chat; toda la lógica está en ``Chatbot``. Cada pestaña del
navegador tiene su propia ``Sesion`` (estado de conversación independiente).
"""

from __future__ import annotations

import argparse
import inspect

from heladas.chatbot import Chatbot, Sesion
from heladas.cliente_modelo import ClienteModelo
from heladas.config import API_URL, OLLAMA_MODELO, OLLAMA_URL
from heladas.ollama_cliente import OllamaCliente

EJEMPLOS = [
    "empezar",
    "¿Va a helar? Estoy en Jauja con papa en floración, mínima 1 y máxima 17, cielo despejado y sin viento",
    "¿Qué es una helada?",
    "¿Cuándo hay heladas?",
    "¿Qué tan confiable eres?",
]


def estado_componentes(bot: Chatbot) -> str:
    """Texto con el estado de la API y del modelo de lenguaje (para mostrar en pantalla)."""
    api = "🟢 API del modelo: conectada" if bot.modelo.salud() else "🔴 API del modelo: APAGADA (el chatbot no dará predicciones)"
    if bot.llm is not None and bot.llm.disponible(cache_segundos=0):
        llm = f"🟢 Modelo de lenguaje (Ollama): {bot.llm.elegir_modelo()}"
    elif bot.llm is not None:
        llm = "🟡 Ollama no responde: el chatbot funciona solo con reglas"
    else:
        llm = "🟡 Modelo de lenguaje desactivado: el chatbot funciona solo con reglas"
    return f"{api}  \n{llm}"


def construir_interfaz(bot: Chatbot):
    """Crea la interfaz ``gr.Blocks`` para un ``Chatbot`` dado."""
    import gradio as gr

    kwargs_chat = {"type": "messages"} if "type" in inspect.signature(gr.Chatbot.__init__).parameters else {}
    saludo_inicial = [{"role": "assistant", "content": bot.saludo()}]

    with gr.Blocks(title="Asistente de heladas - Valle del Mantaro") as demo:
        gr.Markdown(
            "# 🌱 Asistente de heladas del Valle del Mantaro\n"
            "Prototipo académico (red neuronal + chatbot). **No reemplaza los avisos oficiales del SENAMHI.**"
        )
        estado_txt = gr.Markdown(estado_componentes(bot))
        chat = gr.Chatbot(value=saludo_inicial, height=460, label="Conversación", **kwargs_chat)
        sesion = gr.State(Sesion())
        with gr.Row():
            caja = gr.Textbox(placeholder="Escribe aquí tu mensaje y presiona Enter…", show_label=False, scale=6, autofocus=True)
            enviar_btn = gr.Button("Enviar", variant="primary", scale=1)
        with gr.Row():
            nueva_btn = gr.Button("🔄 Nueva conversación")
            estado_btn = gr.Button("Actualizar estado de componentes")
        gr.Examples(EJEMPLOS, inputs=caja, label="Ejemplos para probar")

        def enviar(mensaje, historial, s):
            if not (mensaje or "").strip():
                return "", historial, s
            respuesta = bot.responder(s, mensaje)
            historial = list(historial or []) + [
                {"role": "user", "content": mensaje},
                {"role": "assistant", "content": respuesta},
            ]
            return "", historial, s

        def reiniciar():
            return saludo_inicial, Sesion()

        entradas, salidas = [caja, chat, sesion], [caja, chat, sesion]
        caja.submit(enviar, entradas, salidas)
        enviar_btn.click(enviar, entradas, salidas)
        nueva_btn.click(reiniciar, None, [chat, sesion])
        estado_btn.click(lambda: estado_componentes(bot), None, estado_txt)
        demo.load(reiniciar, None, [chat, sesion])
    return demo


def main() -> None:
    """Arranca la interfaz: conecta la API del modelo y (si existe) Ollama."""
    parser = argparse.ArgumentParser(description="Interfaz web del chatbot de heladas.")
    parser.add_argument("--api-url", default=API_URL, help="URL de la API del modelo")
    parser.add_argument("--ollama-url", default=OLLAMA_URL)
    parser.add_argument("--ollama-modelo", default=OLLAMA_MODELO, help="Nombre del modelo (ver 'ollama list'); si se omite se detecta solo")
    parser.add_argument("--sin-llm", action="store_true", help="No usar el modelo de lenguaje (solo reglas)")
    parser.add_argument("--sin-redaccion-llm", action="store_true", help="Usar el LLM solo para entender, no para redactar (más rápido)")
    parser.add_argument("--puerto", type=int, default=7860)
    args = parser.parse_args()

    modelo = ClienteModelo(args.api_url)
    llm = None if args.sin_llm else OllamaCliente(args.ollama_url, args.ollama_modelo)
    bot = Chatbot(modelo, llm=llm, usar_llm_redaccion=not args.sin_redaccion_llm)

    print(f"API del modelo ({args.api_url}): {'conectada' if modelo.salud() else 'APAGADA - levántela con: python -m heladas.api'}")
    if llm is not None:
        elegido = llm.elegir_modelo()
        print(f"Ollama ({args.ollama_url}): {'modelo ' + elegido if elegido else 'no responde o sin modelos (se usarán solo reglas)'}")
    construir_interfaz(bot).launch(server_name="127.0.0.1", server_port=args.puerto)


if __name__ == "__main__":
    main()
