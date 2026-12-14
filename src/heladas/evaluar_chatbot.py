"""Evaluación del chatbot con los casos de ``datos/casos_prueba_chatbot.json``.

Mide las «3 cifras» de la Semana 7: tasa de resolución, tasa de fallback y tasa de
derivación humana. Usa un modelo simulado determinista y una fecha fija para que el
resultado sea reproducible; con ``--con-llm`` agrega Ollama (más lento, no determinista).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from pathlib import Path

from heladas.chatbot import Chatbot, Sesion
from heladas.config import ARCHIVO_CASOS_CHATBOT, DIR_EVIDENCIAS
from heladas.simulacion import ModeloCaido, ModeloSimulado


def cargar_casos(ruta: Path | str = ARCHIVO_CASOS_CHATBOT) -> dict:
    """Lee el archivo de casos de prueba."""
    return json.loads(Path(ruta).read_text(encoding="utf-8"))


def clasificar_resultado(s: Sesion) -> str:
    """Resultado de una conversación según sus contadores (prioridad de arriba abajo)."""
    m = s.metricas
    if m["derivaciones"] > 0:
        return "derivada"
    if m["errores_modelo"] > 0:
        return "error_modelo"
    if m["resueltas"] > 0:
        return "resuelta"
    if m["fallbacks"] > 0:
        return "fallback"
    return "en_curso"


def ejecutar_caso(caso: dict, fecha: dt.date, llm=None) -> dict:
    """Ejecuta un caso y devuelve si pasó, con el detalle de cada falla."""
    modelo = ModeloCaido() if caso["modelo"] == "caido" else ModeloSimulado()
    bot = Chatbot(modelo, llm=llm, hoy=lambda: fecha, contacto="el técnico de la agencia agraria")
    sesion, fallas, latencias = Sesion(), [], []
    for i, turno in enumerate(caso["turnos"], start=1):
        inicio = time.perf_counter()
        respuesta = bot.responder(sesion, turno["usuario"])
        latencias.append(time.perf_counter() - inicio)
        for esperado in turno["debe_contener"]:
            if esperado.lower() not in respuesta.lower():
                fallas.append(f"turno {i}: falta «{esperado}»")
        for prohibido in turno["no_debe_contener"]:
            if prohibido.lower() in respuesta.lower():
                fallas.append(f"turno {i}: no debía contener «{prohibido}»")
    obtenido = clasificar_resultado(sesion)
    if obtenido != caso["resultado_esperado"]:
        fallas.append(f"resultado: esperado {caso['resultado_esperado']}, obtenido {obtenido}")
    return {
        "id": caso["id"], "categoria": caso["categoria"], "descripcion": caso["descripcion"],
        "paso": not fallas, "fallas": fallas, "resultado": obtenido,
        "turnos": sesion.metricas["turnos"], "fallbacks": sesion.metricas["fallbacks"],
        "derivaciones": sesion.metricas["derivaciones"], "latencia_media_s": sum(latencias) / len(latencias),
    }


def evaluar(llm=None, ruta_casos: Path | str = ARCHIVO_CASOS_CHATBOT) -> dict:
    """Corre todos los casos y calcula las métricas agregadas."""
    datos = cargar_casos(ruta_casos)
    fecha = dt.date.fromisoformat(datos["fecha_fija"])
    resultados = [ejecutar_caso(c, fecha, llm) for c in datos["casos"]]
    n, turnos = len(resultados), sum(r["turnos"] for r in resultados)
    return {
        "casos": n,
        "casos_aprobados": sum(r["paso"] for r in resultados),
        "tasa_resolucion": round(sum(r["resultado"] == "resuelta" for r in resultados) / n, 3),
        "tasa_fallback": round(sum(r["fallbacks"] for r in resultados) / turnos, 3),
        "tasa_derivacion": round(sum(r["derivaciones"] > 0 for r in resultados) / n, 3),
        "latencia_media_s": round(sum(r["latencia_media_s"] for r in resultados) / n, 4),
        "con_llm": llm is not None,
        "detalle": resultados,
    }


def latencia_integrada(repeticiones: int = 20) -> dict | None:
    """Mide chatbot + API + red neuronal REALES (sin red de por medio). ``None`` si no hay modelo."""
    import statistics

    from fastapi.testclient import TestClient

    from heladas.api import crear_app
    from heladas.cliente_modelo import ClienteModelo
    from heladas.predictor import ModeloNoCargado, Predictor

    predictor = Predictor()
    try:
        predictor.cargar()
    except ModeloNoCargado:
        return None
    consulta = "¿va a helar? Huancayo, papa, floración, mínima -1, máxima 17, despejado, calmo"
    tiempos = []
    with TestClient(crear_app(predictor)) as api:
        bot = Chatbot(ClienteModelo(base_url="", session=api), hoy=lambda: dt.date(2026, 6, 15))
        for _ in range(repeticiones + 1):
            sesion = Sesion()
            bot.responder(sesion, consulta)
            inicio = time.perf_counter()
            bot.responder(sesion, "sí")  # confirma: consulta a la API y arma la respuesta
            tiempos.append(time.perf_counter() - inicio)
    tiempos = tiempos[1:]  # descarta el calentamiento
    return {
        "repeticiones": repeticiones,
        "mediana_ms": round(statistics.median(tiempos) * 1000, 1),
        "maximo_ms": round(max(tiempos) * 1000, 1),
    }


def main() -> None:
    """Línea de comandos: ``python -m heladas.evaluar_chatbot [--con-llm]``."""
    parser = argparse.ArgumentParser(description="Evalúa el chatbot con los casos de prueba.")
    parser.add_argument("--con-llm", action="store_true", help="Incluye Ollama (más lento)")
    args = parser.parse_args()
    llm = None
    if args.con_llm:
        from heladas.ollama_cliente import OllamaCliente

        llm = OllamaCliente()
        print(f"Modelo de Ollama detectado: {llm.elegir_modelo()}")
    reporte = evaluar(llm)
    reporte["latencia_integrada"] = latencia_integrada()
    for r in reporte["detalle"]:
        print(f"{'OK  ' if r['paso'] else 'FALLA'} {r['id']} [{r['categoria']}] {r['descripcion']}")
        for falla in r["fallas"]:
            print(f"        - {falla}")
    print(
        f"\nCasos aprobados: {reporte['casos_aprobados']}/{reporte['casos']}"
        f"\nTasa de resolución: {reporte['tasa_resolucion']:.1%}"
        f"\nTasa de fallback:   {reporte['tasa_fallback']:.1%} (por turno)"
        f"\nTasa de derivación: {reporte['tasa_derivacion']:.1%}"
    )
    if reporte["latencia_integrada"]:
        print(f"Latencia chatbot + API + red neuronal (mediana): {reporte['latencia_integrada']['mediana_ms']} ms")
    DIR_EVIDENCIAS.mkdir(exist_ok=True)
    salida = DIR_EVIDENCIAS / "metricas_chatbot.json"
    salida.write_text(json.dumps(reporte, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Reporte guardado en {salida}")


if __name__ == "__main__":
    main()
