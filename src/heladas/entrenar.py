"""Entrenamiento del clasificador de heladas (red neuronal) y de sus líneas base.

Flujo (sigue la Guía de Laboratorio 04, con las mejoras que pide la consigna final):
    1. Validar datos y construir el objetivo «¿helada mañana?» sin fuga de información.
    2. Partición TEMPORAL entrenamiento/validación/prueba (no aleatoria).
    3. Escalador ajustado SOLO con entrenamiento (se guarda junto al modelo).
    4. Líneas base: trivial (nunca avisa), persistencia (regla simple) y regresión logística.
    5. MLP en Keras con parada temprana sobre la validación cronológica.
    6. Umbral elegido en validación (recall objetivo); métricas finales en prueba.
    7. Guardar modelo .keras, escalador y ficha JSON.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from heladas import __version__
from heladas.caracteristicas import features_desde_dataframe
from heladas.config import (
    ARCHIVO_DATOS_REALES,
    ARCHIVO_DATOS_SINTETICOS,
    DIR_DOCS,
    DIR_MODELOS,
    FEATURES,
    SEMILLA,
    UMBRAL_HELADA_C,
    ZONAS,
)
from heladas.datos import (
    OBJETIVO,
    agregar_objetivo,
    generar_sintetico,
    particion_temporal,
    validar_dataset,
)
from heladas.metricas import elegir_umbral, evaluar

NOMBRE_MODELO = "modelo_helada.keras"
NOMBRE_ESCALADOR = "escalador.joblib"
NOMBRE_FICHA = "ficha_modelo.json"

DECLARACION_DATOS = {
    "sintetico": "DATOS SINTÉTICOS de demostración generados por simulación; no son mediciones reales.",
    "open-meteo": "Reanálisis meteorológico (Open-Meteo/ERA5) para el punto de cada zona; no son mediciones de una estación.",
}


def _graficar(historial: dict, metricas: dict, dir_docs: Path) -> None:
    """Guarda las curvas de entrenamiento y la comparación de modelos en ``dir_docs``."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dir_docs.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 4))
    plt.plot(historial["loss"], label="entrenamiento")
    plt.plot(historial["val_loss"], label="validación")
    plt.title("Pérdida del MLP (parada temprana)")
    plt.xlabel("Época")
    plt.legend()
    plt.tight_layout()
    plt.savefig(dir_docs / "curvas_entrenamiento.png", dpi=110)
    plt.close()

    nombres = list(metricas.keys())
    etiquetas = {
        "trivial": "Trivial\n(nunca avisa)",
        "persistencia": "Persistencia\n(mín. hoy <= 0)",
        "regresion_logistica": "Regresión\nlogística",
        "mlp": "Red neuronal\n(MLP)",
    }
    x = np.arange(len(nombres))
    ancho = 0.27
    plt.figure(figsize=(8, 4.2))
    for i, (clave, titulo) in enumerate([("recall", "Recall"), ("precision", "Precisión"), ("f2", "F2")]):
        plt.bar(x + (i - 1) * ancho, [metricas[n][clave] for n in nombres], ancho, label=titulo)
    plt.xticks(x, [etiquetas.get(n, n) for n in nombres], fontsize=8)
    plt.ylim(0, 1.05)
    plt.title("Conjunto de prueba: ¿qué tan bien detecta heladas?")
    plt.legend()
    plt.tight_layout()
    plt.savefig(dir_docs / "comparacion_modelos.png", dpi=110)
    plt.close()


def entrenar(
    df_crudo: pd.DataFrame,
    dir_modelos: Path = DIR_MODELOS,
    dir_docs: Path | None = DIR_DOCS,
    epocas: int = 80,
    semilla: int = SEMILLA,
    fuente: str = "sintetico",
    recall_objetivo: float = 0.90,
    verbose: int = 0,
) -> dict:
    """Entrena líneas base y MLP, guarda artefactos y devuelve la ficha del modelo.

    Args:
        df_crudo: DataFrame con ``COLUMNAS_BASE`` (sintético o real).
        dir_modelos: carpeta donde se guardan modelo, escalador y ficha.
        dir_docs: carpeta para las gráficas (``None`` para no graficar).
        epocas: máximo de épocas (hay parada temprana).
        semilla: semilla para reproducibilidad.
        fuente: ``"sintetico"`` o ``"open-meteo"`` (se declara en la ficha).
        recall_objetivo: recall mínimo en validación al elegir el umbral.
        verbose: verbosidad de Keras.

    Returns:
        La ficha del modelo (diccionario serializable a JSON).
    """
    from tensorflow import keras
    from tensorflow.keras import layers

    keras.utils.set_random_seed(semilla)
    dir_modelos = Path(dir_modelos)
    dir_modelos.mkdir(parents=True, exist_ok=True)

    datos = agregar_objetivo(validar_dataset(df_crudo))
    entrenamiento, validacion, prueba = particion_temporal(datos)
    for nombre, parte in (("entrenamiento", entrenamiento), ("validación", validacion), ("prueba", prueba)):
        if parte[OBJETIVO].nunique() < 2:
            raise ValueError(f"La partición de {nombre} no tiene las dos clases; use más años de datos.")

    x_tr, x_va, x_te = (features_desde_dataframe(p) for p in (entrenamiento, validacion, prueba))
    y_tr, y_va, y_te = (p[OBJETIVO].to_numpy() for p in (entrenamiento, validacion, prueba))

    # El escalador se ajusta SOLO con entrenamiento (si no, habría fuga de información).
    escalador = StandardScaler().fit(x_tr)
    z_tr, z_va, z_te = (escalador.transform(x) for x in (x_tr, x_va, x_te))

    metricas: dict[str, dict] = {}
    idx_tmin = FEATURES.index("temp_min")

    # --- Línea base 1 (trivial): nunca avisa de helada -------------------------------
    metricas["trivial"] = evaluar(y_te, np.zeros_like(y_te))
    # --- Línea base 2 (simple, sin aprendizaje): si la mínima de hoy ya fue helada ----
    metricas["persistencia"] = evaluar(y_te, (x_te[:, idx_tmin] <= UMBRAL_HELADA_C).astype(int))

    # --- Línea base 3 (simple, con aprendizaje): regresión logística --------------------
    logistica = LogisticRegression(max_iter=1000).fit(z_tr, y_tr)
    umbral_lr, _ = elegir_umbral(y_va, logistica.predict_proba(z_va)[:, 1], recall_objetivo)
    p_lr = logistica.predict_proba(z_te)[:, 1]
    metricas["regresion_logistica"] = evaluar(y_te, (p_lr >= umbral_lr).astype(int), p_lr)
    metricas["regresion_logistica"]["umbral"] = umbral_lr

    # --- Red neuronal (MLP) ----------------------------------------------------------------
    n1 = max(int(y_tr.sum()), 1)
    peso_helada = float(min(max((len(y_tr) - n1) / n1, 1.0), 3.0))
    modelo = keras.Sequential(
        [
            layers.Input(shape=(z_tr.shape[1],)),
            layers.Dense(16, activation="relu"),
            layers.Dense(8, activation="relu"),
            layers.Dense(1, activation="sigmoid"),
        ]
    )
    modelo.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy", metrics=["accuracy"])
    parada = keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)
    historial = modelo.fit(
        z_tr,
        y_tr,
        validation_data=(z_va, y_va),  # validación CRONOLÓGICA, no validation_split aleatorio
        epochs=epocas,
        batch_size=64,
        class_weight={0: 1.0, 1: peso_helada},
        callbacks=[parada],
        verbose=verbose,
    )
    p_val = modelo.predict(z_va, verbose=0).ravel()
    umbral, criterio = elegir_umbral(y_va, p_val, recall_objetivo)
    p_te = modelo.predict(z_te, verbose=0).ravel()
    metricas["mlp"] = evaluar(y_te, (p_te >= umbral).astype(int), p_te)
    metricas["mlp"]["umbral"] = umbral

    # --- Guardado de artefactos ---------------------------------------------------------
    modelo.save(dir_modelos / NOMBRE_MODELO)
    joblib.dump(escalador, dir_modelos / NOMBRE_ESCALADOR)

    n_params = int(modelo.count_params())
    ficha = {
        "nombre": "Clasificador de heladas del Valle del Mantaro",
        "version": __version__,
        "fecha_entrenamiento": dt.datetime.now().isoformat(timespec="seconds"),
        "tarea": "Clasificación binaria: ¿la temperatura mínima de la próxima noche será <= 0 °C?",
        "definicion_helada": f"temp_min <= {UMBRAL_HELADA_C} °C (helada meteorológica, SENAMHI-FAO 2010)",
        "uso_previsto": "Apoyar la decisión de proteger cultivos en una noche. NO reemplaza los avisos oficiales de SENAMHI.",
        "arquitectura": {
            "tipo": "MLP (Keras Sequential)",
            "capas": ["Dense(16, relu)", "Dense(8, relu)", "Dense(1, sigmoid)"],
            "parametros": n_params,
            "perdida": "binary_crossentropy",
            "optimizador": "Adam(1e-3)",
            "peso_clase_helada": round(peso_helada, 2),
            "epocas_entrenadas": len(historial.history["loss"]),
        },
        "caracteristicas": FEATURES,
        "zonas": ZONAS,
        "datos": {
            "fuente": fuente,
            "declaracion": DECLARACION_DATOS.get(fuente, fuente),
            "filas_modelables": int(len(datos)),
            "rango_fechas": [str(datos["fecha"].min().date()), str(datos["fecha"].max().date())],
            "proporcion_helada": round(float(datos[OBJETIVO].mean()), 4),
        },
        "particion": {
            "tipo": "temporal (entrenamiento < validación < prueba), con hueco de 1 día",
            "entrenamiento": int(len(entrenamiento)),
            "validacion": int(len(validacion)),
            "prueba": int(len(prueba)),
            "escalador_ajustado_con": "solo entrenamiento",
        },
        "metrica_principal": {
            "nombre": "recall de la clase helada (y F2)",
            "justificacion": (
                "El error más costoso es el falso negativo (decir que no habrá helada y que ocurra: "
                "se pierde la cosecha). Accuracy engaña: un modelo que nunca avisa acierta ~77 %."
            ),
        },
        "umbral": {"valor": umbral, "criterio": criterio, "recall_objetivo_validacion": recall_objetivo},
        "metricas_prueba": metricas,
        "limitaciones": [
            "Si los datos son sintéticos, las métricas NO describen el mundo real.",
            "No modela heladas por advección (masas de aire polar) ni microclimas de cada chacra.",
            "Usa la temperatura mínima de hoy y condiciones simples del cielo y el viento.",
            "El nivel de riesgo es una estimación; no es una garantía ni un aviso oficial.",
        ],
        "entorno": {
            "python": platform.python_version(),
            "tensorflow": __import__("tensorflow").__version__,
            "numpy": np.__version__,
        },
    }
    (dir_modelos / NOMBRE_FICHA).write_text(json.dumps(ficha, ensure_ascii=False, indent=2), encoding="utf-8")

    if dir_docs is not None:
        _graficar(historial.history, metricas, Path(dir_docs))
    return ficha


def _resumen(ficha: dict) -> str:
    """Texto breve con la comparación de modelos para imprimir en consola."""
    lineas = [
        f"Datos: {ficha['datos']['declaracion']}",
        f"Filas: {ficha['datos']['filas_modelables']} | Helada: {ficha['datos']['proporcion_helada']:.1%}",
        f"Umbral elegido: {ficha['umbral']['valor']:.2f} ({ficha['umbral']['criterio']})",
        "",
        f"{'Modelo':<22}{'Recall':>8}{'Precisión':>11}{'F2':>7}{'Accuracy':>10}{'Falsos neg.':>13}",
    ]
    for nombre, m in ficha["metricas_prueba"].items():
        lineas.append(
            f"{nombre:<22}{m['recall']:>8.3f}{m['precision']:>11.3f}{m['f2']:>7.3f}{m['accuracy']:>10.3f}{m['fn']:>13d}"
        )
    return "\n".join(lineas)


def main() -> None:
    """Línea de comandos: entrena con el CSV sintético (por defecto) o con datos reales."""
    parser = argparse.ArgumentParser(description="Entrena el clasificador de heladas.")
    parser.add_argument("--datos", default=None, help="CSV de entrada (por defecto: sintético o real si existe)")
    parser.add_argument("--fuente", choices=["sintetico", "open-meteo"], default=None)
    parser.add_argument("--epocas", type=int, default=80)
    parser.add_argument("--recall-objetivo", type=float, default=0.90)
    args = parser.parse_args()

    if args.datos is None:
        args.datos = str(ARCHIVO_DATOS_REALES if ARCHIVO_DATOS_REALES.exists() else ARCHIVO_DATOS_SINTETICOS)
    ruta = Path(args.datos)
    if not ruta.exists():
        print(f"No existe {ruta}; se genera el dataset sintético de demostración.")
        ruta.parent.mkdir(parents=True, exist_ok=True)
        generar_sintetico().to_csv(ruta, index=False)
    fuente = args.fuente or ("open-meteo" if "real" in ruta.name or "openmeteo" in ruta.name else "sintetico")
    print(f"Entrenando con {ruta} (fuente: {fuente}) ...")
    ficha = entrenar(pd.read_csv(ruta), epocas=args.epocas, fuente=fuente, recall_objetivo=args.recall_objetivo)
    print(_resumen(ficha))
    print(f"\nArtefactos guardados en {DIR_MODELOS} y gráficas en {DIR_DOCS}")


if __name__ == "__main__":
    main()
