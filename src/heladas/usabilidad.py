"""Resumen de las pruebas de usuario (E6): tasa de éxito, tiempo y escala SUS.

Se llena ``evidencias/pruebas_usuarios.csv`` con una fila por persona ajena al grupo
(mínimo 5) y se ejecuta ``python -m heladas.usabilidad``.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import pandas as pd

from heladas.config import DIR_EVIDENCIAS

COLUMNAS_SUS = [f"sus_{i}" for i in range(1, 11)]
COLUMNAS_CSV = ["participante", "tarea_completada", "tiempo_s", *COLUMNAS_SUS, "comentarios"]


def puntaje_sus(respuestas: list[int]) -> float:
    """Puntaje SUS (0 a 100) de 10 respuestas en escala 1 a 5 (Brooke, 1996).

    Los ítems impares (1, 3, 5, 7, 9) suman ``respuesta - 1``; los pares (2, 4, 6, 8, 10)
    suman ``5 - respuesta``. El total se multiplica por 2.5.
    """
    if len(respuestas) != 10 or any(r not in (1, 2, 3, 4, 5) for r in respuestas):
        raise ValueError("SUS necesita 10 respuestas con valores de 1 a 5.")
    total = sum((r - 1) if i % 2 == 0 else (5 - r) for i, r in enumerate(respuestas))
    return total * 2.5


def resumir(ruta_csv: Path | str) -> dict:
    """Resume las pruebas de usuario de un CSV con ``COLUMNAS_CSV``."""
    df = pd.read_csv(ruta_csv)
    faltan = [c for c in COLUMNAS_CSV if c not in df.columns]
    if faltan:
        raise ValueError(f"Faltan columnas en el CSV: {faltan}")
    df = df.dropna(subset=["tarea_completada", "tiempo_s", *COLUMNAS_SUS])
    if df.empty:
        raise ValueError("El CSV no tiene filas completas.")
    puntajes = [puntaje_sus([int(x) for x in fila]) for fila in df[COLUMNAS_SUS].to_numpy()]
    return {
        "personas": int(len(df)),
        "tasa_exito": round(float(df["tarea_completada"].mean()), 3),
        "tiempo_mediano_s": round(float(statistics.median(df["tiempo_s"])), 1),
        "sus_promedio": round(statistics.mean(puntajes), 1),
        "sus_por_persona": [round(p, 1) for p in puntajes],
        "cumple_minimo_5_personas": bool(len(df) >= 5),
    }


def main() -> None:
    """Resume ``evidencias/pruebas_usuarios.csv`` y guarda ``evidencias/resumen_usabilidad.json``."""
    ruta = DIR_EVIDENCIAS / "pruebas_usuarios.csv"
    if not ruta.exists():
        raise SystemExit(f"No existe {ruta}. Copie la plantilla y llene una fila por persona.")
    resumen = resumir(ruta)
    (DIR_EVIDENCIAS / "resumen_usabilidad.json").write_text(
        json.dumps(resumen, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(resumen, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
