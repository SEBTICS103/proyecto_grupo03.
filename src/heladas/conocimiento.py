"""Base de conocimiento (FAQ con fuentes) y catálogo de cultivos/etapas.

El chatbot responde preguntas generales SOLO con lo que está en ``datos/conocimiento.json``.
Si no hay coincidencia, admite que no sabe y deriva: no inventa.
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

from heladas.config import ARCHIVO_CONOCIMIENTO, ARCHIVO_CULTIVOS


def normalizar(texto: str) -> str:
    """Minúsculas, sin tildes ni signos raros, con espacios simples."""
    texto = texto.replace("−", "-").replace("–", "-")
    descompuesto = unicodedata.normalize("NFD", texto.lower())
    sin_tildes = "".join(c for c in descompuesto if unicodedata.category(c) != "Mn")
    sin_tildes = re.sub(r"[^\w\s\-.,%°/]", " ", sin_tildes)
    return re.sub(r"\s+", " ", sin_tildes).strip()


def cargar_conocimiento(ruta: Path | str = ARCHIVO_CONOCIMIENTO) -> list[dict]:
    """Carga las entradas de la FAQ."""
    datos = json.loads(Path(ruta).read_text(encoding="utf-8"))
    return datos["entradas"]


def cargar_cultivos(ruta: Path | str = ARCHIVO_CULTIVOS) -> dict:
    """Carga el catálogo de cultivos y etapas."""
    return json.loads(Path(ruta).read_text(encoding="utf-8"))


def buscar(consulta: str, entradas: list[dict]) -> tuple[dict | None, int]:
    """Busca la entrada de la FAQ que mejor coincide con la consulta.

    Puntaje: por cada frase clave contenida en la consulta suma tantos puntos como palabras
    tiene la frase (las frases largas pesan más). Se exige un puntaje mínimo de 1.

    Returns:
        (entrada, puntaje); ``(None, 0)`` si no hay coincidencia.
    """
    q = normalizar(consulta)
    mejor, mejor_puntaje = None, 0
    for entrada in entradas:
        puntaje = 0
        for frase in entrada["palabras_clave"]:
            f = normalizar(frase)
            if re.search(rf"\b{re.escape(f)}\b", q):
                puntaje += len(f.split())
        if puntaje > mejor_puntaje:
            mejor, mejor_puntaje = entrada, puntaje
    return mejor, mejor_puntaje
