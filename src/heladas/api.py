"""API del modelo de heladas (FastAPI).

Es el «cable» entre la red neuronal y el chatbot: el chatbot NO calcula nada del
riesgo, solo consulta esta API. Si la API se apaga, el chatbot debe notarlo.

Endpoints:
    GET  /salud     -> estado del servicio y del modelo
    GET  /ficha     -> ficha del modelo (métricas, datos, limitaciones)
    POST /predecir  -> probabilidad de helada para la próxima noche
"""

from __future__ import annotations

import argparse
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, model_validator

from heladas.predictor import ModeloNoCargado, Predictor


class DatosEntrada(BaseModel):
    """Observación del día que consulta el chatbot."""

    zona: str = Field(..., description="Zona del Valle del Mantaro (p. ej. Huancayo)")
    temp_max: float = Field(..., ge=-30, le=40, description="Temperatura máxima de hoy (°C)")
    temp_min: float = Field(..., ge=-30, le=30, description="Temperatura mínima de hoy (°C)")
    nubosidad: float = Field(..., ge=0, le=100, description="Cielo cubierto (%)")
    viento: float = Field(..., ge=0, le=150, description="Viento medio (km/h)")
    mes: int = Field(..., ge=1, le=12, description="Mes del año (1 a 12)")

    @model_validator(mode="after")
    def _maxima_mayor_que_minima(self) -> "DatosEntrada":
        if self.temp_max < self.temp_min:
            raise ValueError("temp_max no puede ser menor que temp_min")
        return self


class RespuestaPrediccion(BaseModel):
    """Resultado del modelo."""

    probabilidad: float
    helada_probable: bool
    umbral: float
    nivel: str
    fuente_datos: str
    version_modelo: str


def crear_app(predictor: Predictor | None = None) -> FastAPI:
    """Crea la aplicación. Permite inyectar un ``Predictor`` (útil en las pruebas)."""
    modelo = predictor or Predictor()

    @asynccontextmanager
    async def ciclo_de_vida(_app: FastAPI):
        # Carga el modelo al arrancar: la primera consulta no debe pagar la carga de TensorFlow.
        try:
            modelo.cargar()
        except ModeloNoCargado as error:
            logging.getLogger("uvicorn.error").warning("Modelo no cargado al iniciar: %s", error)
        yield

    app = FastAPI(title="API de alerta de heladas - Valle del Mantaro", version="0.1.0", lifespan=ciclo_de_vida)

    @app.get("/salud")
    def salud() -> dict:
        try:
            ficha = modelo.ficha
        except ModeloNoCargado as error:
            return {"estado": "sin_modelo", "detalle": str(error)}
        return {
            "estado": "ok",
            "version_modelo": ficha["version"],
            "fuente_datos": ficha["datos"]["fuente"],
        }

    @app.get("/ficha")
    def ficha() -> dict:
        try:
            return modelo.ficha
        except ModeloNoCargado as error:
            raise HTTPException(status_code=503, detail=str(error)) from error

    @app.post("/predecir", response_model=RespuestaPrediccion)
    def predecir(entrada: DatosEntrada) -> dict:
        try:
            return modelo.predecir(
                entrada.zona,
                entrada.temp_max,
                entrada.temp_min,
                entrada.nubosidad,
                entrada.viento,
                entrada.mes,
            )
        except ModeloNoCargado as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

    return app


app = crear_app()


def main() -> None:
    """Levanta la API con uvicorn: ``python -m heladas.api``."""
    import uvicorn

    parser = argparse.ArgumentParser(description="Levanta la API del modelo de heladas.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--puerto", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.puerto)


if __name__ == "__main__":
    main()
