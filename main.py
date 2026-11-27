# Aqui se crean las rutas de la API.
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

import services
from models import (
    ArbolDecisionRequest,
    ArbolDecisionResponse,
    ClusterRequest,
    ClusterResponse,
    ErrorValidacionResponse,
    GeneticoRequest,
    GeneticoResponse,
)


@asynccontextmanager
async def ciclo_de_vida(_: FastAPI):
    # Al arrancar, entrena el árbol de decisión una sola vez (no en cada petición).
    services.obtener_modelo_arbol()
    yield


app = FastAPI(
    title="API RESTful de Inteligencia Artificial",
    description=(
        "Backend en FastAPI que expone tres algoritmos vistos en el curso de "
        "Fundamentos de Inteligencia Artificial: **Algoritmo Genético**, "
        "**Árbol de Decisión** (aprendizaje supervisado) y **K-Means** "
        "(aprendizaje no supervisado). Todas las respuestas son JSON."
    ),
    version="1.0.0",
    lifespan=ciclo_de_vida,
)

# Documentación del error 422 en Swagger (el formato lo produce el manejador de abajo).
RESPUESTA_422 = {
    "model": ErrorValidacionResponse,
    "description": "Parámetros de entrada inválidos.",
}


@app.exception_handler(RequestValidationError)
async def manejar_error_de_validacion(_: Request, exc: RequestValidationError):
    # Convierte los errores de Pydantic en un JSON claro con HTTP 422.
    errores = []
    for error in exc.errors():
        ruta = []
        for parte in error["loc"]:
            if parte != "body":
                ruta.append(str(parte))
        errores.append({
            "campo": ".".join(ruta) if ruta else "body",
            "mensaje": error["msg"],
            "tipo": error["type"],
        })
    return JSONResponse(
        status_code=422,
        content={
            "estado": "error",
            "mensaje": "Parámetros de entrada inválidos",
            "errores": errores,
        },
    )


@app.post(
    "/genetico",
    response_model=GeneticoResponse,
    responses={422: RESPUESTA_422},
    tags=["Algoritmo Genético"],
    summary="Reconstruye un mensaje oculto con un algoritmo genético",
)
def genetico(datos: GeneticoRequest) -> GeneticoResponse:
    resultado = services.ejecutar_algoritmo_genetico(
        mensaje_objetivo=datos.mensaje_oculto,
        tam_poblacion=datos.tam_poblacion,
        max_generaciones=datos.max_generaciones,
        prob_cruce=datos.prob_cruce,
        prob_mutacion=datos.prob_mutacion,
    )
    return GeneticoResponse(**resultado)


@app.post(
    "/arbol_decision",
    response_model=ArbolDecisionResponse,
    responses={422: RESPUESTA_422},
    tags=["ML Supervisado"],
    summary="Clasifica el riesgo cardiaco de un paciente con un árbol de decisión",
)
def arbol_decision(datos: ArbolDecisionRequest) -> ArbolDecisionResponse:
    resultado = services.clasificar_paciente(
        edad=datos.edad,
        presion_sistolica=datos.presion_sistolica,
        colesterol=datos.colesterol,
        frecuencia_max=datos.frecuencia_max,
        angina_ejercicio=datos.angina_ejercicio,
    )
    return ArbolDecisionResponse(**resultado)


@app.post(
    "/cluster",
    response_model=ClusterResponse,
    responses={422: RESPUESTA_422},
    tags=["ML No Supervisado"],
    summary="Segmenta una matriz de datos con K-Means",
)
def cluster(datos: ClusterRequest) -> ClusterResponse:
    resultado = services.ejecutar_kmeans(
        datos=datos.datos,
        k_clusters=datos.k_clusters,
        max_iteraciones=datos.max_iteraciones,
    )
    return ClusterResponse(**resultado)
