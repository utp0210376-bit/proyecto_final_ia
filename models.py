# Modelos para validar los datos que recibe y devuelve la API.
import math
from typing import List

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator

# Configuración común para todos los modelos de entrada.
_CONFIG_ENTRADA = dict(strict=True, extra="forbid")


# 1. ALGORITMO GENÉTICO  (POST /genetico)
class GeneticoRequest(BaseModel):
    model_config = ConfigDict(
        **_CONFIG_ENTRADA,
        json_schema_extra={
            "examples": [
                {
                    "mensaje_oculto": "IA EVOLUTIVA 2026",
                    "tam_poblacion": 100,
                    "max_generaciones": 500,
                    "prob_cruce": 0.8,
                    "prob_mutacion": 0.1,
                }
            ]
        },
    )

    mensaje_oculto: str = Field(
        ..., min_length=1, max_length=200,
        description="Mensaje objetivo que el algoritmo genético debe reconstruir.",
    )
    tam_poblacion: int = Field(
        ..., gt=10, le=500,
        description="Número de individuos de la población (mayor que 10 y hasta 500).",
    )
    max_generaciones: int = Field(
        ..., gt=1, le=1000,
        description="Número máximo de generaciones a ejecutar (mayor que 1 y hasta 1000).",
    )
    prob_cruce: float = Field(
        ..., ge=0.0, le=1.0,
        description="Probabilidad de cruce entre dos padres (0 a 1).",
    )
    prob_mutacion: float = Field(
        ..., ge=0.0, le=0.5,
        description="Probabilidad de mutación por individuo (0 a 0.5).",
    )


class GeneticoResponse(BaseModel):
    estado: str = Field(..., examples=["exitoso"])
    mensaje_oculto_objetivo: str = Field(..., examples=["IA EVOLUTIVA 2026"])
    solucion_obtenida: str = Field(..., examples=["IA EVOLUTIVA 2026"])
    aptitud_alcanzada: int = Field(..., description="Caracteres correctos del mejor individuo.")
    generaciones_ejecutadas: int
    convergencia: bool = Field(..., description="True si se reconstruyó el mensaje completo.")
    historial_fitness_max: List[int] = Field(
        ..., description="Mejor aptitud de cada generación ejecutada."
    )


# 2. ML SUPERVISADO - ÁRBOL DE DECISIÓN  (POST /arbol_decision)
class ArbolDecisionRequest(BaseModel):
    model_config = ConfigDict(
        **_CONFIG_ENTRADA,
        json_schema_extra={
            "examples": [
                {
                    "edad": 55,
                    "presion_sistolica": 145,
                    "colesterol": 240,
                    "frecuencia_max": 130,
                    "angina_ejercicio": 1,
                }
            ]
        },
    )

    edad: int = Field(..., ge=18, le=100, description="Edad del paciente en años.")
    presion_sistolica: int = Field(..., ge=80, le=220, description="Presión sistólica (mmHg).")
    colesterol: int = Field(..., ge=100, le=500, description="Colesterol sérico (mg/dl).")
    frecuencia_max: int = Field(..., ge=60, le=220, description="Frecuencia cardiaca máxima (lpm).")
    angina_ejercicio: int = Field(
        ..., ge=0, le=1, description="Angina inducida por ejercicio: 0 = no, 1 = sí."
    )


class PacienteEvaluado(BaseModel):
    edad: int
    presion_sistolica: int
    colesterol: int
    frecuencia_max: int
    angina_ejercicio: int


class ArbolDecisionResponse(BaseModel):
    estado: str = Field(..., examples=["exitoso"])
    paciente_evaluado: PacienteEvaluado
    clase_predicha: int = Field(..., description="0 = Sano, 1 = Cardiopatía.")
    diagnostico_texto: str
    probabilidad_riesgo: float = Field(..., ge=0.0, le=1.0)
    nivel_riesgo: str = Field(..., examples=["Alto"], description="Bajo, Medio o Alto.")


# 3. ML NO SUPERVISADO - CLUSTERING K-MEANS  (POST /cluster)
class ClusterRequest(BaseModel):
    model_config = ConfigDict(
        **_CONFIG_ENTRADA,
        json_schema_extra={
            "examples": [
                {
                    "k_clusters": 3,
                    "max_iteraciones": 100,
                    "datos": [
                        [25.0, 60.0], [26.5, 58.0], [24.0, 62.5],
                        [80.0, 15.0], [82.0, 14.0], [79.5, 16.5],
                        [55.0, 40.0], [56.0, 41.5], [54.0, 39.0],
                    ],
                }
            ]
        },
    )

    k_clusters: int = Field(..., ge=2, le=10, description="Número de clusters (2 a 10).")
    max_iteraciones: int = Field(
        ..., gt=5, le=500, description="Iteraciones máximas (mayor que 5 y hasta 500)."
    )
    datos: List[List[float]] = Field(
        ..., min_length=1, max_length=10000,
        description="Matriz de puntos: cada elemento es una muestra con sus atributos numéricos.",
    )

    @field_validator("datos")
    @classmethod
    def validar_matriz_de_datos(cls, datos: List[List[float]], info: ValidationInfo):
        """La matriz debe ser rectangular, finita y tener al menos K muestras."""
        n_atributos = len(datos[0])
        if n_atributos == 0:
            raise ValueError("Las muestras de 'datos' no pueden estar vacías.")
        for i, fila in enumerate(datos):
            if len(fila) != n_atributos:
                raise ValueError(
                    f"'datos' debe ser rectangular: la muestra {i} tiene {len(fila)} "
                    f"atributos y se esperaban {n_atributos}."
                )
            if not all(math.isfinite(v) for v in fila):
                raise ValueError(f"La muestra {i} contiene valores no finitos (NaN o infinito).")
        k = info.data.get("k_clusters")   # solo está si k_clusters pasó su propia validación
        if k is not None and len(datos) < k:
            raise ValueError(
                f"Se necesitan al menos {k} muestras para formar {k} clusters, "
                f"pero 'datos' tiene {len(datos)}."
            )
        return datos


class ClusterResponse(BaseModel):
    estado: str = Field(..., examples=["exitoso"])
    k_utilizado: int
    num_muestras: int
    centroides_finales: List[List[float]]
    etiquetas_asignadas: List[int]
    inercia_wcss: float = Field(..., description="Suma de distancias cuadráticas intra-cluster (WCSS).")


# Respuesta estructurada para errores de validación (HTTP 422)
class DetalleErrorValidacion(BaseModel):
    campo: str = Field(..., examples=["tam_poblacion"])
    mensaje: str = Field(..., examples=["Input should be greater than 10"])
    tipo: str = Field(..., examples=["greater_than"])


class ErrorValidacionResponse(BaseModel):
    estado: str = Field(..., examples=["error"])
    mensaje: str = Field(..., examples=["Parámetros de entrada inválidos"])
    errores: List[DetalleErrorValidacion]
