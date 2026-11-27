# API RESTful de IA con FastAPI

En este proyecto desarrollamos una API con Python y FastAPI para trabajar con tres algoritmos que vimos en la materia de Fundamentos de Inteligencia Artificial. Cada algoritmo tiene su propio endpoint POST:

| Endpoint | Algoritmo | Tipo |
|---|---|---|
| `POST /genetico` | Algoritmo Genético: reconstrucción de un mensaje oculto | Búsqueda / optimización |
| `POST /arbol_decision` | Árbol de Decisión: clasificación de riesgo cardiaco | Aprendizaje supervisado |
| `POST /cluster` | K-Means: segmentación de datos | Aprendizaje no supervisado |

Todas las respuestas (incluidos los errores) se devuelven exclusivamente en formato **JSON**.

## Integrantes

| Nombre | Matrícula |
|---|---|
| Carlos Aguilar Flores | 0210376 |
| Christian Alejandro Aguila Mastranzo | 0210048 |

## Arquitectura

```
proyecto_final_ia/
├── main.py            # Aquí se inicia FastAPI y se crean las rutas
├── models.py          # Modelos y validaciones
├── services.py        # Funciones de los tres algoritmos
├── requirements.txt   # Dependencias del proyecto
└── README.md          # Este archivo
```

* **`main.py`** declara todas las rutas directamente sobre `app` (no hay routers ni submódulos). Cada endpoint
  solo recibe la petición validada, llama a `services.py` y devuelve el modelo de respuesta.
* **`models.py`** concentra toda la validación. Los modelos de entrada usan `strict=True` (no hay conversiones
  implícitas: `"55"` no se acepta como entero) y `extra="forbid"` (se rechazan campos desconocidos).
  Cualquier violación produce un **HTTP 422** con un JSON estructurado.
* **`services.py`** no depende de FastAPI: recibe tipos básicos y devuelve diccionarios con tipos nativos de
  Python, por lo que se serializan a JSON sin errores.

## Requisitos e instalación

La actividad solicita Python 3.10 o superior. Nosotros realizamos las pruebas con Python 3.14.2. No se ha comprobado la instalación en otras versiones.

```bash
# 1. (Opcional, recomendado) crear y activar un entorno virtual
python -m venv venv
.\venv\Scripts\Activate.ps1        # Windows PowerShell

# 2. Instalar dependencias
python -m pip install -r requirements.txt
```

Entorno utilizado en las pruebas: Python 3.14.2, FastAPI 0.135.3, Uvicorn 0.44.0, Pydantic 2.12.5, NumPy 2.5.5 y scikit-learn 1.9.1.

## Ejecución

```bash
python -m uvicorn main:app --reload --port 8000
```

Al iniciar, la API entrena el árbol de decisión una sola vez (no en cada petición).
La documentación interactiva **Swagger UI** queda disponible en:

**http://localhost:8000/docs** (también `http://localhost:8000/redoc`)

Cada endpoint trae un ejemplo válido precargado: basta con abrirlo, pulsar *Try it out* y *Execute*.

---

## Endpoints

### 1. `POST /genetico` — Algoritmo Genético

Reconstruye un mensaje oculto a partir de cadenas aleatorias.

| Campo | Tipo | Validación |
|---|---|---|
| `mensaje_oculto` | `str` | 1 a 200 caracteres |
| `tam_poblacion` | `int` | `> 10` y `<= 500` |
| `max_generaciones` | `int` | `> 1` y `<= 1000` |
| `prob_cruce` | `float` | `0.0` a `1.0` |
| `prob_mutacion` | `float` | `0.0` a `0.5` |

```bash
curl -X POST http://localhost:8000/genetico \
  -H "Content-Type: application/json" \
  -d '{"mensaje_oculto":"HOLA","tam_poblacion":30,"max_generaciones":100,"prob_cruce":0.8,"prob_mutacion":0.1}'
```

```json
{
  "estado": "exitoso",
  "mensaje_oculto_objetivo": "HOLA",
  "solucion_obtenida": "HOLA",
  "aptitud_alcanzada": 4,
  "generaciones_ejecutadas": 84,
  "convergencia": true
}
```

La respuesta anterior es un extracto de la prueba realizada. La respuesta completa también incluye `historial_fitness_max`, con 84 valores numéricos (uno por generación).

**Cómo funciona** (`services.py`):

* **Genes:** caracteres ASCII imprimibles más letras acentuadas del español (si el mensaje trae otro carácter, se agrega al alfabeto).
* **Aptitud (fitness):** número de caracteres que coinciden con el objetivo en su posición (máximo = longitud del mensaje).
* **Selección:** torneo de 3 participantes.
* **Cruce:** de un punto, aplicado con probabilidad `prob_cruce`.
* **Mutación:** con probabilidad `prob_mutacion` se reemplaza un gen al azar de cada hijo.
* **Elitismo:** el mejor individuo pasa intacto a la siguiente generación, por eso `historial_fitness_max` nunca disminuye.
* `convergencia` es `true` si se reconstruyó el mensaje completo antes de agotar `max_generaciones`; si no, se devuelve la mejor solución encontrada.
* `historial_fitness_max` tiene exactamente una entrada por cada generación ejecutada.

### 2. `POST /arbol_decision` — Árbol de Decisión

Clasifica el riesgo cardiaco usando el árbol de decisión de la práctica.

| Campo | Tipo | Validación |
|---|---|---|
| `edad` | `int` | `18` a `100` |
| `presion_sistolica` | `int` | `80` a `220` |
| `colesterol` | `int` | `100` a `500` |
| `frecuencia_max` | `int` | `60` a `220` |
| `angina_ejercicio` | `int` | `0` o `1` |

```bash
curl -X POST http://localhost:8000/arbol_decision \
  -H "Content-Type: application/json" \
  -d '{"edad":55,"presion_sistolica":145,"colesterol":240,"frecuencia_max":130,"angina_ejercicio":1}'
```

```json
{
  "estado": "exitoso",
  "paciente_evaluado": {
    "edad": 55, "presion_sistolica": 145, "colesterol": 240,
    "frecuencia_max": 130, "angina_ejercicio": 1
  },
  "clase_predicha": 1,
  "diagnostico_texto": "Riesgo de Afección Cardiaca Detectado",
  "probabilidad_riesgo": 1.0,
  "nivel_riesgo": "Alto"
}
```

**Modelo:** es el árbol **podado** de la práctica "Clasificador de afecciones cardiacas":
`DecisionTreeClassifier(criterion="entropy", max_depth=3, min_samples_leaf=5, random_state=10)`, entrenado con la
partición estratificada 80/20 (semilla 10) del conjunto `dataset_cardiaco_simulado.csv` (300 pacientes sintéticos).
Reproduce los resultados de la práctica: 82.08 % de exactitud en entrenamiento y 68.33 % en pruebas.

* `clase_predicha`: `0` = Sano, `1` = Cardiopatía. `probabilidad_riesgo` es la probabilidad de la clase 1 (`predict_proba`).
* `nivel_riesgo`: **Bajo** (< 0.33), **Medio** (0.33 a < 0.66) y **Alto** (≥ 0.66). *Medio* representa la zona de
  incertidumbre del modelo, por lo que puede aparecer con cualquiera de las dos clases.
* Al ser un árbol de profundidad 3 (8 hojas), la probabilidad solo puede tomar unos pocos valores distintos.
* El orden de las variables en la predicción es el mismo que en el entrenamiento.
* El dataset está **incrustado al final de `services.py`** para respetar la estructura de archivos exigida
  (no se requiere archivo externo ni pandas).

> **Aviso:** los datos son sintéticos y el modelo es didáctico; no sustituye un diagnóstico médico.

### 3. `POST /cluster` — Clustering K-Means

Agrupa una matriz de puntos en `k_clusters` grupos.

| Campo | Tipo | Validación |
|---|---|---|
| `k_clusters` | `int` | `2` a `10` |
| `max_iteraciones` | `int` | `> 5` y `<= 500` |
| `datos` | `List[List[float]]` | 1 a 10 000 muestras; matriz **rectangular**, valores finitos y **al menos `k_clusters` muestras** |

```bash
curl -X POST http://localhost:8000/cluster \
  -H "Content-Type: application/json" \
  -d '{"k_clusters":3,"max_iteraciones":100,"datos":[[25,60],[26.5,58],[24,62.5],[80,15],[82,14],[79.5,16.5],[55,40],[56,41.5],[54,39]]}'
```

```json
{
  "estado": "exitoso",
  "k_utilizado": 3,
  "num_muestras": 9,
  "centroides_finales": [[80.5, 15.1667], [55.0, 40.1667], [25.1667, 60.1667]],
  "etiquetas_asignadas": [2, 2, 2, 0, 0, 0, 1, 1, 1],
  "inercia_wcss": 25.1667
}
```

**Implementación:** K-Means desde cero con NumPy, tal como en la práctica (inicialización aleatoria de centroides,
asignación por distancia euclidiana, recálculo por promedio, convergencia por tolerancia `1e-4` o por `max_iteraciones`).
Se ejecuta 10 veces con inicializaciones distintas y se conserva la corrida de menor inercia. Las etiquetas se
calculan con los centroides finales, de modo que etiquetas e inercia son consistentes. Los datos pueden tener
cualquier número de atributos. En el conjunto de la práctica (300 clientes, 4 grupos) la inercia coincide con la de
`sklearn.cluster.KMeans`.

* `inercia_wcss` es la suma de distancias cuadráticas de cada punto a su centroide (*Within-Cluster Sum of Squares*).
* Con semilla fija (20), la misma entrada produce siempre la misma salida.

---

## Prueba adicional de K-Means

En Swagger se probó también una matriz de tres atributos por muestra:

```json
{"k_clusters":2,"max_iteraciones":100,"datos":[[10,20,30],[11,21,31],[12,22,32],[80,90,100],[81,91,101],[82,92,102]]}
```

La API respondió HTTP 200 con centroides `[11,21,31]` y `[81,91,101]`, etiquetas `[0,0,0,1,1,1]` e inercia WCSS de 12.

## Manejo de errores (HTTP 422)

Cualquier parámetro fuera de rango, de tipo incorrecto, faltante o desconocido devuelve **HTTP 422** con JSON:

```bash
curl -X POST http://localhost:8000/genetico -H "Content-Type: application/json" \
  -d '{"mensaje_oculto":"HOLA","tam_poblacion":5,"max_generaciones":50,"prob_cruce":0.8,"prob_mutacion":0.9}'
```

```json
{
  "estado": "error",
  "mensaje": "Parámetros de entrada inválidos",
  "errores": [
    {"campo": "tam_poblacion", "mensaje": "Input should be greater than 10", "tipo": "greater_than"},
    {"campo": "prob_mutacion", "mensaje": "Input should be less than or equal to 0.5", "tipo": "less_than_equal"}
  ]
}
```

Otros casos cubiertos: `"edad": "55"` (texto en lugar de entero), `"edad": 55.5`, `angina_ejercicio: 2`,
campos extra, `datos` vacío, filas de distinta longitud y menos muestras que `k_clusters`.

## Pruebas realizadas

Probamos los tres endpoints desde Swagger y obtuvimos HTTP 200. También enviamos datos incorrectos y comprobamos que devolvieran HTTP 422.

Para comprobar que K-Means no está limitado a dos dimensiones, enviamos estos datos:

```json
{
  "k_clusters": 2,
  "max_iteraciones": 100,
  "datos": [[10,20,30],[11,21,31],[12,22,32],[80,90,100],[81,91,101],[82,92,102]]
}
```

El resultado fue:

```json
{
  "estado": "exitoso",
  "k_utilizado": 2,
  "num_muestras": 6,
  "centroides_finales": [[11,21,31],[81,91,101]],
  "etiquetas_asignadas": [0,0,0,1,1,1],
  "inercia_wcss": 12
}
```

## Reproducibilidad

El algoritmo genético (semilla 42), el entrenamiento del árbol (semilla 10) y K-Means (semilla 20) usan semillas fijas,
por lo que una misma petición devuelve siempre la misma respuesta.

## Demostración en vivo

1. `python -m uvicorn main:app --reload --port 8000`
2. Abrir **http://localhost:8000/docs**
3. Probar en orden `/genetico`, `/arbol_decision` y `/cluster` con *Try it out*, y luego un valor inválido
   (por ejemplo `tam_poblacion = 5`) para mostrar el error 422.

## Flujo de trabajo en Git

Para la entrega, cada integrante debe registrar sus aportaciones reales mediante commits en el repositorio.
