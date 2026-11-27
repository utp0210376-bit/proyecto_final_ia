# Funciones de los algoritmos y datos para entrenar el arbol.
import csv
import io
from functools import lru_cache
from typing import Dict, List

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


# 1. ALGORITMO GENÉTICO
SEMILLA_GENETICO = 42   # semilla fija: la misma solicitud produce el mismo resultado
TAM_TORNEO = 3          # participantes en cada torneo de selección

# Genes posibles: caracteres ASCII imprimibles + letras con acento y signos del español.
# Si el mensaje trae algún carácter fuera de este conjunto, se añade al alfabeto.
_ALFABETO_BASE = "".join(chr(c) for c in range(32, 127)) + "áéíóúüñÁÉÍÓÚÜÑ¿¡"


def _calcular_aptitud(poblacion: np.ndarray, objetivo: np.ndarray) -> np.ndarray:
    # Aptitud = número de caracteres que coinciden con el objetivo en su posición.
    return (poblacion == objetivo).sum(axis=1)


def _seleccion_torneo(poblacion: np.ndarray, aptitud: np.ndarray,
                      cantidad: int, rng: np.random.Generator) -> np.ndarray:
    # Selecciona 'cantidad' padres: gana el de mayor aptitud de entre TAM_TORNEO al azar.
    candidatos = rng.integers(0, len(poblacion), size=(cantidad, TAM_TORNEO))
    ganadores = candidatos[np.arange(cantidad), np.argmax(aptitud[candidatos], axis=1)]
    return poblacion[ganadores]


def _siguiente_generacion(poblacion: np.ndarray, aptitud: np.ndarray,
                          prob_cruce: float, prob_mutacion: float,
                          n_alfabeto: int, rng: np.random.Generator) -> np.ndarray:
    # Elitismo + selección por torneo + cruce de un punto + mutación de un gen.
    n_individuos, n_genes = poblacion.shape
    elite = poblacion[int(np.argmax(aptitud))].copy()   # el mejor pasa intacto
    n_hijos = n_individuos - 1

    padres1 = _seleccion_torneo(poblacion, aptitud, n_hijos, rng)
    padres2 = _seleccion_torneo(poblacion, aptitud, n_hijos, rng)

    # Cruce de un punto: con probabilidad prob_cruce el hijo toma la cola del padre 2.
    hijos = padres1.copy()
    if n_genes > 1:
        se_cruzan = rng.random(n_hijos) < prob_cruce
        puntos_corte = rng.integers(1, n_genes, size=n_hijos)
        es_cola = np.arange(n_genes)[None, :] >= puntos_corte[:, None]
        hijos = np.where(es_cola & se_cruzan[:, None], padres2, padres1)

    # Mutación: con probabilidad prob_mutacion se reemplaza un gen al azar por otro.
    muta = np.nonzero(rng.random(n_hijos) < prob_mutacion)[0]
    posiciones = rng.integers(0, n_genes, size=n_hijos)
    nuevos_genes = rng.integers(0, n_alfabeto, size=n_hijos)
    hijos[muta, posiciones[muta]] = nuevos_genes[muta]

    return np.vstack([elite, hijos])


def ejecutar_algoritmo_genetico(mensaje_objetivo: str, tam_poblacion: int,
                                max_generaciones: int, prob_cruce: float,
                                prob_mutacion: float) -> Dict:
    # Reconstruye 'mensaje_objetivo' evolucionando una población de cadenas aleatorias.
    rng = np.random.default_rng(SEMILLA_GENETICO)

    alfabeto = _ALFABETO_BASE + "".join(sorted(set(mensaje_objetivo) - set(_ALFABETO_BASE)))
    indice = {caracter: i for i, caracter in enumerate(alfabeto)}
    objetivo = np.array([indice[c] for c in mensaje_objetivo])
    n_genes = len(objetivo)

    poblacion = rng.integers(0, len(alfabeto), size=(tam_poblacion, n_genes))

    historial: List[int] = []
    mejor_aptitud = -1
    mejor_individuo = poblacion[0]
    convergencia = False

    for generacion in range(1, max_generaciones + 1):
        aptitud = _calcular_aptitud(poblacion, objetivo)
        i_mejor = int(np.argmax(aptitud))
        historial.append(int(aptitud[i_mejor]))

        if aptitud[i_mejor] > mejor_aptitud:
            mejor_aptitud = int(aptitud[i_mejor])
            mejor_individuo = poblacion[i_mejor].copy()

        if mejor_aptitud == n_genes:          # mensaje reconstruido por completo
            convergencia = True
            break
        if generacion == max_generaciones:    # se agotó el presupuesto de generaciones
            break

        poblacion = _siguiente_generacion(
            poblacion, aptitud, prob_cruce, prob_mutacion, len(alfabeto), rng
        )

    return {
        "estado": "exitoso",
        "mensaje_oculto_objetivo": mensaje_objetivo,
        "solucion_obtenida": "".join(alfabeto[g] for g in mejor_individuo),
        "aptitud_alcanzada": int(mejor_aptitud),
        "generaciones_ejecutadas": len(historial),
        "convergencia": convergencia,
        "historial_fitness_max": historial,
    }


# 2. ÁRBOL DE DECISIÓN (clasificación de riesgo cardiaco)
SEMILLA_ARBOL = 10
ATRIBUTOS = ["Edad", "PresionSistolica", "Colesterol", "FrecuenciaMax", "AnginaEjercicio"]
COLUMNA_OBJETIVO = "DiagnosticoCardiopatia"

# Umbrales para traducir la probabilidad de riesgo a un nivel cualitativo.
# "Medio" representa la zona de incertidumbre del modelo (alrededor de 0.5).
UMBRAL_NIVEL_BAJO = 0.33
UMBRAL_NIVEL_ALTO = 0.66


def _cargar_dataset():
    # Lee el CSV incrustado y devuelve (X, y) como arreglos de NumPy.
    lector = csv.DictReader(io.StringIO(_DATASET_CSV.strip()))
    X, y = [], []
    for fila in lector:
        X.append([float(fila[columna]) for columna in ATRIBUTOS])
        y.append(int(fila[COLUMNA_OBJETIVO]))
    return np.array(X), np.array(y)


@lru_cache(maxsize=1)
def obtener_modelo_arbol() -> DecisionTreeClassifier:
    # Entrena (una sola vez) el árbol podado de la práctica y lo guarda en caché.
    X, y = _cargar_dataset()
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEMILLA_ARBOL
    )
    modelo = DecisionTreeClassifier(
        random_state=SEMILLA_ARBOL, criterion="entropy", max_depth=3, min_samples_leaf=5
    )
    modelo.fit(X_train, y_train)
    return modelo


def _nivel_de_riesgo(probabilidad: float) -> str:
    if probabilidad < UMBRAL_NIVEL_BAJO:
        return "Bajo"
    if probabilidad < UMBRAL_NIVEL_ALTO:
        return "Medio"
    return "Alto"


def clasificar_paciente(edad: int, presion_sistolica: int, colesterol: int,
                        frecuencia_max: int, angina_ejercicio: int) -> Dict:
    # Predice con el árbol entrenado si el paciente es propenso a una afección cardiaca.
    modelo = obtener_modelo_arbol()
    # El orden de las columnas debe ser el mismo que el del entrenamiento (ATRIBUTOS).
    paciente = np.array([[edad, presion_sistolica, colesterol, frecuencia_max, angina_ejercicio]],
                        dtype=float)

    clase = int(modelo.predict(paciente)[0])
    columna_riesgo = list(modelo.classes_).index(1)
    probabilidad = float(modelo.predict_proba(paciente)[0][columna_riesgo])

    if clase == 1:
        diagnostico = "Riesgo de Afección Cardiaca Detectado"
    else:
        diagnostico = "Sin Riesgo de Afección Cardiaca Detectado"

    return {
        "estado": "exitoso",
        "paciente_evaluado": {
            "edad": edad,
            "presion_sistolica": presion_sistolica,
            "colesterol": colesterol,
            "frecuencia_max": frecuencia_max,
            "angina_ejercicio": angina_ejercicio,
        },
        "clase_predicha": clase,
        "diagnostico_texto": diagnostico,
        "probabilidad_riesgo": round(probabilidad, 4),
        "nivel_riesgo": _nivel_de_riesgo(probabilidad),
    }


# 3. K-MEANS (clustering no supervisado, implementado desde cero)
SEMILLA_KMEANS = 20
TOLERANCIA = 1e-4
N_REINICIOS = 10   # se ejecuta varias veces y se conserva la corrida de menor inercia


def _inicializar_centroides(X: np.ndarray, K: int, rng: np.random.Generator) -> np.ndarray:
    # K centroides iniciales: K puntos distintos tomados al azar del conjunto.
    indices = rng.choice(X.shape[0], K, replace=False)
    return X[indices].copy()


def _asignar_cluster(X: np.ndarray, centroides: np.ndarray) -> np.ndarray:
    # Asigna cada punto al centroide más cercano (distancia euclidiana).
    distancias = np.linalg.norm(X[:, np.newaxis, :] - centroides[np.newaxis, :, :], axis=2)
    return np.argmin(distancias, axis=1)


def _recalcular_centroides(X: np.ndarray, etiquetas: np.ndarray, K: int,
                           rng: np.random.Generator) -> np.ndarray:
    # Cada centroide pasa a ser el promedio de sus puntos (si se vacía, se reubica al azar).
    nuevos = np.zeros((K, X.shape[1]))
    for k in range(K):
        puntos = X[etiquetas == k]
        if len(puntos) > 0:
            nuevos[k] = puntos.mean(axis=0)
        else:
            nuevos[k] = X[rng.integers(0, len(X))]
    return nuevos


def _calcular_inercia(X: np.ndarray, centroides: np.ndarray, etiquetas: np.ndarray) -> float:
    # WCSS: suma de las distancias cuadráticas de cada punto a su centroide.
    inercia = 0.0
    for k in range(len(centroides)):
        puntos = X[etiquetas == k]
        if len(puntos) > 0:
            inercia += float(np.sum((puntos - centroides[k]) ** 2))
    return inercia


def _kmeans_una_corrida(X: np.ndarray, K: int, max_iter: int, rng: np.random.Generator):
    centroides = _inicializar_centroides(X, K, rng)
    for _ in range(max_iter):
        etiquetas = _asignar_cluster(X, centroides)
        nuevos = _recalcular_centroides(X, etiquetas, K, rng)
        desplazamiento = np.linalg.norm(nuevos - centroides)
        centroides = nuevos
        if desplazamiento <= TOLERANCIA:
            break
    # Asignación final con los centroides definitivos (etiquetas e inercia consistentes).
    etiquetas = _asignar_cluster(X, centroides)
    return centroides, etiquetas, _calcular_inercia(X, centroides, etiquetas)


def ejecutar_kmeans(datos: List[List[float]], k_clusters: int, max_iteraciones: int) -> Dict:
    # Agrupa 'datos' en k_clusters y devuelve centroides, etiquetas e inercia WCSS.
    X = np.array(datos, dtype=float)
    rng = np.random.default_rng(SEMILLA_KMEANS)

    mejor = None
    for _ in range(N_REINICIOS):
        corrida = _kmeans_una_corrida(X, k_clusters, max_iteraciones, rng)
        if mejor is None or corrida[2] < mejor[2]:
            mejor = corrida
    centroides, etiquetas, inercia = mejor

    return {
        "estado": "exitoso",
        "k_utilizado": int(k_clusters),
        "num_muestras": int(X.shape[0]),
        "centroides_finales": np.round(centroides, 4).tolist(),
        "etiquetas_asignadas": etiquetas.tolist(),
        "inercia_wcss": round(float(inercia), 4),
    }


# DATOS: dataset_cardiaco_simulado.csv (300 pacientes sintéticos)
_DATASET_CSV = """\
Edad,PresionSistolica,Colesterol,FrecuenciaMax,AnginaEjercicio,DiagnosticoCardiopatia
68,137.6,241.3,178.3,1,1
58,146.9,283.6,173.4,0,1
44,114.4,196.2,140,1,0
72,132.6,243.6,163.9,0,1
37,105.3,308.6,116.4,0,1
50,116.1,130,148.7,0,0
68,145.8,203.5,168,0,0
48,125.7,199.3,152.9,0,0
52,151.8,231.6,159.8,1,1
40,139.7,237.8,145.3,0,0
40,179.2,192.2,174.8,0,0
53,131.7,210.6,148.2,0,0
65,104.7,205.2,139.8,1,1
69,129.4,224.2,169.5,0,0
53,112.7,249.8,119.1,0,0
32,147.6,281,161,0,1
51,130.8,287.5,127.1,0,1
31,127.5,269.4,178.1,1,1
53,127.8,200.7,144.3,1,1
73,143.3,239.9,153,0,1
59,121.9,346.8,159.1,1,1
67,144,285.7,107.5,0,1
31,148.8,220.2,135.7,1,1
50,123.8,311.2,173,0,0
62,113.3,222.5,169.1,0,1
41,120.8,209.9,156.2,0,0
51,142.8,302.8,120.3,1,1
73,131.7,181.1,162.9,0,1
54,141.3,153.9,165.7,0,0
56,161.7,282.4,151,0,1
71,134.2,241.2,176.9,1,1
57,115.4,245.7,135,0,1
45,149,223.7,138.8,1,1
44,130.9,229.3,95.3,1,1
73,145.7,219.4,170.2,0,1
32,149.2,211.8,156.9,1,0
66,112.7,222.8,113,0,1
36,154.9,221.4,111.3,1,1
50,146.3,202.7,130.8,0,0
38,119.1,215.5,167.5,1,1
68,135.5,130,143.4,1,0
47,134.6,270.8,132.3,1,1
33,130.4,257.6,127.9,1,1
54,145.7,236.2,126.9,0,1
43,155.9,250.7,107.5,0,0
38,130.1,252.3,123.4,1,1
55,154,207.4,126.4,0,1
31,147.8,216,165,0,0
49,134.2,263.8,146.4,1,1
57,133.2,249.3,131.8,1,1
36,109.3,331.9,200.8,1,1
73,103,312.9,135.4,0,1
37,133,282,175.7,1,0
64,114.6,205.7,185.7,0,0
43,129.3,214.6,115.5,1,1
46,120.4,194.9,151.6,0,0
65,97.8,252.6,138.6,1,1
69,136.4,130,136.8,1,1
33,122.5,219.4,162.2,0,0
31,131.4,226.2,136.3,1,1
35,113.9,171.4,139.1,0,0
71,124,275.9,146.3,1,1
33,158.1,188.7,141.8,1,0
58,132.3,252,124.2,0,1
47,139.9,365.3,167.5,1,1
55,107.1,167.5,173.1,1,1
73,173,233.3,157.6,0,1
63,163.2,221.7,141.7,0,1
39,154.5,212.9,134.5,1,1
65,144.9,274.2,134.5,1,1
43,130.3,289.8,201.9,1,1
60,138,274.7,170.6,1,1
44,148.9,207.4,131.5,0,0
37,118.7,349.5,153.6,1,1
43,122,160.3,142,0,0
52,100,193.5,162.8,0,0
69,116.1,247.6,162,0,0
50,159.9,244,173.8,0,1
45,124,262,131.3,0,1
74,124.3,311.1,152.3,0,1
47,135.7,234.6,111.5,1,1
53,101,245.1,122.3,0,1
55,147,213.2,169.5,0,1
54,152.8,266.5,129.1,0,1
74,136.8,225.7,131.5,0,1
70,159.7,225.6,149.8,0,1
58,106.1,264.5,165.3,0,1
44,163.2,286.6,126.7,0,1
74,116.8,140.6,80,1,1
30,107,256.2,130.9,0,1
54,125.7,227.8,176.5,0,0
36,163.7,282.6,157.5,0,1
38,129.7,228.7,179.1,1,1
53,113.2,298.5,125.1,0,1
30,106.7,209.6,113.9,0,1
73,128.1,139.6,160.2,0,0
37,94.1,287.3,155.3,0,0
53,106.6,202,156.7,0,0
40,157.8,168.9,170.5,0,0
46,153.8,240.7,159.3,0,1
37,127.7,229.2,158.9,0,0
64,121.6,277,165.7,0,0
64,131.1,280.2,161.1,1,1
62,172.3,244.3,168.9,1,1
34,137.3,200.2,172.2,1,1
71,146.4,252.9,183.7,1,1
68,126.4,247.4,135.7,0,1
70,131.1,265.6,160.6,0,1
57,141.6,200.6,141.9,0,1
36,132.3,222,131.7,0,0
38,95.8,262.9,134.8,1,0
37,153,296.1,160.9,0,1
41,118.9,283.5,159.2,1,1
63,168,243.7,158.8,0,1
62,142.4,218.1,145,1,1
52,131.3,258.2,150.1,0,0
53,137.9,190.9,168,0,1
66,128,203.2,117.2,0,1
64,121.2,307.9,150.5,0,1
73,133.7,258.1,152,0,1
69,145.9,224.4,166.6,0,0
51,121.6,277.3,120.3,1,1
56,118.8,297.9,182.9,0,1
64,123.6,220,154.7,0,1
30,147.1,220.8,155.9,0,0
64,156.1,215.1,141.2,1,1
66,136.5,283.4,161.8,0,1
43,140.5,283.8,151.1,0,1
32,118.7,302.4,176.6,0,0
30,145.8,285.4,118.3,0,1
34,139.9,166.6,153.9,1,1
55,117.2,252.6,159,0,1
43,97.8,192.4,145.9,0,1
68,108,216.9,141.1,1,1
56,118,247.7,142,0,0
38,150.9,277.6,153.8,0,1
44,158,199.9,110.2,0,1
44,122.1,135.4,171.2,1,0
55,122.7,248.1,139.4,0,1
71,134.7,359,152.8,1,1
42,130.2,230.9,158.1,0,0
61,146.8,242.1,138.4,0,1
68,120.6,320.2,147.1,0,1
61,147.1,266.6,105.2,1,1
33,125.7,249.8,166.1,0,1
59,145.4,259.9,173.8,1,1
66,125.1,251.3,112.6,1,1
52,119,188.7,141.1,0,0
68,164.4,179.6,122.9,0,1
74,149.2,324.9,146.1,0,1
44,97.7,248.3,164.3,0,0
72,122,244.5,171.7,1,1
58,151.7,235.9,174.7,1,1
65,108.5,275.1,178.8,0,0
42,143.9,354.2,145.1,0,1
61,142,263.6,124.8,1,1
36,117.4,213.5,147.5,0,0
51,129.8,234,163.9,1,1
57,92.4,288.2,123,0,1
31,161.9,213.8,186.5,1,0
71,124.4,278.4,169.8,0,1
74,144.5,135.6,145.5,0,0
35,141,229.7,134.4,0,1
57,154.4,268.3,135.3,0,1
57,122.2,297.2,151.6,0,0
73,133.7,203.2,145,1,1
73,140.1,172.4,170.9,1,1
49,145.7,228.3,142.5,0,0
59,150.8,189.4,161.1,0,1
40,121.4,233.3,149.4,0,0
57,118,239.7,155.9,0,1
54,154.5,180.6,144.9,0,0
68,93.3,276.2,165.6,0,1
62,158.3,232.9,165.9,0,1
30,124.6,288.6,160.1,0,1
56,129.9,157,163.4,0,0
42,117.7,194.2,129.2,0,1
70,129.1,263.3,157.1,1,1
32,152.9,204,177.5,0,1
68,143.9,232.6,160.8,1,1
35,138.9,240,127.3,0,1
37,131.6,247.1,148.9,0,1
56,104,209.5,158.2,1,1
38,114.8,246.7,133.3,1,1
66,123.8,204.8,120.1,1,1
62,138.2,270.3,143,0,1
71,131.3,234.8,133.7,0,1
73,147.7,247,149.7,1,1
53,138.5,355.6,115,0,1
44,131,190.2,162.4,0,0
61,171,302.5,136,0,1
61,137.3,130,171.9,0,0
53,122.2,146.5,143.9,1,0
70,163.5,184.2,149.4,0,1
41,151.6,187,146.2,0,1
68,162.7,249.2,134.9,0,1
31,128,253,202,0,0
32,147.6,228.5,139.1,0,1
66,103.8,233.3,172.5,0,1
46,144.1,263.7,125.9,0,1
31,127.2,277.5,158.2,1,1
31,105.6,180.3,160.5,0,0
57,148.6,223.7,149.5,0,1
52,97.4,236.9,137.4,1,1
66,95.6,261.8,144.2,1,1
61,136.5,205.2,141.1,0,0
62,140.3,236,202,0,0
30,147.5,241.3,149.5,0,1
48,143.4,208.3,161.5,1,0
31,156.6,207.2,189.2,1,0
73,142.6,244.4,130.7,1,1
55,127.6,234.1,150.8,0,1
61,128.7,262.5,144.1,1,1
35,124.9,192.6,148.1,0,0
61,135.3,224.2,146.1,0,1
33,110.2,229.7,133.9,0,0
40,136.1,276.6,154.3,1,1
46,128.4,197.7,126.6,0,1
67,135,250.6,171.8,1,1
53,135,251.4,163.7,0,1
34,90,314.1,139.1,0,0
63,113.8,194.7,140.2,0,0
35,128,210.4,156.1,0,0
51,129,197.8,132.4,1,1
40,134.7,164.9,189.9,0,0
45,135.4,319.4,157.9,1,1
62,157.3,184.1,158.7,1,1
38,135.6,203.3,165,1,1
35,124.4,299.2,137.3,0,1
45,101.2,161.1,174,0,0
58,105.4,274,152.5,0,1
32,139.6,176.4,170.9,1,0
49,149.1,296.1,145.6,1,1
65,157.7,142.4,179,0,0
48,115.1,161.1,158.8,1,0
55,124.5,215.5,198,0,0
32,134.4,283.7,141.9,0,1
48,166.9,238.6,154.5,0,1
49,132.1,224.9,127.3,1,1
61,157.9,300.6,138.4,0,1
36,133.1,337,163.6,1,1
70,150.8,270.3,174.8,1,1
62,148.5,212,202,1,1
69,133,221.2,147.9,0,1
68,111.6,182,129.5,0,1
47,125.2,244.5,166.6,0,0
69,156.8,166.7,125.2,0,0
30,145.8,264.8,162.4,0,0
40,122.2,330.3,139,1,1
57,123.8,272.3,154.7,0,1
54,98.8,218.9,174,0,0
52,156,263.7,147.6,0,1
60,145.9,312.9,170.5,0,1
59,127.5,310.7,169.2,0,1
71,133.6,194.8,109,0,1
64,90.9,263,130.2,1,1
36,121.2,232.9,115.6,0,0
45,154,276.3,194,1,1
55,147.7,257.3,147.7,1,1
31,136,133.4,189.2,0,0
30,129.7,224.3,114.1,1,1
41,144.3,248.9,137.4,0,1
34,124.9,175.5,167.6,1,0
66,100,266.1,153.9,0,1
61,129.9,171.4,161.7,1,1
38,137.3,204.1,122.4,1,1
70,150.2,300.4,180.3,1,1
64,104.1,200.2,167.1,1,0
48,127.8,265.8,158.8,0,1
45,128.6,161.1,134.9,0,1
32,110.2,333.7,157.1,0,1
49,138.8,226.3,143.6,0,1
53,143.5,244.3,113.7,1,1
62,124.8,248.1,148.9,0,1
53,167,267.3,146.6,1,1
40,124.3,171.6,173.4,0,0
37,122,239.8,100.8,1,1
65,121.4,210.4,155.2,0,0
67,115.3,164,124.6,1,1
69,119.9,284.4,157,1,1
49,104.2,224.2,158.2,0,1
64,126.6,250.9,148.1,0,0
54,131,248.1,167.8,1,1
64,90,224.9,122.6,0,1
54,128.2,328.9,174.4,0,1
58,130.8,237.9,134.4,0,1
47,139.3,169.9,115.8,0,0
47,151.7,222,144,0,1
31,145.3,262.5,103.9,0,1
64,118.8,264,155.6,0,1
45,116.7,191,144.3,0,0
70,140.4,281.8,177.1,1,1
65,120.1,160.7,164.3,0,0
62,107.9,291.5,119.4,1,1
33,172.7,180.6,131.6,0,0
62,124.4,229.8,161.5,0,1
43,118.7,287.9,168.6,0,0
50,90.5,245.4,176.9,0,0
49,145.3,276.8,176.7,0,1
37,112.2,267.8,148,0,0
"""
