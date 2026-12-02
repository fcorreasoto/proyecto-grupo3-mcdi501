"""Configuración del proyecto: rutas, semilla y metadatos del dataset."""
from pathlib import Path

SEMILLA = 42

# ---------------------------------------------------------------------------
# Rutas (no dependen del directorio actual: se calculan desde este archivo)
# ---------------------------------------------------------------------------
RAIZ = Path(__file__).resolve().parent.parent
CARPETA_DATOS_CRUDOS = RAIZ / "data" / "raw"
CARPETA_DATOS_PROCESADOS = RAIZ / "data" / "processed"
CARPETA_RESULTADOS = RAIZ / "resultados"
CARPETA_FIGURAS = CARPETA_RESULTADOS / "figuras"
CARPETA_TABLAS = CARPETA_RESULTADOS / "tablas"

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
URL_DATASET = "https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package"
ARCHIVO_DATASET = "weatherAUS.csv"
# Copia del CSV en el repositorio del proyecto: respaldo si el archivo no está en local
# (requiere que el repositorio sea público).
URL_DATOS_RESPALDO = ("https://raw.githubusercontent.com/fcorreasoto/proyecto-grupo3-mcdi501/"
                      "main/data/raw/weatherAUS.csv")
VARIABLE_OBJETIVO = "RainTomorrow"

# variable: (descripción, unidad, tipo estadístico, grupo temático)
DICCIONARIO_VARIABLES = {
    "Date":          ("Fecha de la observación", "AAAA-MM-DD", "Temporal", "Identificación"),
    "Location":      ("Estación meteorológica", "-", "Cualitativa nominal", "Identificación"),
    "MinTemp":       ("Temperatura mínima del día", "°C", "Cuantitativa continua", "Temperatura"),
    "MaxTemp":       ("Temperatura máxima del día", "°C", "Cuantitativa continua", "Temperatura"),
    "Rainfall":      ("Lluvia registrada en el día", "mm", "Cuantitativa continua", "Precipitación"),
    "Evaporation":   ("Evaporación (tanque clase A) en 24 h", "mm", "Cuantitativa continua", "Precipitación"),
    "Sunshine":      ("Horas de sol brillante", "horas", "Cuantitativa continua", "Radiación/nubosidad"),
    "WindGustDir":   ("Dirección de la ráfaga más fuerte", "16 puntos cardinales", "Cualitativa nominal", "Viento"),
    "WindGustSpeed": ("Velocidad de la ráfaga más fuerte", "km/h", "Cuantitativa continua", "Viento"),
    "WindDir9am":    ("Dirección del viento a las 9 am", "16 puntos cardinales", "Cualitativa nominal", "Viento"),
    "WindDir3pm":    ("Dirección del viento a las 3 pm", "16 puntos cardinales", "Cualitativa nominal", "Viento"),
    "WindSpeed9am":  ("Velocidad del viento a las 9 am", "km/h", "Cuantitativa continua", "Viento"),
    "WindSpeed3pm":  ("Velocidad del viento a las 3 pm", "km/h", "Cuantitativa continua", "Viento"),
    "Humidity9am":   ("Humedad relativa a las 9 am", "%", "Cuantitativa continua", "Humedad"),
    "Humidity3pm":   ("Humedad relativa a las 3 pm", "%", "Cuantitativa continua", "Humedad"),
    "Pressure9am":   ("Presión atmosférica a nivel del mar, 9 am", "hPa", "Cuantitativa continua", "Presión"),
    "Pressure3pm":   ("Presión atmosférica a nivel del mar, 3 pm", "hPa", "Cuantitativa continua", "Presión"),
    "Cloud9am":      ("Fracción de cielo cubierto, 9 am", "octas (0 = despejado … 8 = cubierto)", "Cualitativa ordinal", "Radiación/nubosidad"),
    "Cloud3pm":      ("Fracción de cielo cubierto, 3 pm", "octas (0 = despejado … 8 = cubierto)", "Cualitativa ordinal", "Radiación/nubosidad"),
    "Temp9am":       ("Temperatura a las 9 am", "°C", "Cuantitativa continua", "Temperatura"),
    "Temp3pm":       ("Temperatura a las 3 pm", "°C", "Cuantitativa continua", "Temperatura"),
    "RainToday":     ("Llovió hoy (Rainfall > 1 mm)", "Yes/No", "Cualitativa nominal dicotómica", "Precipitación"),
    "RainTomorrow":  ("Lloverá mañana (Rainfall > 1 mm al día siguiente)", "Yes/No", "Cualitativa nominal dicotómica", "Objetivo"),
}

# Órdenes naturales de las variables cualitativas (para tablas y gráficos)
DIRECCIONES_VIENTO = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
                      "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
# Nubosidad en octas: octavos de cielo cubierto (1 octa = 12,5 %), de 0 = despejado a 8 = cubierto.
# El código 9 ("cielo no visible", p. ej. por niebla) no es una cantidad y se trata como faltante.
NIVELES_NUBOSIDAD = list(range(9))

ESTACIONES_AUSTRALES = {12: "Verano", 1: "Verano", 2: "Verano",
                        3: "Otoño", 4: "Otoño", 5: "Otoño",
                        6: "Invierno", 7: "Invierno", 8: "Invierno",
                        9: "Primavera", 10: "Primavera", 11: "Primavera"}
ORDEN_ESTACIONES = ["Verano", "Otoño", "Invierno", "Primavera"]

# Variables que se agregan en la limpieza (no son mediciones: se excluyen de correlaciones y descriptivas)
VARIABLES_DERIVADAS = ["Anio", "Mes", "Estacion"]


def variables_por_tipo(tipo):
    """Lista de variables del diccionario cuyo tipo estadístico contiene `tipo` (p. ej. "continua")."""
    return [v for v, (_, _, t, _) in DICCIONARIO_VARIABLES.items() if tipo.lower() in t.lower()]
