"""Utilidades compartidas del proyecto MCDI501 · Grupo 3."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Diccionario de variables (fuente: Bureau of Meteorology, vía Kaggle)
# ---------------------------------------------------------------------------
URL_DATASET = "https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package"
ARCHIVO_DATASET = "weatherAUS.csv"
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
    "Cloud9am":      ("Fracción de cielo cubierto, 9 am", "octas (0-8; 9 = cielo no visible)", "Cualitativa ordinal", "Radiación/nubosidad"),
    "Cloud3pm":      ("Fracción de cielo cubierto, 3 pm", "octas (0-8; 9 = cielo no visible)", "Cualitativa ordinal", "Radiación/nubosidad"),
    "Temp9am":       ("Temperatura a las 9 am", "°C", "Cuantitativa continua", "Temperatura"),
    "Temp3pm":       ("Temperatura a las 3 pm", "°C", "Cuantitativa continua", "Temperatura"),
    "RainToday":     ("Llovió hoy (Rainfall > 1 mm)", "Yes/No", "Cualitativa nominal dicotómica", "Precipitación"),
    "RainTomorrow":  ("Lloverá mañana (Rainfall > 1 mm al día siguiente)", "Yes/No", "Cualitativa nominal dicotómica", "Objetivo"),
}

def localizar_raiz(archivo=ARCHIVO_DATASET):
    """Devuelve la raíz del repositorio (carpeta padre de src/).

    No depende del directorio actual: funciona desde F1/, F2/ o cualquier carpeta,
    siempre que el proyecto esté instalado en modo editable (`pip install -e .`).

    Lanza
    -----
    FileNotFoundError
        Si no existe data/raw/<archivo> en la raíz.
    """
    raiz = Path(__file__).resolve().parent.parent
    if not (raiz / "data" / "raw" / archivo).is_file():
        raise FileNotFoundError(
            f"No se encontró data/raw/{archivo} en {raiz}. "
            "Descargue el dataset en esa carpeta."
        )
    return raiz


def cargar_inventario(ruta=None):
    """Lee el CSV original sin alterar valores; `utf-8-sig` ignora una posible marca BOM."""
    if ruta is None:
        ruta = localizar_raiz() / "data" / "raw" / ARCHIVO_DATASET
    return pd.read_csv(ruta, encoding="utf-8-sig", low_memory=False)


def describir_estructura(df):
    """Devuelve nombres y tipos inferidos; no modifica el DataFrame."""
    return pd.DataFrame({
        "variable": df.columns,
        "tipo_inferido": [str(tipo) for tipo in df.dtypes],
    })


def clasificar_variables(df, diccionario=DICCIONARIO_VARIABLES, objetivo=VARIABLE_OBJETIVO):
    """Tabla con descripción, unidad, tipo estadístico, rol, % de faltantes y n.º de valores distintos."""
    filas = []
    for col in df.columns:
        desc, unidad, tipo, grupo = diccionario.get(col, ("Sin descripción", "-", "Sin clasificar", "-"))
        if col == objetivo:
            rol = "Respuesta"
        elif grupo == "Identificación":
            rol = "Identificador / contexto"
        else:
            rol = "Explicativa"
        filas.append({
            "variable": col,
            "descripcion": desc,
            "unidad": unidad,
            "tipo_pandas": str(df[col].dtype),
            "tipo_estadistico": tipo,
            "grupo": grupo,
            "rol": rol,
            "pct_faltantes": round(df[col].isna().mean() * 100, 1),
            "valores_distintos": df[col].nunique(),
        })
    return pd.DataFrame(filas)


def objetivo_binario(df, objetivo=VARIABLE_OBJETIVO):
    """Convierte la variable objetivo Yes/No en 1/0 (NaN se mantiene)."""
    return df[objetivo].map({"No": 0, "Yes": 1})


def correlaciones_fuertes(df, umbral=0.6, metodo="pearson"):
    """Pares de variables numéricas con |r| >= umbral, ordenados de mayor a menor |r|."""
    corr = df.select_dtypes("number").corr(method=metodo)
    triangulo = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
    pares = triangulo.stack().rename("r").reset_index()
    pares.columns = ["variable_1", "variable_2", "r"]
    pares = pares[pares["r"].abs() >= umbral]
    return pares.reindex(pares["r"].abs().sort_values(ascending=False).index).round(3).reset_index(drop=True)


def relacion_numericas_objetivo(df, objetivo=VARIABLE_OBJETIVO):
    """Media por clase del objetivo y correlación punto-biserial de cada variable numérica."""
    y = objetivo_binario(df, objetivo)
    numericas = df.select_dtypes("number")
    medias = numericas.groupby(df[objetivo]).mean().T
    medias.columns = [f"media_{objetivo}={c}" for c in medias.columns]
    medias["r_punto_biserial"] = numericas.corrwith(y)
    return medias.sort_values("r_punto_biserial", key=abs, ascending=False).round(3)


def v_de_cramer(x, y):
    """V de Cramér entre dos variables cualitativas (0 = independencia, 1 = asociación perfecta)."""
    tabla = pd.crosstab(x, y)
    n = tabla.to_numpy().sum()
    esperado = np.outer(tabla.sum(axis=1), tabla.sum(axis=0)) / n
    chi2 = ((tabla.to_numpy() - esperado) ** 2 / esperado).sum()
    k = min(tabla.shape) - 1
    return float(np.sqrt(chi2 / (n * k))) if k > 0 else np.nan


def relacion_categoricas_objetivo(df, objetivo=VARIABLE_OBJETIVO):
    """V de Cramér y rango de la tasa de lluvia de mañana por categoría, para cada variable cualitativa."""
    y = objetivo_binario(df, objetivo)
    filas = []
    for col in df.select_dtypes(exclude="number").columns:
        if col in (objetivo, "Date"):
            continue
        tasa = y.groupby(df[col]).mean()
        filas.append({
            "variable": col,
            "categorias": df[col].nunique(),
            "v_cramer": round(v_de_cramer(df[col], df[objetivo]), 3),
            "tasa_min": f"{tasa.min():.1%} ({tasa.idxmin()})",
            "tasa_max": f"{tasa.max():.1%} ({tasa.idxmax()})",
        })
    return pd.DataFrame(filas).sort_values("v_cramer", ascending=False).reset_index(drop=True)


def graficar_mapa_correlacion(df, objetivo=VARIABLE_OBJETIVO, ax=None):
    """Mapa de calor de correlaciones de Pearson entre variables numéricas (incluye el objetivo 0/1)."""
    datos = df.select_dtypes("number").assign(**{objetivo: objetivo_binario(df, objetivo)})
    corr = datos.corr()
    if ax is None:
        _, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90)
    ax.set_yticks(range(len(corr)), corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            valor = corr.iat[i, j]
            ax.text(j, i, f"{valor:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(valor) > 0.6 else "black")
    plt.colorbar(im, ax=ax, fraction=0.046, label="r de Pearson")
    ax.set_title("Correlación entre variables numéricas")
    return ax


def graficar_correlacion_objetivo(df, objetivo=VARIABLE_OBJETIVO, ax=None):
    """Barras horizontales con la correlación punto-biserial de cada variable numérica con el objetivo."""
    r = df.select_dtypes("number").corrwith(objetivo_binario(df, objetivo)).sort_values()
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 6))
    colores = np.where(r >= 0, "#2b6cb0", "#c05621")
    ax.barh(r.index, r.values, color=colores, height=0.6)
    ax.axvline(0, color="#555", linewidth=1)
    for y_pos, valor in enumerate(r.values):
        ax.text(valor + (0.01 if valor >= 0 else -0.01), y_pos, f"{valor:.2f}",
                va="center", ha="left" if valor >= 0 else "right", fontsize=8)
    ax.set_xlim(-0.6, 0.6)
    ax.set_xlabel(f"Correlación con {objetivo} (Yes = 1)")
    ax.set_title(f"Relación de las variables numéricas con {objetivo}")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.3)
    return ax
