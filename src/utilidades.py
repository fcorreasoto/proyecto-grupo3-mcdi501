"""Carga, control de calidad y preparación de los datos."""
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    ARCHIVO_DATASET, CARPETA_DATOS_CRUDOS, CARPETA_DATOS_PROCESADOS, CARPETA_TABLAS, DICCIONARIO_VARIABLES,
    ESTACIONES_AUSTRALES, ORDEN_ESTACIONES, RAIZ, URL_DATASET, URL_DATOS_RESPALDO, VARIABLE_OBJETIVO,
    VARIABLES_DERIVADAS,
)


def ubicar_dataset(archivo=ARCHIVO_DATASET, descargar=True):
    """Devuelve la ruta del CSV, buscándolo en este orden:

    1. data/raw/<archivo> del proyecto;
    2. <archivo> en el directorio actual (p. ej. junto al notebook entregado);
    3. si `descargar`, lo descarga desde el repositorio del proyecto a data/raw/.

    Lanza
    -----
    FileNotFoundError
        Si no está en local y no se pudo descargar.
    """
    for ruta in (CARPETA_DATOS_CRUDOS / archivo, Path.cwd() / archivo):
        if ruta.is_file():
            return ruta
    if descargar:
        try:
            CARPETA_DATOS_CRUDOS.mkdir(parents=True, exist_ok=True)
            destino = CARPETA_DATOS_CRUDOS / archivo
            urllib.request.urlretrieve(URL_DATOS_RESPALDO, destino)
            return destino
        except Exception as error:  # sin conexión o repositorio privado
            raise FileNotFoundError(
                f"No se encontró {archivo} en {CARPETA_DATOS_CRUDOS} ni en {Path.cwd()}, y no se pudo "
                f"descargar desde {URL_DATOS_RESPALDO} ({error}). Descárguelo desde {URL_DATASET}."
            ) from error
    raise FileNotFoundError(f"No se encontró {archivo} en {CARPETA_DATOS_CRUDOS} ni en {Path.cwd()}.")


def localizar_raiz(archivo=ARCHIVO_DATASET):
    """Devuelve la raíz del proyecto (carpeta que contiene src/)."""
    return RAIZ


def cargar_inventario(ruta=None):
    """Lee el CSV original sin alterar valores; `utf-8-sig` ignora una posible marca BOM."""
    ruta = ubicar_dataset() if ruta is None else ruta
    return pd.read_csv(ruta, encoding="utf-8-sig", low_memory=False)


def columnas_numericas(df):
    """Variables numéricas medidas (excluye las derivadas Anio/Mes agregadas en la limpieza)."""
    return df.select_dtypes("number").drop(columns=VARIABLES_DERIVADAS, errors="ignore")


def objetivo_binario(df, objetivo=VARIABLE_OBJETIVO):
    """Convierte la variable objetivo Yes/No en 1/0 (NaN se mantiene)."""
    return df[objetivo].map({"No": 0, "Yes": 1})


def estacion_del_anio(fechas):
    """Estación del año (hemisferio sur) a partir de una serie de fechas."""
    meses = pd.to_datetime(fechas).dt.month
    return pd.Categorical(meses.map(ESTACIONES_AUSTRALES), categories=ORDEN_ESTACIONES, ordered=True)


def agregar_variables_derivadas(df):
    """Devuelve una copia de `df` con variables derivadas de `Date` (por ahora, `Estacion`)."""
    df = df.copy()
    df["Estacion"] = estacion_del_anio(df["Date"])
    return df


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
            "porcentaje_faltante": round(df[col].isna().mean() * 100, 1),
            "valores_distintos": df[col].nunique(),
        })
    return pd.DataFrame(filas)


def guardar_tabla(tabla, nombre, carpeta=None):
    """Guarda un DataFrame como CSV en resultados/tablas (o en `carpeta`)."""
    carpeta = CARPETA_TABLAS if carpeta is None else carpeta
    carpeta.mkdir(parents=True, exist_ok=True)
    ruta = carpeta / f"{nombre}.csv"
    tabla.to_csv(ruta)
    return ruta


# ---------------------------------------------------------------------------
# Control de calidad
# ---------------------------------------------------------------------------
def faltantes_por_variable(df):
    """N.º y % de faltantes por variable, y cuántas estaciones (`Location`) nunca registran la variable."""
    sin_registro = df.groupby("Location").apply(lambda g: g.isna().all(), include_groups=False).sum()
    tabla = pd.DataFrame({
        "n_faltantes": df.isna().sum(),
        "pct_faltantes": df.isna().mean() * 100,
        "estaciones_sin_registro": sin_registro.reindex(df.columns, fill_value=0),
    })
    return tabla[tabla["n_faltantes"] > 0].sort_values("pct_faltantes", ascending=False)


def _pares_dias_consecutivos(df):
    """Para cada fila, la fecha y el RainToday del registro siguiente de la misma estación."""
    d = df.assign(Date=pd.to_datetime(df["Date"])).sort_values(["Location", "Date"])
    siguiente = d.groupby("Location")[["Date", "RainToday"]].shift(-1)
    return d, siguiente


def verificar_consistencia(df):
    """Chequeos de integridad y de valores imposibles o poco plausibles.

    Devuelve un dict {nombre_del_chequeo: n.º de casos}. Ver `limpiar_datos` para su tratamiento.
    """
    d, sig = _pares_dias_consecutivos(df)
    consecutivos = (sig["Date"] - d["Date"] == pd.Timedelta(days=1)) & d["RainTomorrow"].notna() & sig["RainToday"].notna()
    con_lluvia = df.dropna(subset=["Rainfall", "RainToday"])
    return {
        "filas_duplicadas": int(df.duplicated().sum()),
        "duplicados_estacion_fecha": int(df.duplicated(["Location", "Date"]).sum()),
        "pares_dias_consecutivos": int(consecutivos.sum()),
        "raintomorrow_distinto_raintoday_siguiente": int((d.loc[consecutivos, "RainTomorrow"] != sig.loc[consecutivos, "RainToday"]).sum()),
        "raintoday_distinto_rainfall_mayor_1mm": int(((con_lluvia["Rainfall"] > 1) != (con_lluvia["RainToday"] == "Yes")).sum()),
        "saltos_de_fecha": int((d.groupby("Location")["Date"].diff() > pd.Timedelta(days=1)).sum()),
        "mintemp_mayor_maxtemp": int((df["MinTemp"] > df["MaxTemp"]).sum()),
        "humedad_igual_0": int(((df["Humidity9am"] == 0) | (df["Humidity3pm"] == 0)).sum()),
        "nubosidad_igual_9": int(((df["Cloud9am"] == 9) | (df["Cloud3pm"] == 9)).sum()),
        "rainfall_mayor_200mm": int((df["Rainfall"] > 200).sum()),
        "evaporation_mayor_50mm": int((df["Evaporation"] > 50).sum()),
        "objetivo_faltante": int(df["RainTomorrow"].isna().sum()),
        "filas_completas": int(df.dropna().shape[0]),
    }


def limpiar_datos(df):
    """Limpieza básica documentada. Devuelve (df_limpio, reporte).

    Decisiones (justificadas en el informe):
    1. `Date` se convierte a fecha y se agregan `Anio`, `Mes` y `Estacion` (hemisferio sur).
    2. Humedad = 0 % se considera error de registro (físicamente implausible) → NaN.
    3. Nubosidad = 9 indica "cielo no visible", no una cantidad de octas → NaN.
    4. Valores extremos plausibles (lluvias > 200 mm, ráfagas altas) se conservan.
    5. No se imputan faltantes ni se eliminan filas: cada análisis usa los casos disponibles
       y declara su n. Las filas sin `RainTomorrow` se excluyen solo en análisis que usan el objetivo.
    """
    df = df.copy()
    reporte = []

    df["Date"] = pd.to_datetime(df["Date"])
    df["Anio"] = df["Date"].dt.year
    df["Mes"] = df["Date"].dt.month
    df["Estacion"] = estacion_del_anio(df["Date"])
    reporte.append(("Date como texto", len(df), "Se convierte a fecha; se derivan año, mes y estación del año"))

    for col in ["Humidity9am", "Humidity3pm"]:
        n = int((df[col] == 0).sum())
        df.loc[df[col] == 0, col] = np.nan
        reporte.append((f"{col} = 0 %", n, "Valor implausible: se reemplaza por NaN"))

    for col in ["Cloud9am", "Cloud3pm"]:
        n = int((df[col] == 9).sum())
        df.loc[df[col] == 9, col] = np.nan
        reporte.append((f"{col} = 9", n, "Código de cielo no visible: se reemplaza por NaN"))

    return df, pd.DataFrame(reporte, columns=["situacion", "n_casos", "decision"])


def guardar_datos_procesados(df, nombre="weatherAUS_limpio"):
    """Guarda el dataset limpio en data/processed/<nombre>.csv para las siguientes fases."""
    CARPETA_DATOS_PROCESADOS.mkdir(parents=True, exist_ok=True)
    ruta = CARPETA_DATOS_PROCESADOS / f"{nombre}.csv"
    df.to_csv(ruta, index=False)
    return ruta
