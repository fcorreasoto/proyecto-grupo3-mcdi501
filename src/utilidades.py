"""Carga y preparación de los datos."""
import pandas as pd

from src.config import (
    ARCHIVO_DATASET, CARPETA_DATOS_CRUDOS, CARPETA_TABLAS, DICCIONARIO_VARIABLES,
    ESTACIONES_AUSTRALES, ORDEN_ESTACIONES, RAIZ, VARIABLE_OBJETIVO,
)


def localizar_raiz(archivo=ARCHIVO_DATASET):
    """Devuelve la raíz del repositorio, verificando que exista data/raw/<archivo>.

    Lanza
    -----
    FileNotFoundError
        Si no existe data/raw/<archivo> en la raíz.
    """
    if not (CARPETA_DATOS_CRUDOS / archivo).is_file():
        raise FileNotFoundError(
            f"No se encontró data/raw/{archivo} en {RAIZ}. "
            "Descargue el dataset en esa carpeta."
        )
    return RAIZ


def cargar_inventario(ruta=None):
    """Lee el CSV original sin alterar valores; `utf-8-sig` ignora una posible marca BOM."""
    if ruta is None:
        localizar_raiz()
        ruta = CARPETA_DATOS_CRUDOS / ARCHIVO_DATASET
    return pd.read_csv(ruta, encoding="utf-8-sig", low_memory=False)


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
