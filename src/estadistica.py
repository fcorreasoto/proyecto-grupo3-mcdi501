"""Análisis estadísticos: descriptiva, relaciones entre variables, intervalos de confianza y pruebas de hipótesis."""
import numpy as np
import pandas as pd
from scipy import stats

from src.config import VARIABLE_OBJETIVO
from src.utilidades import objetivo_binario


# ---------------------------------------------------------------------------
# Panorama general
# ---------------------------------------------------------------------------
def resumen_dataset(df):
    """Dimensiones, período, estaciones, datos faltantes y duplicados del dataset."""
    return pd.Series({
        "Observaciones": f"{len(df):,}".replace(",", "."),
        "Variables": df.shape[1],
        "Período": f"{df['Date'].min()} a {df['Date'].max()}",
        "Estaciones meteorológicas": df["Location"].nunique(),
        "Celdas con valor nulo": f"{df.isna().sum().sum():,}".replace(",", "."),
        "Variables con al menos un nulo": int(df.isna().any().sum()),
        "Filas duplicadas": int(df.duplicated().sum()),
    }, name="valor")


def distribucion_objetivo(df, objetivo=VARIABLE_OBJETIVO):
    """Frecuencia absoluta (incluye NaN) y porcentaje sobre los valores observados."""
    return pd.concat(
        [df[objetivo].value_counts(dropna=False).rename("n"),
         df[objetivo].value_counts(normalize=True).mul(100).round(1).rename("% (sin NaN)")],
        axis=1,
    )


# ---------------------------------------------------------------------------
# Estadística descriptiva
# ---------------------------------------------------------------------------
def resumen_descriptivo(df):
    """Media, mediana, desviación estándar, coeficiente de variación, asimetría, mínimo y máximo."""
    num = df.select_dtypes("number")
    tabla = pd.DataFrame({
        "n": num.count(),
        "media": num.mean(),
        "mediana": num.median(),
        "desv_est": num.std(),
        "cv_%": num.std() / num.mean().abs() * 100,
        "asimetria": num.skew(),
        "minimo": num.min(),
        "maximo": num.max(),
    })
    return tabla.round(2)


def frecuencias(serie, orden=None):
    """Tabla de frecuencia absoluta y relativa (%) de una variable cualitativa, sin contar NaN."""
    conteo = serie.value_counts()
    if orden is not None:
        conteo = conteo.reindex(orden)
    return pd.DataFrame({"n": conteo, "%": (conteo / conteo.sum() * 100).round(1)})


def tabla_contingencia(df, fila, columna=VARIABLE_OBJETIVO, porcentaje=True):
    """Tabla cruzada de dos variables cualitativas; con `porcentaje`, % por fila."""
    if porcentaje:
        return pd.crosstab(df[fila], df[columna], normalize="index").mul(100).round(1)
    return pd.crosstab(df[fila], df[columna])


# ---------------------------------------------------------------------------
# Relaciones entre variables
# ---------------------------------------------------------------------------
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


def relacion_categoricas_objetivo(df, objetivo=VARIABLE_OBJETIVO, excluir=("Date",)):
    """V de Cramér y rango de la tasa de lluvia de mañana por categoría, para cada variable cualitativa."""
    y = objetivo_binario(df, objetivo)
    filas = []
    for col in df.select_dtypes(exclude="number").columns:
        if col == objetivo or col in excluir:
            continue
        tasa = y.groupby(df[col], observed=True).mean()
        filas.append({
            "variable": col,
            "categorias": df[col].nunique(),
            "v_cramer": round(v_de_cramer(df[col], df[objetivo]), 3),
            "tasa_min": f"{tasa.min():.1%} ({tasa.idxmin()})",
            "tasa_max": f"{tasa.max():.1%} ({tasa.idxmax()})",
        })
    return pd.DataFrame(filas).sort_values("v_cramer", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Estimación puntual e intervalos de confianza
# ---------------------------------------------------------------------------
def _z_critico(confianza):
    return stats.norm.ppf(1 - (1 - confianza) / 2)


def ic_media(serie, confianza=0.95):
    """IC para la media con aproximación normal (TCL): x̄ ± z·s/√n. Ignora NaN."""
    x = serie.dropna()
    n, media, s = len(x), x.mean(), x.std(ddof=1)
    ee = s / np.sqrt(n)
    z = _z_critico(confianza)
    return {"parametro": f"Media de {serie.name}", "n": n, "estimacion": media,
            "error_estandar": ee, "li": media - z * ee, "ls": media + z * ee}


def ic_proporcion(exitos, n, confianza=0.95, nombre="Proporción"):
    """IC para una proporción con aproximación normal (Wald): p̂ ± z·√(p̂(1−p̂)/n)."""
    p = exitos / n
    ee = np.sqrt(p * (1 - p) / n)
    z = _z_critico(confianza)
    return {"parametro": nombre, "n": n, "estimacion": p,
            "error_estandar": ee, "li": p - z * ee, "ls": p + z * ee}


def ic_proporcion_categoria(serie, categoria="Yes", confianza=0.95):
    """IC para la proporción de `categoria` en una variable cualitativa (ignora NaN)."""
    x = serie.dropna()
    return ic_proporcion((x == categoria).sum(), len(x), confianza,
                         nombre=f"Proporción de {serie.name} = {categoria}")


def tabla_intervalos(df, medias, proporcion_de=VARIABLE_OBJETIVO, categoria="Yes", confianza=0.95):
    """Tabla con el IC de la proporción de `proporcion_de` = `categoria` y de la media de cada variable."""
    filas = [ic_proporcion_categoria(df[proporcion_de], categoria, confianza)]
    filas += [ic_media(df[v], confianza) for v in medias]
    return pd.DataFrame(filas).set_index("parametro")


# ---------------------------------------------------------------------------
# Pruebas de hipótesis
# ---------------------------------------------------------------------------
def prueba_t_welch(df, variable, grupo=VARIABLE_OBJETIVO, niveles=("Yes", "No"), alfa=0.05):
    """t de Welch (varianzas distintas) para comparar la media de `variable` entre dos grupos.

    Incluye la d de Cohen (con desviación estándar combinada) como tamaño del efecto.
    """
    a = df.loc[df[grupo] == niveles[0], variable].dropna()
    b = df.loc[df[grupo] == niveles[1], variable].dropna()
    t, p = stats.ttest_ind(a, b, equal_var=False)
    s_comb = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
    return pd.Series({
        "variable": variable, f"n_{niveles[0]}": len(a), f"n_{niveles[1]}": len(b),
        f"media_{niveles[0]}": a.mean(), f"media_{niveles[1]}": b.mean(),
        "diferencia": a.mean() - b.mean(), "t": t, "p_valor": p,
        "d_cohen": (a.mean() - b.mean()) / s_comb, "rechaza_H0": p < alfa,
    }, name="t de Welch")


def prueba_z_dos_proporciones(exitos1, n1, exitos2, n2, alfa=0.05):
    """Prueba z bilateral para H0: p1 = p2 (proporción combinada), con riesgo relativo e IC de p1 − p2."""
    p1, p2 = exitos1 / n1, exitos2 / n2
    p_comb = (exitos1 + exitos2) / (n1 + n2)
    z = (p1 - p2) / np.sqrt(p_comb * (1 - p_comb) * (1 / n1 + 1 / n2))
    p = 2 * stats.norm.sf(abs(z))
    ee_dif = np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    zc = _z_critico(1 - alfa)
    return pd.Series({
        "n1": n1, "n2": n2, "p1": p1, "p2": p2, "diferencia": p1 - p2,
        "ic_dif_li": p1 - p2 - zc * ee_dif, "ic_dif_ls": p1 - p2 + zc * ee_dif,
        "riesgo_relativo": p1 / p2, "z": z, "p_valor": p, "rechaza_H0": p < alfa,
    }, name="z dos proporciones")


def prueba_z_por_grupo(df, grupo, niveles=("Yes", "No"), objetivo=VARIABLE_OBJETIVO,
                       exito="Yes", alfa=0.05):
    """Compara la proporción de `objetivo` = `exito` entre dos niveles de `grupo` (prueba z).

    p1 corresponde a `niveles[0]` y p2 a `niveles[1]`. Se excluyen filas con NaN en cualquiera de las dos.
    """
    d = df.dropna(subset=[grupo, objetivo])
    g1 = d.loc[d[grupo] == niveles[0], objetivo]
    g2 = d.loc[d[grupo] == niveles[1], objetivo]
    return prueba_z_dos_proporciones((g1 == exito).sum(), len(g1), (g2 == exito).sum(), len(g2), alfa)


def prueba_chi2(df, variable, objetivo=VARIABLE_OBJETIVO, alfa=0.05):
    """Prueba χ² de independencia entre dos variables cualitativas de `df`, con V de Cramér."""
    tabla = pd.crosstab(df[variable], df[objetivo])
    chi2, p, gl, _ = stats.chi2_contingency(tabla, correction=False)
    n = int(tabla.to_numpy().sum())
    k = min(tabla.shape) - 1
    return pd.Series({
        "n": n, "chi2": chi2, "gl": gl, "p_valor": p,
        "v_cramer": np.sqrt(chi2 / (n * k)), "rechaza_H0": p < alfa,
    }, name=f"χ² {variable} × {objetivo}")
