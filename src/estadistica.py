"""Análisis estadísticos: descriptiva, relaciones entre variables, intervalos de confianza y pruebas de hipótesis."""
import numpy as np
import pandas as pd
from scipy import stats

from src.config import VARIABLE_OBJETIVO
from src.utilidades import columnas_numericas, objetivo_binario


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
    """Media, mediana, desviación estándar, coeficiente de variación, asimetría, curtosis, mínimo y máximo.

    La curtosis es el *exceso* de curtosis (Fisher, `pandas.Series.kurt`): 0 para una normal,
    > 0 colas más pesadas que la normal, < 0 colas más livianas.
    """
    num = columnas_numericas(df)
    tabla = pd.DataFrame({
        "n": num.count(),
        "media": num.mean(),
        "mediana": num.median(),
        "desv_est": num.std(),
        "cv_%": num.std() / num.mean().abs() * 100,
        "asimetria": num.skew(),
        "curtosis": num.kurt(),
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
    corr = columnas_numericas(df).corr(method=metodo)
    triangulo = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
    pares = triangulo.stack().rename("r").reset_index()
    pares.columns = ["variable_1", "variable_2", "r"]
    pares = pares[pares["r"].abs() >= umbral]
    return pares.reindex(pares["r"].abs().sort_values(ascending=False).index).round(3).reset_index(drop=True)


def relacion_numericas_objetivo(df, objetivo=VARIABLE_OBJETIVO):
    """Media por clase del objetivo y correlación punto-biserial de cada variable numérica."""
    y = objetivo_binario(df, objetivo)
    numericas = columnas_numericas(df)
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
    resultado = stats.ttest_ind(a, b, equal_var=False)
    ic = resultado.confidence_interval(confidence_level=1 - alfa)
    s_comb = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
    return pd.Series({
        "variable": variable, f"n_{niveles[0]}": len(a), f"n_{niveles[1]}": len(b),
        f"media_{niveles[0]}": a.mean(), f"media_{niveles[1]}": b.mean(),
        "diferencia": a.mean() - b.mean(), "ic_dif_li": ic.low, "ic_dif_ls": ic.high,
        "t": resultado.statistic, "gl": resultado.df, "p_valor": resultado.pvalue,
        "d_cohen": (a.mean() - b.mean()) / s_comb, "rechaza_H0": resultado.pvalue < alfa,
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
    chi2, p, gl, esperado = stats.chi2_contingency(tabla, correction=False)
    n = int(tabla.to_numpy().sum())
    k = min(tabla.shape) - 1
    return pd.Series({
        "n": n, "chi2": chi2, "gl": gl, "p_valor": p,
        "v_cramer": np.sqrt(chi2 / (n * k)),
        "frecuencia_esperada_min": esperado.min(),
        "pct_celdas_esperado_menor_5": (esperado < 5).mean() * 100,
        "rechaza_H0": p < alfa,
    }, name=f"χ² {variable} × {objetivo}")


def verificar_supuestos_t(df, variable, grupo=VARIABLE_OBJETIVO, niveles=("Yes", "No")):
    """Supuestos de la comparación de medias entre dos grupos.

    Devuelve (tabla por grupo con n, media, desviación estándar, asimetría y curtosis; resultado de la
    prueba de Levene/Brown-Forsythe para igualdad de varianzas, centrada en la mediana).
    """
    grupos = {n: df.loc[df[grupo] == n, variable].dropna() for n in niveles}
    tabla = pd.DataFrame({n: {"n": len(x), "media": x.mean(), "desv_est": x.std(),
                              "asimetria": x.skew(), "curtosis": x.kurt()}
                          for n, x in grupos.items()}).T
    levene = stats.levene(*grupos.values(), center="median")
    return tabla, pd.Series({"estadistico": levene.statistic, "p_valor": levene.pvalue,
                             "razon_varianzas": tabla["desv_est"].iloc[0] ** 2 / tabla["desv_est"].iloc[1] ** 2},
                            name="Levene (Brown-Forsythe)")


def prueba_mann_whitney(df, variable, grupo=VARIABLE_OBJETIVO, niveles=("Yes", "No"), alfa=0.05):
    """Prueba U de Mann-Whitney (no paramétrica), como control de robustez de la t de Welch.

    Tamaño del efecto: correlación biserial de rangos r = 2·U/(n1·n2) − 1.
    """
    a = df.loc[df[grupo] == niveles[0], variable].dropna()
    b = df.loc[df[grupo] == niveles[1], variable].dropna()
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    return pd.Series({"U": u, "p_valor": p, "r_biserial_rangos": 2 * u / (len(a) * len(b)) - 1,
                      f"mediana_{niveles[0]}": a.median(), f"mediana_{niveles[1]}": b.median(),
                      "rechaza_H0": p < alfa}, name="Mann-Whitney")


def medidas_riesgo_2x2(df, exposicion, objetivo=VARIABLE_OBJETIVO, expuesto="Yes", exito="Yes", confianza=0.95):
    """Riesgo relativo y razón de momios (odds ratio) con IC por el método logarítmico (Katz / Woolf)."""
    d = df.dropna(subset=[exposicion, objetivo])
    e = d[exposicion] == expuesto
    y = d[objetivo] == exito
    a, b = int((e & y).sum()), int((e & ~y).sum())
    c, dd = int((~e & y).sum()), int((~e & ~y).sum())
    z = _z_critico(confianza)
    rr = (a / (a + b)) / (c / (c + dd))
    ee_log_rr = np.sqrt(1 / a - 1 / (a + b) + 1 / c - 1 / (c + dd))
    odds = (a * dd) / (b * c)
    ee_log_or = np.sqrt(1 / a + 1 / b + 1 / c + 1 / dd)
    return pd.Series({
        "riesgo_expuestos": a / (a + b), "riesgo_no_expuestos": c / (c + dd),
        "riesgo_relativo": rr, "rr_li": rr * np.exp(-z * ee_log_rr), "rr_ls": rr * np.exp(z * ee_log_rr),
        "odds_ratio": odds, "or_li": odds * np.exp(-z * ee_log_or), "or_ls": odds * np.exp(z * ee_log_or),
    }, name=f"{exposicion} → {objetivo}")


# ---------------------------------------------------------------------------
# Dependencia temporal: autocorrelación y tamaño muestral efectivo
# ---------------------------------------------------------------------------
def autocorrelacion_por_grupo(df, variable, grupo="Location"):
    """Autocorrelación de orden 1 de `variable` dentro de cada estación (serie ordenada por fecha)."""
    d = df.sort_values([grupo, "Date"])
    return d.groupby(grupo)[variable].apply(lambda s: s.autocorr(1)).rename(f"rho1_{variable}")


def n_efectivo(df, variable, grupo="Location"):
    """Tamaño muestral efectivo bajo un modelo AR(1) por estación: Σ n_s·(1−ρ_s)/(1+ρ_s).

    Aproximación estándar en ciencias atmosféricas (Wilks, 2011) para series autocorrelacionadas.
    """
    rho = autocorrelacion_por_grupo(df, variable, grupo).clip(lower=0, upper=0.99).fillna(0)
    n = df.groupby(grupo)[variable].count()
    return float((n * (1 - rho) / (1 + rho)).sum())


def ic_media_con_autocorrelacion(df, variable, confianza=0.95, grupo="Location"):
    """IC de la media con aproximación normal (supone independencia) y su versión ajustada por n efectivo."""
    base = ic_media(df[variable], confianza)
    n_ef = n_efectivo(df, variable, grupo)
    ee_aj = base["error_estandar"] * np.sqrt(base["n"] / n_ef)
    z = _z_critico(confianza)
    rho = autocorrelacion_por_grupo(df, variable, grupo).median()
    return {**base, "rho1_mediana": rho, "n_efectivo": n_ef, "error_estandar_ajustado": ee_aj,
            "li_ajustado": base["estimacion"] - z * ee_aj, "ls_ajustado": base["estimacion"] + z * ee_aj}


def tabla_intervalos_ajustados(df, variables, confianza=0.95):
    """Tabla de IC para la media de cada variable: normal (TCL) y ajustado por autocorrelación."""
    return pd.DataFrame([ic_media_con_autocorrelacion(df, v, confianza) for v in variables]).set_index("parametro")


def tasa_con_ic(df, categoria, objetivo=VARIABLE_OBJETIVO, exito="Yes", confianza=0.95):
    """Proporción de `objetivo` = `exito` por categoría, con IC de Wald y n."""
    d = df.dropna(subset=[categoria, objetivo])
    filas = {}
    for nivel, g in d.groupby(categoria, observed=True):
        ic = ic_proporcion((g[objetivo] == exito).sum(), len(g), confianza)
        filas[nivel] = {"n": ic["n"], "tasa": ic["estimacion"], "li": ic["li"], "ls": ic["ls"]}
    return pd.DataFrame(filas).T
