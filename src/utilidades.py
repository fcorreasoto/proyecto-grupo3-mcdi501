"""Utilidades compartidas del proyecto MCDI501 · Grupo 3."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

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


# ---------------------------------------------------------------------------
# Estilo y exportación de figuras
# ---------------------------------------------------------------------------
COLOR_PRINCIPAL = "#2b6cb0"   # serie principal / clase "No"
COLOR_ACENTO = "#c05621"      # clase "Yes" (lluvia) / valores negativos
COLOR_REFERENCIA = "#555555"  # líneas de referencia (media global, cero)

ESTACIONES_AUSTRALES = {12: "Verano", 1: "Verano", 2: "Verano",
                        3: "Otoño", 4: "Otoño", 5: "Otoño",
                        6: "Invierno", 7: "Invierno", 8: "Invierno",
                        9: "Primavera", 10: "Primavera", 11: "Primavera"}
ORDEN_ESTACIONES = ["Verano", "Otoño", "Invierno", "Primavera"]


def estacion_del_anio(fechas):
    """Estación del año (hemisferio sur) a partir de una serie de fechas."""
    meses = pd.to_datetime(fechas).dt.month
    return pd.Categorical(meses.map(ESTACIONES_AUSTRALES), categories=ORDEN_ESTACIONES, ordered=True)


def guardar_figura(fig, nombre, carpeta):
    """Guarda la figura como PNG (200 dpi) en `carpeta`, creándola si no existe."""
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    ruta = carpeta / f"{nombre}.png"
    fig.savefig(ruta, dpi=200, bbox_inches="tight")
    return ruta


def _estilo_ejes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.3)
    ax.set_axisbelow(True)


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


def graficar_objetivo_y_faltantes(df, objetivo=VARIABLE_OBJETIVO):
    """(a) Distribución de la variable objetivo. (b) % de datos faltantes por variable."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios": [1, 1.3]})

    conteo = df[objetivo].value_counts().reindex(["No", "Yes"])
    total = conteo.sum()
    ax1.barh(["No llueve (No)", "Llueve (Yes)"], conteo.values,
             color=[COLOR_PRINCIPAL, COLOR_ACENTO], height=0.5)
    ax1.invert_yaxis()
    for i, v in enumerate(conteo.values):
        ax1.text(v + total * 0.01, i, f"{v:,}  ({v / total:.1%})".replace(",", "."), va="center", fontsize=9)
    ax1.set_xlim(0, conteo.max() * 1.3)
    ax1.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v / 1000:.0f} mil" if v else "0"))
    ax1.set_xlabel("Frecuencia")
    ax1.set_title(f"(a) Distribución de {objetivo}", loc="left")
    _estilo_ejes(ax1)

    faltantes = (df.isna().mean() * 100).loc[lambda s: s > 0].sort_values()
    ax2.barh(faltantes.index, faltantes.values, color=COLOR_PRINCIPAL, height=0.6)
    for i, v in enumerate(faltantes.values):
        ax2.text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=8)
    ax2.set_xlim(0, faltantes.max() * 1.15)
    ax2.set_xlabel("% de datos faltantes")
    ax2.set_title("(b) Datos faltantes por variable", loc="left")
    ax2.tick_params(axis="y", labelsize=8)
    _estilo_ejes(ax2)
    fig.tight_layout()
    return fig


def graficar_distribuciones(df, variables, titulos=None, recorte=0.99, bins=40):
    """Histogramas de variables cuantitativas con línea de media y mediana.

    Las variables muy asimétricas se recortan en el percentil `recorte` solo para visualizar.
    """
    titulos = titulos or variables
    fig, axes = plt.subplots(1, len(variables), figsize=(4.3 * len(variables), 3.8))
    for ax, var, titulo in zip(np.atleast_1d(axes), variables, titulos):
        x = df[var].dropna()
        if abs(x.skew()) > 2:
            x = x.clip(upper=x.quantile(recorte))
            titulo = f"{titulo} (≤ P{int(recorte * 100)})"
        ax.hist(x, bins=bins, color=COLOR_PRINCIPAL, alpha=0.75, edgecolor="white", linewidth=0.5)
        ax.axvline(df[var].mean(), color=COLOR_ACENTO, linestyle="--", linewidth=1.5,
                   label=f"media = {df[var].mean():.1f}")
        ax.axvline(df[var].median(), color=COLOR_REFERENCIA, linestyle=":", linewidth=1.5,
                   label=f"mediana = {df[var].median():.1f}")
        ax.set_title(titulo, loc="left", fontsize=10)
        ax.legend(fontsize=8, frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
    np.atleast_1d(axes)[0].set_ylabel("Frecuencia")
    fig.tight_layout()
    return fig


def graficar_frecuencias(df, variables, titulos=None, ordenes=None):
    """Gráficos de barras (frecuencia relativa) para variables cualitativas."""
    titulos = titulos or variables
    ordenes = ordenes or [None] * len(variables)
    fig, axes = plt.subplots(1, len(variables), figsize=(5.5 * len(variables), 3.8))
    for ax, var, titulo, orden in zip(np.atleast_1d(axes), variables, titulos, ordenes):
        tabla = frecuencias(df[var], orden)
        etiquetas = [str(int(i)) if isinstance(i, float) else str(i) for i in tabla.index]
        ax.bar(etiquetas, tabla["%"], color=COLOR_PRINCIPAL, width=0.7)
        ax.set_title(titulo, loc="left", fontsize=10)
        ax.set_ylabel("% de observaciones")
        ax.tick_params(axis="x", labelsize=8, rotation=90 if len(tabla) > 10 else 0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Estimación puntual e intervalos de confianza
# ---------------------------------------------------------------------------
def ic_media(serie, confianza=0.95):
    """IC para la media con aproximación normal (TCL): x̄ ± z·s/√n. Ignora NaN."""
    x = serie.dropna()
    n, media, s = len(x), x.mean(), x.std(ddof=1)
    z = stats.norm.ppf(1 - (1 - confianza) / 2)
    ee = s / np.sqrt(n)
    return {"parametro": f"Media de {serie.name}", "n": n, "estimacion": media,
            "error_estandar": ee, "li": media - z * ee, "ls": media + z * ee}


def ic_proporcion(exitos, n, confianza=0.95, nombre="Proporción"):
    """IC para una proporción con aproximación normal (Wald): p̂ ± z·√(p̂(1−p̂)/n)."""
    p = exitos / n
    z = stats.norm.ppf(1 - (1 - confianza) / 2)
    ee = np.sqrt(p * (1 - p) / n)
    return {"parametro": nombre, "n": n, "estimacion": p,
            "error_estandar": ee, "li": p - z * ee, "ls": p + z * ee}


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
    return {"variable": variable, f"n_{niveles[0]}": len(a), f"n_{niveles[1]}": len(b),
            f"media_{niveles[0]}": a.mean(), f"media_{niveles[1]}": b.mean(),
            "diferencia": a.mean() - b.mean(), "t": t, "p_valor": p,
            "d_cohen": (a.mean() - b.mean()) / s_comb, "rechaza_H0": p < alfa}


def prueba_chi2(x, y, alfa=0.05):
    """Prueba χ² de independencia entre dos variables cualitativas, con V de Cramér."""
    tabla = pd.crosstab(x, y)
    chi2, p, gl, _ = stats.chi2_contingency(tabla, correction=False)
    k = min(tabla.shape) - 1
    v = np.sqrt(chi2 / (tabla.to_numpy().sum() * k))
    return {"chi2": chi2, "gl": gl, "p_valor": p, "v_cramer": v, "rechaza_H0": p < alfa,
            "n": int(tabla.to_numpy().sum())}


def prueba_z_dos_proporciones(exitos1, n1, exitos2, n2, alfa=0.05):
    """Prueba z bilateral para H0: p1 = p2 (proporción combinada), con riesgo relativo e IC de p1 − p2."""
    p1, p2 = exitos1 / n1, exitos2 / n2
    p_comb = (exitos1 + exitos2) / (n1 + n2)
    z = (p1 - p2) / np.sqrt(p_comb * (1 - p_comb) * (1 / n1 + 1 / n2))
    p = 2 * stats.norm.sf(abs(z))
    ee_dif = np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    zc = stats.norm.ppf(1 - alfa / 2)
    return {"p1": p1, "p2": p2, "diferencia": p1 - p2,
            "ic_dif_li": p1 - p2 - zc * ee_dif, "ic_dif_ls": p1 - p2 + zc * ee_dif,
            "riesgo_relativo": p1 / p2, "z": z, "p_valor": p, "rechaza_H0": p < alfa}


def graficar_caja_por_grupo(df, variable, grupo=VARIABLE_OBJETIVO, niveles=("No", "Yes"), etiqueta=None):
    """Diagramas de caja de `variable` para cada nivel del grupo, con la media marcada."""
    datos = [df.loc[df[grupo] == n, variable].dropna() for n in niveles]
    fig, ax = plt.subplots(figsize=(7, 4))
    caja = ax.boxplot(datos, tick_labels=[f"{grupo} = {n}" for n in niveles], vert=False,
                      widths=0.5, patch_artist=True, showfliers=False,
                      medianprops={"color": "black"})
    for parche, color in zip(caja["boxes"], [COLOR_PRINCIPAL, COLOR_ACENTO]):
        parche.set_facecolor(color)
        parche.set_alpha(0.6)
    for i, d in enumerate(datos, start=1):
        ax.plot(d.mean(), i, marker="D", color="black", markersize=6)
        ax.text(d.mean(), i + 0.33, f"media = {d.mean():.1f}", ha="center", fontsize=9)
    ax.set_xlabel(etiqueta or variable)
    ax.set_title(f"{etiqueta or variable} según {grupo} (◆ = media; sin valores atípicos)", loc="left", fontsize=10)
    _estilo_ejes(ax)
    fig.tight_layout()
    return fig


def graficar_tasa_por_categoria(df, categoria, objetivo=VARIABLE_OBJETIVO, orden=None, titulo=None):
    """Proporción de `objetivo` = Yes por categoría, con la tasa global como referencia."""
    y = objetivo_binario(df, objetivo)
    tasa = y.groupby(categoria, observed=True).mean().mul(100)
    if orden is not None:
        tasa = tasa.reindex(orden)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(tasa.index.astype(str), tasa.values, color=COLOR_PRINCIPAL, width=0.6)
    for i, v in enumerate(tasa.values):
        ax.text(i, v - 1.2, f"{v:.1f}%", ha="center", va="top", fontsize=9, color="white", fontweight="bold")
    global_ = y.mean() * 100
    ax.axhline(global_, color=COLOR_ACENTO, linestyle="--", linewidth=1.5, label=f"tasa global = {global_:.1f}%")
    ax.set_ylabel(f"% con {objetivo} = Yes")
    ax.set_ylim(0, tasa.max() * 1.2)
    ax.set_title(titulo or f"Tasa de {objetivo} = Yes por categoría", loc="left", fontsize=10)
    ax.legend(frameon=False, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig
