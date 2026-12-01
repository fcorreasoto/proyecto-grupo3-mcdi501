"""Gráficos del proyecto. Todas las funciones devuelven la figura (`fig`) para poder guardarla."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.config import CARPETA_FIGURAS, VARIABLE_OBJETIVO
from src.estadistica import frecuencias
from src.utilidades import objetivo_binario

# ---------------------------------------------------------------------------
# Estilo
# ---------------------------------------------------------------------------
COLOR_PRINCIPAL = "#2b6cb0"   # serie principal / clase "No" / correlaciones positivas
COLOR_ACENTO = "#c05621"      # clase "Yes" (lluvia) / correlaciones negativas / referencias
COLOR_REFERENCIA = "#555555"  # líneas de referencia secundarias (mediana, cero)


def _estilo_ejes(ax, eje_grilla="x"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=eje_grilla, alpha=0.3)
    ax.set_axisbelow(True)


def guardar_figura(fig, nombre, carpeta=CARPETA_FIGURAS):
    """Guarda la figura como PNG (200 dpi) en `carpeta` (por defecto resultados/figuras)."""
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    ruta = carpeta / f"{nombre}.png"
    fig.savefig(ruta, dpi=200, bbox_inches="tight")
    return ruta


# ---------------------------------------------------------------------------
# Descriptiva
# ---------------------------------------------------------------------------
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

    Las variables muy asimétricas (|asimetría| > 2) se recortan en el percentil `recorte` solo para visualizar.
    """
    titulos = titulos or variables
    fig, axes = plt.subplots(1, len(variables), figsize=(4.3 * len(variables), 3.8))
    axes = np.atleast_1d(axes)
    for ax, var, titulo in zip(axes, variables, titulos):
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
    axes[0].set_ylabel("Frecuencia")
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
        _estilo_ejes(ax, "y")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Relaciones entre variables
# ---------------------------------------------------------------------------
def graficar_mapa_correlacion(df, objetivo=VARIABLE_OBJETIVO):
    """Mapa de calor de correlaciones de Pearson entre variables numéricas (incluye el objetivo 0/1)."""
    datos = df.select_dtypes("number").assign(**{objetivo: objetivo_binario(df, objetivo)})
    corr = datos.corr()
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90)
    ax.set_yticks(range(len(corr)), corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            valor = corr.iat[i, j]
            ax.text(j, i, f"{valor:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(valor) > 0.6 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, label="r de Pearson")
    ax.set_title("Correlación entre variables numéricas")
    fig.tight_layout()
    return fig


def graficar_correlacion_objetivo(df, objetivo=VARIABLE_OBJETIVO):
    """Barras horizontales con la correlación punto-biserial de cada variable numérica con el objetivo."""
    r = df.select_dtypes("number").corrwith(objetivo_binario(df, objetivo)).sort_values()
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(r.index, r.values, color=np.where(r >= 0, COLOR_PRINCIPAL, COLOR_ACENTO), height=0.6)
    ax.axvline(0, color=COLOR_REFERENCIA, linewidth=1)
    for y_pos, valor in enumerate(r.values):
        ax.text(valor + (0.01 if valor >= 0 else -0.01), y_pos, f"{valor:.2f}",
                va="center", ha="left" if valor >= 0 else "right", fontsize=8)
    ax.set_xlim(-0.6, 0.6)
    ax.set_xlabel(f"Correlación con {objetivo} (Yes = 1)")
    ax.set_title(f"Relación de las variables numéricas con {objetivo}")
    _estilo_ejes(ax)
    fig.tight_layout()
    return fig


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
    """Proporción de `objetivo` = Yes por cada categoría de la columna `categoria`, con la tasa global."""
    y = objetivo_binario(df, objetivo)
    tasa = y.groupby(df[categoria], observed=True).mean().mul(100)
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
    ax.set_title(titulo or f"Tasa de {objetivo} = Yes según {categoria}", loc="left", fontsize=10)
    ax.legend(frameon=False, loc="upper right")
    _estilo_ejes(ax, "y")
    fig.tight_layout()
    return fig
