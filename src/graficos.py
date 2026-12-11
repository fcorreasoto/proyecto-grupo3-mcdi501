"""Gráficos del proyecto. Todas las funciones devuelven la figura (`fig`) para poder guardarla.

Se usa seaborn donde simplifica el código (histogramas, frecuencias, cajas, mapa de calor) y matplotlib
directo donde se necesita control fino. Las barras con IC 95 % usan matplotlib a propósito: grafican el
IC de Wald calculado en `estadistica.tasa_con_ic` (el mismo que reportan las tablas), no el IC por
bootstrap que calcularía seaborn.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from src.config import CARPETA_FIGURAS, VARIABLE_OBJETIVO
from src.estadistica import tasa_con_ic
from src.utilidades import columnas_numericas, objetivo_binario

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
        sns.histplot(x=x, bins=bins, color=COLOR_PRINCIPAL, edgecolor="white", linewidth=0.5, ax=ax)
        ax.axvline(df[var].mean(), color=COLOR_ACENTO, linestyle="--", linewidth=1.5,
                   label=f"media = {df[var].mean():.1f}")
        ax.axvline(df[var].median(), color=COLOR_REFERENCIA, linestyle=":", linewidth=1.5,
                   label=f"mediana = {df[var].median():.1f}")
        ax.set(xlabel="", ylabel="")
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
        serie = df[var].dropna()
        if serie.dtype.kind == "f":   # códigos numéricos (octas): etiquetas "0", "1", … en vez de "0.0"
            serie, orden = serie.astype(int).astype(str), [str(o) for o in orden] if orden else None
        sns.countplot(x=serie, order=orden, stat="percent", color=COLOR_PRINCIPAL, saturation=1, width=0.7, ax=ax)
        ax.set(xlabel="", ylabel="% de observaciones")
        ax.set_title(titulo, loc="left", fontsize=10)
        ax.tick_params(axis="x", labelsize=8, rotation=90 if serie.nunique() > 10 else 0)
        _estilo_ejes(ax, "y")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Relaciones entre variables
# ---------------------------------------------------------------------------
def graficar_mapa_correlacion(df, objetivo=VARIABLE_OBJETIVO, triangulo=False, figsize=(11, 9)):
    """Mapa de calor de correlaciones de Pearson entre variables numéricas (incluye el objetivo 0/1).

    Con `triangulo=True` muestra solo el triángulo inferior (sin la diagonal), más compacto.
    """
    corr = columnas_numericas(df).assign(**{objetivo: objetivo_binario(df, objetivo)}).corr()
    mascara = None
    if triangulo:   # oculta diagonal y triángulo superior; quita la fila y columna que quedan vacías
        mascara = np.triu(np.ones(corr.shape, dtype=bool))[1:, :-1]
        corr = corr.iloc[1:, :-1]
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(corr, mask=mascara, cmap="RdBu_r", vmin=-1, vmax=1, annot=True, fmt=".2f",
                annot_kws={"fontsize": 7}, cbar_kws={"label": "r de Pearson", "fraction": 0.046}, ax=ax)
    ax.set_title("Correlación entre variables numéricas")
    fig.tight_layout()
    return fig


def graficar_caja_por_grupo(df, variable, grupo=VARIABLE_OBJETIVO, niveles=("No", "Yes"), etiqueta=None,
                            titulo=None, ax=None):
    """Diagramas de caja de `variable` para cada nivel del grupo, con la media marcada."""
    fig, ax = plt.subplots(figsize=(7, 4)) if ax is None else (ax.figure, ax)
    sns.boxplot(data=df, x=variable, y=grupo, order=list(niveles), hue=grupo, hue_order=list(niveles),
                palette=[COLOR_PRINCIPAL, COLOR_ACENTO], saturation=1, boxprops={"alpha": 0.6}, width=0.5,
                showfliers=False, showmeans=True, legend=False, ax=ax,
                medianprops={"color": "black"},
                meanprops={"marker": "D", "markerfacecolor": "black", "markeredgecolor": "black"})
    medias = df.groupby(grupo)[variable].mean()
    for i, n in enumerate(niveles):
        ax.text(medias[n], i - 0.33, f"media = {medias[n]:.1f}", ha="center", fontsize=9)
    ax.set_yticks(range(len(niveles)), [f"{grupo} = {n}" for n in niveles])
    ax.set(xlabel=etiqueta or variable, ylabel="")
    ax.set_title(titulo or f"{etiqueta or variable} según {grupo} (◆ = media; sin valores atípicos)",
                 loc="left", fontsize=10)
    _estilo_ejes(ax)
    fig.tight_layout()
    return fig


def graficar_tasa_con_ic(df, categoria, objetivo=VARIABLE_OBJETIVO, orden=None, titulo=None,
                         etiqueta_x=None, ax=None):
    """Proporción de `objetivo` = Yes por categoría, con barras de error (IC 95 %) y la tasa global."""
    tabla = tasa_con_ic(df, categoria, objetivo)
    if orden is not None:
        tabla = tabla.reindex([o for o in orden if o in tabla.index])
    etiquetas = [str(int(i)) if isinstance(i, float) else str(i) for i in tabla.index]
    fig, ax = plt.subplots(figsize=(7, 4)) if ax is None else (ax.figure, ax)
    x = np.arange(len(tabla))
    ax.bar(x, tabla["tasa"] * 100, color=COLOR_PRINCIPAL, width=0.6, alpha=0.85)
    ax.errorbar(x, tabla["tasa"] * 100,
                yerr=[(tabla["tasa"] - tabla["li"]) * 100, (tabla["ls"] - tabla["tasa"]) * 100],
                fmt="none", ecolor="black", capsize=3, linewidth=1)
    alto = (tabla["ls"].max() * 100) * 1.15
    for xi, v in zip(x, tabla["tasa"] * 100):
        if v > alto * 0.12:   # etiqueta dentro de la barra (no choca con la línea de referencia)
            ax.text(xi, v / 2, f"{v:.1f}", ha="center", va="center", fontsize=8, color="white",
                    fontweight="bold")
        else:
            ax.text(xi, v + alto * 0.03, f"{v:.1f}", ha="center", fontsize=8)
    global_ = objetivo_binario(df, objetivo).mean() * 100
    ax.axhline(global_, color=COLOR_ACENTO, linestyle="--", linewidth=1.5, label=f"tasa global = {global_:.1f}%")
    ax.set_xticks(x, etiquetas)
    ax.set_xlabel(etiqueta_x or categoria)
    ax.set_ylabel(f"% con {objetivo} = Yes")
    ax.set_ylim(0, alto)
    ax.set_title(titulo or f"Tasa de {objetivo} = Yes según {categoria}", loc="left", fontsize=10)
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    _estilo_ejes(ax, "y")
    fig.tight_layout()
    return fig


def graficar_tasas_panel(df, paneles, objetivo=VARIABLE_OBJETIVO, figsize=(12, 4)):
    """Varios gráficos de `graficar_tasa_con_ic` lado a lado.

    `paneles`: lista de dicts con claves de `graficar_tasa_con_ic` (categoria, orden, titulo, etiqueta_x).
    """
    fig, axes = plt.subplots(1, len(paneles), figsize=figsize)
    for ax, panel in zip(np.atleast_1d(axes), paneles):
        graficar_tasa_con_ic(df, objetivo=objetivo, ax=ax, **panel)
    fig.tight_layout()
    return fig


def graficar_panel_pruebas(df, variable, exposicion, objetivo=VARIABLE_OBJETIVO, etiqueta=None,
                           etiqueta_exposicion=None, figsize=(12, 4)):
    """Figura de apoyo a las pruebas de hipótesis: (a) cajas de `variable` por clase del objetivo,
    (b) tasa del objetivo según `exposicion`, con IC 95 %."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize, gridspec_kw={"width_ratios": [1.4, 1]})
    graficar_caja_por_grupo(df, variable, objetivo, etiqueta=etiqueta, ax=ax1,
                            titulo=f"(a) {etiqueta or variable} según {objetivo} (◆ = media)")
    graficar_tasa_con_ic(df, exposicion, objetivo, orden=["No", "Yes"], ax=ax2,
                         etiqueta_x=etiqueta_exposicion or exposicion,
                         titulo=f"(b) Tasa de {objetivo} = Yes según {exposicion}")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Sumativa 2: remuestreo y simulación
# ---------------------------------------------------------------------------
def graficar_distribuciones_bootstrap(distribuciones, tabla, etiquetas=None, columnas=3):
    """Histograma de cada distribución bootstrap con los IC de S1 (clásico), BCa y por bloques."""
    nombres = list(distribuciones)
    etiquetas = etiquetas or {n: n for n in nombres}
    filas = int(np.ceil(len(nombres) / columnas))
    fig, axes = plt.subplots(filas, columnas, figsize=(4.4 * columnas, 3.1 * filas))
    axes = np.atleast_1d(axes).ravel()
    for ax, nombre in zip(axes, nombres):
        t = tabla.loc[nombre]
        sns.histplot(x=distribuciones[nombre], bins=50, color=COLOR_PRINCIPAL, edgecolor="white",
                     linewidth=0.3, ax=ax)
        for li, ls, color, estilo, etiqueta in [
            (t["s1_li"], t["s1_ls"], "black", "--", "IC clásico S1"),
            (t["bca_li"], t["bca_ls"], COLOR_ACENTO, "-", "BCa"),
            (t["bloq_li"], t["bloq_ls"], COLOR_REFERENCIA, ":", "bloques"),
        ]:
            ax.axvline(li, color=color, linestyle=estilo, linewidth=1.3, label=etiqueta)
            ax.axvline(ls, color=color, linestyle=estilo, linewidth=1.3)
        ax.set(xlabel="", ylabel="")
        ax.set_title(etiquetas[nombre], loc="left", fontsize=10)
        ax.tick_params(labelsize=8)
        ax.ticklabel_format(axis="x", useOffset=False, style="plain")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(fontsize=7, frameon=False, loc="upper left")
    for ax in axes[len(nombres):]:
        ax.set_visible(False)
    fig.tight_layout()
    return fig


def graficar_permutaciones(res_medias, res_chi_iid, res_chi_bloques, etiqueta_medias, etiqueta_chi):
    """(a) Nula de permutación de la diferencia de medias. (b) Nula del χ² iid vs. por bloques."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 3.8))
    sns.histplot(x=res_medias["nula"], bins=50, color=COLOR_PRINCIPAL, edgecolor="white", linewidth=0.3, ax=ax1)
    borde = np.abs(res_medias["nula"]).max() * 1.6
    ax1.set_xlim(-borde, borde)
    ax1.annotate(f"observado = {res_medias['observado']:.1f} →\n({res_medias['z_equivalente']:.0f} desv. est. de la\nnula; fuera del eje)",
                 xy=(borde, ax1.get_ylim()[1] * 0.75), xytext=(-4, 0), textcoords="offset points", ha="right",
                 color=COLOR_ACENTO, fontsize=9)
    ax1.set(xlabel=etiqueta_medias, ylabel="Frecuencia")
    ax1.set_title("(a) Diferencia de medias bajo H0 (10.000 permutaciones)", loc="left", fontsize=10)

    limite = np.quantile(res_chi_bloques["nula"], 0.999)
    for res, color, nombre in [(res_chi_iid, COLOR_PRINCIPAL, "días permutados"),
                               (res_chi_bloques, COLOR_ACENTO, "bloques permutados")]:
        sns.histplot(x=np.minimum(res["nula"], limite), bins=60, stat="density", element="step", fill=False,
                     color=color, linewidth=1.5, label=f"{nombre} (P95 = {res['percentil_95_nula']:.1f})", ax=ax2)
    ax2.set_xlim(0, limite * 1.05)
    ax2.annotate(f"observado = {res_chi_iid['observado']:.1f} →\n(fuera del eje)", xy=(limite, 0),
                 xytext=(0, 40), textcoords="offset points", ha="right", color=COLOR_ACENTO, fontsize=9)
    ax2.set(xlabel=etiqueta_chi, ylabel="Densidad")
    ax2.set_title("(b) χ² bajo H0: días vs. bloques estación × mes", loc="left", fontsize=10)
    ax2.legend(fontsize=8, frameon=False)
    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def graficar_estabilidad_correlaciones(tabla, por_estacion):
    """r global con IC bootstrap por bloques (barra) y r de cada estación (puntos grises)."""
    nombres = list(tabla.index)
    fig, ax = plt.subplots(figsize=(8, 0.62 * len(nombres) + 1.2))
    for i, nombre in enumerate(nombres):
        r_est = por_estacion[nombre].to_numpy()
        jitter = np.random.default_rng(i).uniform(-0.15, 0.15, len(r_est))
        ax.scatter(r_est, np.full(len(r_est), i) + jitter, s=10, color="#9a9a9a", alpha=0.7,
                   label="r por estación" if i == 0 else None, zorder=2)
        t = tabla.loc[nombre]
        ax.errorbar(t["r"], i, xerr=[[t["r"] - t["bloq_li"]], [t["bloq_ls"] - t["r"]]], fmt="D",
                    color=COLOR_ACENTO, markersize=6, capsize=4, zorder=3,
                    label="r global e IC 95 % por bloques" if i == 0 else None)
    ax.axvline(0, color=COLOR_REFERENCIA, linewidth=1)
    ax.set_yticks(range(len(nombres)), nombres, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(-1, 1)
    ax.set_xlabel("Correlación de Pearson")
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    _estilo_ejes(ax)
    fig.tight_layout()
    return fig


def graficar_montecarlo(resumen_markov, resumen_indep, resumen_obs, conv, umbral_seco, base, sens,
                        etiqueta_indicador):
    """Panel 2×2: (a) días de lluvia/mes, (b) racha seca máxima, (c) convergencia, (d) sensibilidad."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.2))
    series = [(resumen_markov, COLOR_ACENTO, "Markov (S1)"), (resumen_indep, COLOR_PRINCIPAL, "sin persistencia"),
              (resumen_obs, "black", "observado")]
    for ax, col, titulo in [(axes[0, 0], "dias_lluvia", "(a) Días con lluvia en 30 días"),
                            (axes[0, 1], "racha_seca", "(b) Racha seca más larga en 30 días")]:
        maximo = int(max(r[col].max() for r, _, _ in series))
        bins = np.arange(-0.5, maximo + 1.5)
        for r, color, nombre in series:
            sns.histplot(x=r[col], bins=bins, stat="probability", element="step", fill=False, color=color,
                         linewidth=1.6, label=nombre, ax=ax)
        ax.set(xlabel="días", ylabel="Proporción de meses")
        ax.set_title(titulo, loc="left", fontsize=10)
    axes[0, 1].axvline(umbral_seco - 0.5, color=COLOR_REFERENCIA, linestyle=":", linewidth=1)
    axes[0, 0].legend(fontsize=8, frameon=False)

    ax = axes[1, 0]
    ax.plot(conv["iteracion"], conv["media"], color=COLOR_ACENTO, linewidth=1.4, label="estimación acumulada")
    ax.fill_between(conv["iteracion"], conv["media"] - 1.96 * conv["ee_mc"], conv["media"] + 1.96 * conv["ee_mc"],
                    color=COLOR_ACENTO, alpha=0.2, label="± 1,96 EE Monte Carlo")
    ax.set_xscale("log")
    ax.set_ylim(0, 1)
    ax.set(xlabel="iteraciones (escala log)", ylabel=etiqueta_indicador)
    ax.set_title("(c) Convergencia", loc="left", fontsize=10)
    ax.legend(fontsize=8, frameon=False)

    ax = axes[1, 1]
    y = np.arange(len(sens))
    for i, (nombre, fila) in enumerate(sens.iterrows()):
        ax.plot([fila["bajo"], fila["alto"]], [i, i], color=COLOR_PRINCIPAL, linewidth=8, solid_capstyle="butt")
        ax.text(fila["bajo"], i + 0.32, "−20 %", ha="center", fontsize=8)
        ax.text(fila["alto"], i + 0.32, "+20 %", ha="center", fontsize=8)
    ax.axvline(base, color=COLOR_ACENTO, linewidth=1.5, label=f"base = {base:.3f}")
    ax.set_yticks(y, sens.index, fontsize=9)
    ax.set_ylim(-0.7, len(sens) - 0.3)
    ax.set_xlabel(etiqueta_indicador)
    ax.set_title("(d) Sensibilidad a los parámetros de S1 (±20 %)", loc="left", fontsize=10)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    for ax in axes.ravel():
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def graficar_jackknife_estaciones(valores, ic_s1, etiquetas):
    """Estimación al dejar fuera cada estación (puntos) frente al IC clásico y ajustado de S1 (bandas)."""
    fig, axes = plt.subplots(1, len(etiquetas), figsize=(5.8 * len(etiquetas), 3.4))
    for ax, (col, titulo) in zip(np.atleast_1d(axes), etiquetas.items()):
        v = valores[col].sort_values()
        ax.scatter(v.values, range(len(v)), s=12, color=COLOR_PRINCIPAL, zorder=3)
        li, ls, li_aj, ls_aj = ic_s1[col]
        ax.axvspan(li_aj, ls_aj, color=COLOR_ACENTO, alpha=0.15, label="IC ajustado S1")
        ax.axvspan(li, ls, color=COLOR_ACENTO, alpha=0.35, label="IC clásico S1")
        for nombre in [v.index[0], v.index[-1]]:
            ax.annotate(nombre, (v[nombre], list(v.index).index(nombre)), xytext=(4, 0),
                        textcoords="offset points", fontsize=8, va="center")
        ax.set_yticks([])
        ax.set(xlabel="estimación sin esa estación", ylabel="49 estaciones (ordenadas)")
        ax.set_title(titulo, loc="left", fontsize=10)
        ax.spines[["top", "right", "left"]].set_visible(False)
    np.atleast_1d(axes)[0].legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Modelamiento predictivo (Formativa 2 / Sumativa 3)
# ---------------------------------------------------------------------------
def graficar_odds_ratios(tabla, etiquetas=None, ax=None):
    """Odds ratios con su IC 95 % en escala logarítmica (sin el intercepto). OR = 1: sin efecto."""
    t = tabla.drop(index="const", errors="ignore").sort_values("OR")
    etiquetas = etiquetas or {}
    fig, ax = plt.subplots(figsize=(7, 0.6 * len(t) + 1.4)) if ax is None else (ax.figure, ax)
    y = np.arange(len(t))
    colores = [COLOR_ACENTO if o > 1 else COLOR_PRINCIPAL for o in t["OR"]]
    ax.errorbar(t["OR"], y, xerr=[t["OR"] - t["OR_li"], t["OR_ls"] - t["OR"]], fmt="none", ecolor="black",
                capsize=4, linewidth=1)
    ax.scatter(t["OR"], y, color=colores, s=60, zorder=3)
    for yi, o in zip(y, t["OR"]):
        ax.text(o, yi + 0.25, f"{o:.2f}", ha="center", fontsize=9)
    ax.axvline(1, color=COLOR_REFERENCIA, linestyle="--", linewidth=1)
    ax.set_xscale("log")
    marcas = [m for m in (0.25, 0.5, 1, 2, 4, 8) if t["OR_li"].min() / 1.3 <= m <= t["OR_ls"].max() * 1.3]
    ax.set_xticks(marcas, [f"{m:g}".replace(".", ",") for m in marcas])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_yticks(y, [etiquetas.get(i, i) for i in t.index])
    ax.set_xlabel("Odds ratio (escala log; IC 95 %)")
    ax.set_title("Odds ratios del modelo logístico", loc="left", fontsize=10)
    _estilo_ejes(ax)
    fig.tight_layout()
    return fig


def graficar_matriz_confusion(y_real, prob, umbrales, etiquetas=("No llueve", "Llueve")):
    """Matrices de confusión (conteo y % por fila real) para uno o más umbrales de decisión."""
    from sklearn.metrics import confusion_matrix
    umbrales = list(np.atleast_1d(umbrales))
    fig, axes = plt.subplots(1, len(umbrales), figsize=(4.6 * len(umbrales), 3.9))
    for ax, (nombre, u) in zip(np.atleast_1d(axes), [(f"umbral = {u:.2f}", u) for u in umbrales]):
        cm = confusion_matrix(y_real, (np.asarray(prob) >= u).astype(int), labels=[0, 1])
        pct = cm / cm.sum(axis=1, keepdims=True) * 100
        anot = np.array([[f"{cm[i, j]:,}\n({pct[i, j]:.1f}%)".replace(",", ".") for j in range(2)] for i in range(2)])
        sns.heatmap(pct, annot=anot, fmt="", cmap="Blues", vmin=0, vmax=100, cbar=False, ax=ax,
                    xticklabels=etiquetas, yticklabels=etiquetas, annot_kws={"fontsize": 10})
        ax.set(xlabel="Predicción", ylabel="Real")
        ax.set_title(f"Matriz de confusión ({nombre})", loc="left", fontsize=10)
    fig.tight_layout()
    return fig


def graficar_roc(roc, auc, puntos=None):
    """Curva ROC con su AUC, la diagonal del azar y puntos de operación marcados ({nombre: (fpr, tpr)})."""
    fig, ax = plt.subplots(figsize=(5.6, 5))
    ax.plot(roc["fpr"], roc["tpr"], color=COLOR_PRINCIPAL, linewidth=2, label=f"Modelo (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], color=COLOR_REFERENCIA, linestyle="--", linewidth=1, label="Azar (AUC = 0,5)")
    for (nombre, (x, y)), marcador in zip((puntos or {}).items(), ["o", "s", "^"]):
        ax.plot(x, y, marcador, color=COLOR_ACENTO, markersize=8, label=nombre)
    ax.set(xlabel="Tasa de falsos positivos (1 − especificidad)", ylabel="Tasa de verdaderos positivos (recall)",
           xlim=(0, 1), ylim=(0, 1.01))
    ax.set_title("Curva ROC (conjunto de prueba)", loc="left", fontsize=10)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def graficar_umbral(curva_f1, umbral_elegido, y_real, prob):
    """(a) F1 en entrenamiento según el umbral. (b) Distribución de probabilidades predichas por clase."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.6))
    ax1.plot(curva_f1.index, curva_f1.values, color=COLOR_PRINCIPAL, linewidth=2)
    ax1.axvline(0.5, color=COLOR_REFERENCIA, linestyle=":", linewidth=1, label="umbral 0,5")
    ax1.axvline(umbral_elegido, color=COLOR_ACENTO, linestyle="--", linewidth=1.5,
                label=f"máx. F1 = {umbral_elegido:.2f}")
    ax1.set(xlabel="umbral de decisión", ylabel="F1 (entrenamiento)")
    ax1.set_title("(a) F1 según el umbral (entrenamiento)", loc="left", fontsize=10)
    ax1.legend(fontsize=8, frameon=False)
    y = np.asarray(y_real)
    for clase, color, nombre in [(0, COLOR_PRINCIPAL, "No llueve"), (1, COLOR_ACENTO, "Llueve")]:
        sns.histplot(x=np.asarray(prob)[y == clase], bins=40, stat="density", element="step", fill=False,
                     color=color, linewidth=1.5, label=nombre, ax=ax2)
    ax2.axvline(0.5, color=COLOR_REFERENCIA, linestyle=":", linewidth=1)
    ax2.axvline(umbral_elegido, color=COLOR_ACENTO, linestyle="--", linewidth=1.5)
    ax2.set(xlabel="probabilidad predicha de lluvia mañana", ylabel="Densidad")
    ax2.set_title("(b) Probabilidades predichas por clase real (prueba)", loc="left", fontsize=10)
    ax2.legend(fontsize=8, frameon=False)
    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig
