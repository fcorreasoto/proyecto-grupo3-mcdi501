"""Métodos de remuestreo: bootstrap (percentil, BCa, por bloques), permutación y jackknife.

Con n ≈ 140.000 observaciones, remuestrear índices 10.000 veces sería lento. Se usan formulaciones
exactas y equivalentes:

- Bootstrap de una media: remuestrear n valores con reemplazo equivale a sacar conteos
  Multinomial(n, frecuencias) sobre los valores únicos de la variable.
- Permutación de etiquetas de grupo: la suma del grupo 1 sigue una distribución hipergeométrica
  multivariada sobre los valores únicos.
- Bootstrap por bloques: se remuestrean bloques (estación × mes) con reemplazo usando estadísticos
  suficientes por bloque (sumas y conteos), lo que conserva la dependencia dentro de cada bloque.
- Jackknife de la media: los valores "dejando uno fuera" tienen forma cerrada.
"""
import numpy as np
import pandas as pd
from scipy import stats

from src.config import VARIABLE_OBJETIVO
from src.utilidades import objetivo_binario


# ---------------------------------------------------------------------------
# Bloques para remuestreo con dependencia
# ---------------------------------------------------------------------------
def columna_bloque(df):
    """Identificador de bloque estación × mes (p. ej. 'Albury_2008-12'), para el bootstrap por bloques."""
    return df["Location"] + "_" + pd.to_datetime(df["Date"]).dt.strftime("%Y-%m")


# ---------------------------------------------------------------------------
# Intervalos bootstrap
# ---------------------------------------------------------------------------
def bootstrap_media(x, B, rng):
    """Distribución bootstrap no paramétrica exacta de la media (B remuestras con reemplazo)."""
    x = np.asarray(x, dtype=float)
    valores, conteos = np.unique(x, return_counts=True)
    n = len(x)
    remuestras = rng.multinomial(n, conteos / n, size=B)   # conteos de cada valor en cada remuestra
    return remuestras @ valores / n


def ic_percentil(theta_b, confianza=0.95):
    """IC bootstrap por método percentil."""
    alfa = (1 - confianza) / 2
    return tuple(np.quantile(theta_b, [alfa, 1 - alfa]))


def aceleracion_media(x):
    """Aceleración BCa de la media vía jackknife en forma cerrada: Σd³ / (6·(Σd²)^{3/2}), d = x − x̄."""
    d = np.asarray(x, dtype=float) - np.mean(x)
    return float((d ** 3).sum() / (6 * ((d ** 2).sum()) ** 1.5))


def aceleracion_jackknife(theta_jack):
    """Aceleración BCa a partir de estimaciones jackknife (dejando un elemento o bloque fuera)."""
    d = np.mean(theta_jack) - np.asarray(theta_jack, dtype=float)
    return float((d ** 3).sum() / (6 * ((d ** 2).sum()) ** 1.5))


def ic_bca(theta_b, theta_hat, aceleracion, confianza=0.95):
    """IC bootstrap BCa (Efron, 1987). Devuelve (li, ls, z0, a).

    z0 corrige el sesgo (fracción de remuestras bajo la estimación) y `aceleracion` la asimetría.
    """
    theta_b = np.asarray(theta_b)
    z0 = stats.norm.ppf((theta_b < theta_hat).mean() + 0.5 * (theta_b == theta_hat).mean())
    alfa = (1 - confianza) / 2
    z = stats.norm.ppf([alfa, 1 - alfa])
    cuantiles = stats.norm.cdf(z0 + (z0 + z) / (1 - aceleracion * (z0 + z)))
    li, ls = np.quantile(theta_b, cuantiles)
    return li, ls, z0, aceleracion


def bootstrap_bloques_media(df, variable, B, rng, bloque="bloque"):
    """Distribución bootstrap de la media remuestreando bloques completos con reemplazo."""
    g = df.dropna(subset=[variable]).groupby(bloque)[variable].agg(["sum", "count"])
    sumas, conteos = g["sum"].to_numpy(), g["count"].to_numpy()
    k = len(g)
    idx = rng.integers(0, k, size=(B, k))
    return sumas[idx].sum(axis=1) / conteos[idx].sum(axis=1)


def validar_ic_bootstrap(df, variables, ic_s1, B, rng, bloque="bloque", confianza=0.95):
    """Compara, para cada parámetro, el IC de S1 con bootstrap percentil, BCa y por bloques.

    Parámetros
    ----------
    variables : dict {nombre_parametro: columna}. La columna `VARIABLE_OBJETIVO` se trata como
        proporción (se convierte a 0/1).
    ic_s1 : DataFrame indexado por nombre_parametro con columnas li, ls (IC clásico de S1) y,
        si existe, li_ajustado, ls_ajustado.

    Devuelve (tabla, distribuciones) con las distribuciones bootstrap iid para graficar.
    """
    filas, distribuciones = [], {}
    for nombre, col in variables.items():
        datos = df.assign(_v=objetivo_binario(df) if col == VARIABLE_OBJETIVO else df[col])
        x = datos["_v"].dropna().to_numpy(dtype=float)
        theta = x.mean()
        tb = bootstrap_media(x, B, rng)
        pl, ps = ic_percentil(tb, confianza)
        bl, bs, z0, a = ic_bca(tb, theta, aceleracion_media(x), confianza)
        tbb = bootstrap_bloques_media(datos, "_v", B, rng, bloque)
        kl, ks = ic_percentil(tbb, confianza)
        s1 = ic_s1.loc[nombre]
        filas.append({
            "parametro": nombre, "n": len(x), "estimacion": theta,
            "s1_li": s1["li"], "s1_ls": s1["ls"],
            "s1aj_li": s1.get("li_ajustado", np.nan), "s1aj_ls": s1.get("ls_ajustado", np.nan),
            "perc_li": pl, "perc_ls": ps, "bca_li": bl, "bca_ls": bs, "z0": z0, "a": a,
            "bloq_li": kl, "bloq_ls": ks,
            "ancho_s1": s1["ls"] - s1["li"], "ancho_bca": bs - bl, "ancho_bloques": ks - kl,
        })
        distribuciones[nombre] = tb
    return pd.DataFrame(filas).set_index("parametro"), distribuciones


# ---------------------------------------------------------------------------
# Tests de permutación
# ---------------------------------------------------------------------------
def valor_p_permutacion(nula, observado, bilateral=True):
    """Valor p de permutación con la corrección (b + 1)/(B + 1) (Phipson y Smyth, 2010)."""
    nula = np.asarray(nula)
    extremos = (np.abs(nula) >= abs(observado)) if bilateral else (nula >= observado)
    return (extremos.sum() + 1) / (len(nula) + 1)


def permutacion_diferencia_medias(df, variable, grupo=VARIABLE_OBJETIVO, niveles=("Yes", "No"), B=10_000,
                                  rng=None):
    """Test de permutación (exacto en distribución) para la diferencia de medias entre dos grupos.

    Bajo H0 las etiquetas de grupo son intercambiables: la suma del grupo 1 en una permutación sigue
    una hipergeométrica multivariada sobre los valores únicos.
    """
    d = df[df[grupo].isin(niveles)].dropna(subset=[variable])
    x = d[variable].to_numpy(dtype=float)
    g1 = (d[grupo] == niveles[0]).to_numpy()
    n, n1 = len(x), int(g1.sum())
    observado = x[g1].mean() - x[~g1].mean()
    valores, conteos = np.unique(x, return_counts=True)
    suma1 = rng.multivariate_hypergeometric(conteos, n1, size=B) @ valores
    nula = suma1 / n1 - (x.sum() - suma1) / (n - n1)
    return {"observado": observado, "nula": nula, "p_valor": valor_p_permutacion(nula, observado),
            "nula_sd": nula.std(), "z_equivalente": observado / nula.std()}


def _chi2_desde_tabla(si, tamanos, total_si, total):
    """χ² de independencia para una tabla k×2 dada la columna de éxitos por fila (vectorizado)."""
    no = tamanos - si
    e_si = tamanos * total_si / total
    e_no = tamanos * (total - total_si) / total
    return ((si - e_si) ** 2 / e_si + (no - e_no) ** 2 / e_no).sum(axis=-1)


def permutacion_chi2(df, variable, objetivo=VARIABLE_OBJETIVO, B=10_000, rng=None, bloque=None,
                     exito="Yes"):
    """Test de permutación para el χ² de independencia entre `variable` y el objetivo.

    - `bloque=None`: permuta las etiquetas del objetivo entre observaciones (supone intercambiabilidad
      de días individuales). El nº de éxitos por categoría sigue una hipergeométrica multivariada.
    - `bloque="bloque"`: permuta la categoría entre bloques completos (estación × mes), conservando la
      dependencia entre días del mismo bloque.
    """
    d = df.dropna(subset=[variable, objetivo])
    y = (d[objetivo] == exito).to_numpy()
    cat = d[variable].astype(str).to_numpy()
    categorias = np.unique(cat)
    codigos = np.searchsorted(categorias, cat)
    tamanos = np.bincount(codigos, minlength=len(categorias)).astype(float)
    si = np.bincount(codigos, weights=y, minlength=len(categorias))
    total, total_si = len(y), y.sum()
    observado = float(_chi2_desde_tabla(si, tamanos, total_si, total))
    if bloque is None:
        si_perm = rng.multivariate_hypergeometric(tamanos.astype(int), int(total_si), size=B)
        nula = _chi2_desde_tabla(si_perm, tamanos, total_si, total)
    else:
        g = d.assign(_y=y, _c=codigos).groupby(bloque).agg(c=("_c", "first"), n=("_y", "size"), s=("_y", "sum"))
        cods, nb, sb = g["c"].to_numpy(), g["n"].to_numpy(float), g["s"].to_numpy(float)
        nula = np.empty(B)
        for b in range(B):
            p = rng.permutation(cods)
            nula[b] = _chi2_desde_tabla(np.bincount(p, weights=sb, minlength=len(categorias)),
                                        np.bincount(p, weights=nb, minlength=len(categorias)), total_si, total)
    return {"observado": observado, "nula": nula, "p_valor": valor_p_permutacion(nula, observado, bilateral=False),
            "percentil_95_nula": np.quantile(nula, 0.95), "gl": len(categorias) - 1}


# ---------------------------------------------------------------------------
# Correlaciones
# ---------------------------------------------------------------------------
def _serie(df, columna):
    return objetivo_binario(df) if columna == VARIABLE_OBJETIVO else df[columna]


def bootstrap_correlacion_bloques(df, a, b, B, rng, bloque="bloque", confianza=0.95):
    """r de Pearson: IC de Fisher (supone independencia) e IC bootstrap por bloques (percentil)."""
    d = pd.DataFrame({"x": _serie(df, a), "y": _serie(df, b), "bloque": df[bloque]}).dropna()
    r_obs = d["x"].corr(d["y"])
    z, se = np.arctanh(r_obs), 1 / np.sqrt(len(d) - 3)
    zc = stats.norm.ppf(1 - (1 - confianza) / 2)
    suf = d.assign(xx=d.x ** 2, yy=d.y ** 2, xy=d.x * d.y).groupby("bloque").agg(
        n=("x", "size"), sx=("x", "sum"), sy=("y", "sum"), sxx=("xx", "sum"), syy=("yy", "sum"), sxy=("xy", "sum"))
    suf = suf.to_numpy()
    idx = rng.integers(0, len(suf), size=(B, len(suf)))
    n, sx, sy, sxx, syy, sxy = suf[idx].sum(axis=1).T
    r_b = (sxy - sx * sy / n) / np.sqrt((sxx - sx ** 2 / n) * (syy - sy ** 2 / n))
    li, ls = ic_percentil(r_b, confianza)
    return {"r": r_obs, "n": len(d), "fisher_li": np.tanh(z - zc * se), "fisher_ls": np.tanh(z + zc * se),
            "bloq_li": li, "bloq_ls": ls, "distribucion": r_b}


def correlacion_por_grupo(df, a, b, grupo="Location", minimo=100):
    """r de Pearson calculada dentro de cada grupo (estación) con al menos `minimo` pares."""
    d = pd.DataFrame({"x": _serie(df, a), "y": _serie(df, b), "g": df[grupo]}).dropna()
    r = d.groupby("g").apply(lambda q: q["x"].corr(q["y"]) if len(q) >= minimo else np.nan, include_groups=False)
    return r.dropna()


def estabilidad_correlaciones(df, pares, B, rng, bloque="bloque"):
    """Tabla de estabilidad: r, IC de Fisher, IC bootstrap por bloques y rango entre estaciones.

    `pares`: dict {nombre: (columna_a, columna_b)}.
    """
    filas, distribuciones, por_estacion = [], {}, {}
    for nombre, (a, b) in pares.items():
        res = bootstrap_correlacion_bloques(df, a, b, B, rng, bloque)
        r_est = correlacion_por_grupo(df, a, b)
        distribuciones[nombre], por_estacion[nombre] = res.pop("distribucion"), r_est
        filas.append({"par": nombre, **res, "ancho_bloques": res["bloq_ls"] - res["bloq_li"],
                      "incluye_cero": res["bloq_li"] <= 0 <= res["bloq_ls"],
                      "n_estaciones": len(r_est), "r_est_min": r_est.min(), "r_est_max": r_est.max(),
                      "mismo_signo_en_estaciones": bool((np.sign(r_est) == np.sign(res["r"])).all())})
    return pd.DataFrame(filas).set_index("par"), distribuciones, por_estacion


# ---------------------------------------------------------------------------
# Jackknife
# ---------------------------------------------------------------------------
def jackknife_por_grupo(df, estadisticos, grupo="Location"):
    """Recalcula cada estadístico dejando fuera un grupo (estación) a la vez.

    `estadisticos`: dict {nombre: función(df) -> float}. Devuelve un DataFrame (grupo × estadístico)
    y un resumen con el valor completo, el rango jackknife, el error estándar jackknife y el grupo
    más influyente.
    """
    completos = {n: f(df) for n, f in estadisticos.items()}
    grupos = df[grupo].unique()
    valores = pd.DataFrame({g: {n: f(df[df[grupo] != g]) for n, f in estadisticos.items()} for g in grupos}).T
    k = len(grupos)
    resumen = pd.DataFrame({
        "completo": pd.Series(completos),
        "jk_min": valores.min(), "jk_max": valores.max(),
        "ee_jackknife": np.sqrt((k - 1) / k * ((valores - valores.mean()) ** 2).sum()),
        "grupo_mas_influyente": (valores - pd.Series(completos)).abs().idxmax(),
        "cambio_maximo": (valores - pd.Series(completos)).abs().max(),
    })
    return valores, resumen


def influencia_media(x, top=5):
    """Influencia jackknife de cada observación sobre la media: cambio al eliminarla, en forma cerrada."""
    x = pd.Series(x).dropna()
    n = len(x)
    cambio = (x.mean() - x) / (n - 1)          # media sin i − media completa
    orden = cambio.abs().sort_values(ascending=False).index[:top]
    return pd.DataFrame({"valor": x[orden], "cambio_media": cambio[orden]})
