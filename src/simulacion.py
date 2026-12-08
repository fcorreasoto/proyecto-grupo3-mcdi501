"""Simulación Monte Carlo y datos sintéticos construidos con parámetros estimados en S1.

- Cadena de Markov de dos estados (lluvia / sin lluvia) con las probabilidades de transición
  estimadas en S1: P(lluvia mañana | lluvia hoy) y P(lluvia mañana | sin lluvia hoy).
- Comparación con un modelo sin persistencia (Bernoulli independiente con la tasa base de S1).
- Convergencia (media acumulada y error estándar Monte Carlo) y análisis de sensibilidad.
- Series AR(1) sintéticas para evaluar la cobertura real de los intervalos de confianza de S1.
"""
import numpy as np
import pandas as pd
from scipy import stats


# ---------------------------------------------------------------------------
# Cadena de Markov de lluvia
# ---------------------------------------------------------------------------
def probabilidad_estacionaria(p11, p01):
    """Proporción de días con lluvia a largo plazo de la cadena: p01 / (1 − p11 + p01)."""
    return p01 / (1 - p11 + p01)


def simular_markov(p11, p01, dias, iteraciones, rng=None, p_inicio=None, u=None):
    """Simula `iteraciones` secuencias de `dias` días (True = llueve).

    p11 = P(lluvia mañana | lluvia hoy); p01 = P(lluvia mañana | sin lluvia hoy). El primer día se
    sortea con la probabilidad estacionaria si `p_inicio` es None. Si se entrega `u` (matriz de
    uniformes iteraciones × dias) se usan esos números aleatorios: permite comparar escenarios con
    números aleatorios comunes.
    """
    p_inicio = probabilidad_estacionaria(p11, p01) if p_inicio is None else p_inicio
    x = np.empty((iteraciones, dias), dtype=bool)
    u = rng.random((iteraciones, dias)) if u is None else u
    x[:, 0] = u[:, 0] < p_inicio
    for t in range(1, dias):
        x[:, t] = u[:, t] < np.where(x[:, t - 1], p11, p01)
    return x


def simular_independiente(p, dias, iteraciones, rng):
    """Modelo sin persistencia: cada día llueve con probabilidad p, independiente del anterior."""
    return rng.random((iteraciones, dias)) < p


def racha_maxima(x, valor):
    """Longitud de la racha más larga de días iguales a `valor` en cada fila de una matriz booleana."""
    coincide = (np.asarray(x) == valor).astype(np.int32)
    actual = np.zeros(len(coincide), dtype=np.int32)
    mejor = np.zeros(len(coincide), dtype=np.int32)
    for t in range(coincide.shape[1]):
        actual = (actual + 1) * coincide[:, t]
        mejor = np.maximum(mejor, actual)
    return mejor


def resumir_meses(x):
    """Estadísticos por mes simulado/observado: días de lluvia y rachas máximas seca y lluviosa."""
    return pd.DataFrame({
        "dias_lluvia": np.asarray(x).sum(axis=1),
        "racha_seca": racha_maxima(x, False),
        "racha_lluvia": racha_maxima(x, True),
    })


def meses_observados(df, dias=30, con_estacion=False):
    """Matriz booleana (meses × `dias`) con RainToday de cada mes estación-calendario completo.

    Solo usa meses sin días faltantes ni RainToday ausente y con al menos `dias` días (excluye
    febrero si `dias` = 30), para comparar con la simulación. Con `con_estacion=True` devuelve además
    la estación meteorológica de cada mes.
    """
    d = df.dropna(subset=["RainToday"]).assign(_mes=pd.to_datetime(df["Date"]).dt.to_period("M"))
    filas, estaciones = [], []
    for (estacion, mes), g in d.groupby(["Location", "_mes"]):
        if len(g) == mes.days_in_month >= dias:
            filas.append((g.sort_values("Date")["RainToday"] == "Yes").to_numpy()[:dias])
            estaciones.append(estacion)
    x = np.vstack(filas)
    return (x, np.array(estaciones)) if con_estacion else x


def indicadores_decision(resumen, umbral_seco=10, umbral_lluvia=3):
    """Indicadores para decidir: medias y probabilidades de rachas largas en un mes."""
    return pd.Series({
        "dias_lluvia_media": resumen["dias_lluvia"].mean(),
        "dias_lluvia_sd": resumen["dias_lluvia"].std(),
        "dias_lluvia_p5": resumen["dias_lluvia"].quantile(0.05),
        "dias_lluvia_p95": resumen["dias_lluvia"].quantile(0.95),
        "racha_seca_media": resumen["racha_seca"].mean(),
        f"p_racha_seca_{umbral_seco}": (resumen["racha_seca"] >= umbral_seco).mean(),
        "racha_lluvia_media": resumen["racha_lluvia"].mean(),
        f"p_racha_lluvia_{umbral_lluvia}": (resumen["racha_lluvia"] >= umbral_lluvia).mean(),
    })


def convergencia(valores):
    """Media acumulada y su error estándar Monte Carlo (s/√k) a lo largo de las iteraciones."""
    v = np.asarray(valores, dtype=float)
    k = np.arange(1, len(v) + 1)
    media = np.cumsum(v) / k
    var = np.cumsum(v ** 2) / k - media ** 2
    return pd.DataFrame({"iteracion": k, "media": media, "ee_mc": np.sqrt(np.maximum(var, 0) / k)})


def sensibilidad_markov(p11, p01, u, indicador, variacion=0.2):
    """Análisis de sensibilidad de un paso a la vez: ±`variacion` relativa en p11 y p01.

    Todos los escenarios usan la misma matriz de uniformes `u` (números aleatorios comunes): las
    diferencias entre escenarios se deben solo al cambio de parámetro, no al azar de la simulación.
    `indicador`: función(resumen) -> float. Devuelve el valor base y el rango para cada parámetro.
    """
    iteraciones, dias = u.shape
    simular = lambda a, b: indicador(resumir_meses(simular_markov(a, b, dias, iteraciones, u=u)))
    base = simular(p11, p01)
    filas = []
    for nombre, (v11, v01) in {
        "p11 (persistencia)": ((p11 * (1 - variacion), p01), (p11 * (1 + variacion), p01)),
        "p01 (inicio de lluvia)": ((p11, p01 * (1 - variacion)), (p11, p01 * (1 + variacion))),
    }.items():
        bajo, alto = simular(*v11), simular(*v01)
        filas.append({"parametro": nombre, "bajo": bajo, "alto": alto, "rango": abs(alto - bajo)})
    return base, pd.DataFrame(filas).set_index("parametro")


# ---------------------------------------------------------------------------
# Cobertura de intervalos de confianza con datos sintéticos
# ---------------------------------------------------------------------------
def simular_ar1(rho, sd, n, iteraciones, rng, media=0.0, innovaciones="normal"):
    """Series AR(1) estacionarias con autocorrelación `rho` y desviación estándar marginal `sd`.

    `innovaciones="t3"` usa errores t de Student con 3 g.l. (colas pesadas) reescalados a la misma
    varianza, para probar la robustez frente a una distribución alternativa.
    """
    y = np.empty((iteraciones, n))
    y[:, 0] = rng.normal(0, sd, iteraciones)
    escala = sd * np.sqrt(1 - rho ** 2)
    if innovaciones == "t3":
        e = rng.standard_t(3, (iteraciones, n)) / np.sqrt(3) * escala   # Var(t3) = 3
    else:
        e = rng.normal(0, escala, (iteraciones, n))
    for t in range(1, n):
        y[:, t] = rho * y[:, t - 1] + e[:, t]
    return y + media


def cobertura_ic_media(series, media_real=0.0, confianza=0.95):
    """Cobertura empírica del IC normal (supone independencia) y del IC ajustado por n efectivo (S1)."""
    n = series.shape[1]
    m = series.mean(axis=1)
    s = series.std(axis=1, ddof=1)
    c = series - m[:, None]
    rho1 = (c[:, 1:] * c[:, :-1]).sum(axis=1) / (c ** 2).sum(axis=1)
    n_ef = n * (1 - rho1) / (1 + rho1)
    z = stats.norm.ppf(1 - (1 - confianza) / 2)
    error = np.abs(m - media_real)
    return pd.Series({
        "cobertura_normal": (error <= z * s / np.sqrt(n)).mean(),
        "cobertura_ajustada": (error <= z * s / np.sqrt(n_ef)).mean(),
        "rho1_estimado_medio": rho1.mean(),
        "n_ef_medio": n_ef.mean(),
    })
