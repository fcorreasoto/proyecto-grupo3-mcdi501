"""Modelamiento predictivo: preparación, regresión logística, diagnóstico y métricas de clasificación.

- Preparación: variables 0/1, filas completas en las variables del modelo, partición temporal y
  estandarización ajustada solo con entrenamiento (sin fuga de información hacia la prueba).
- Modelo: regresión logística con statsmodels (resumen, errores estándar, valores p) y odds ratios.
- Diagnóstico: VIF (multicolinealidad).
- Evaluación: matriz de confusión, accuracy, precision, recall, F1, ROC/AUC, umbral elegido en
  entrenamiento e IC del AUC por bootstrap por bloques (recomendación de S2).
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor

from src.config import VARIABLE_OBJETIVO


# ---------------------------------------------------------------------------
# Preparación de datos
# ---------------------------------------------------------------------------
def preparar_datos_modelo(df, predictores, objetivo=VARIABLE_OBJETIVO, binarias=("RainToday",)):
    """Codifica Yes/No como 1/0 y conserva solo las filas completas en predictores y objetivo.

    Devuelve (datos, resumen) con el número de filas antes y después y las estaciones conservadas.
    """
    d = df.copy()
    for col in [objetivo, *binarias]:
        d[col] = d[col].map({"No": 0, "Yes": 1})
    completos = d.dropna(subset=[*predictores, objetivo])
    resumen = pd.Series({
        "filas_con_objetivo": int(d[objetivo].notna().sum()),
        "filas_completas": len(completos),
        "pct_conservado": len(completos) / d[objetivo].notna().sum() * 100,
        "estaciones_total": d["Location"].nunique(),
        "estaciones_conservadas": completos["Location"].nunique(),
    })
    return completos, resumen


def particion_temporal(df, proporcion_entrenamiento=0.7, fecha="Date"):
    """Divide por fecha: el `proporcion_entrenamiento` más antiguo para entrenar y el resto para probar.

    Respeta el orden temporal (recomendación de S2): el modelo se evalúa con días posteriores a los
    que vio, como ocurriría al usarlo para pronosticar. Devuelve (entrenamiento, prueba, fecha_corte).
    """
    d = df.sort_values(fecha)
    corte = d[fecha].iloc[int(proporcion_entrenamiento * len(d))]
    return d[d[fecha] < corte], d[d[fecha] >= corte], corte


def estandarizar(entrenamiento, prueba, columnas):
    """Estandariza `columnas` con media y desviación del entrenamiento (sin usar la prueba)."""
    escalador = StandardScaler().fit(entrenamiento[columnas])
    tr, te = entrenamiento.copy(), prueba.copy()
    tr[columnas] = escalador.transform(entrenamiento[columnas])
    te[columnas] = escalador.transform(prueba[columnas])
    return tr, te, escalador


def comparar_conjuntos_predictores(df, conjuntos, objetivo=VARIABLE_OBJETIVO, binarias=("RainToday",)):
    """Para cada conjunto de predictores: filas y estaciones conservadas y AUC de prueba (partición temporal).

    Sirve para decidir si una variable con muchos faltantes compensa las filas que obliga a descartar.
    """
    filas = []
    for nombre, predictores in conjuntos.items():
        datos, resumen = preparar_datos_modelo(df, predictores, objetivo, binarias)
        tr, te, _ = particion_temporal(datos)
        numericas = [p for p in predictores if p not in binarias]
        tr, te, _ = estandarizar(tr, te, numericas)
        modelo = ajustar_logistica(tr, predictores, objetivo)
        prob = modelo.predict(sm.add_constant(te[predictores], has_constant="add"))
        filas.append({"conjunto": nombre, "n_predictores": len(predictores),
                      "pct_filas_conservadas": resumen["pct_conservado"],
                      "estaciones": int(resumen["estaciones_conservadas"]),
                      "n_entrenamiento": len(tr), "n_prueba": len(te),
                      "auc_prueba": roc_auc_score(te[objetivo], prob)})
    return pd.DataFrame(filas).set_index("conjunto")


# ---------------------------------------------------------------------------
# Regresión logística
# ---------------------------------------------------------------------------
def ajustar_logistica(entrenamiento, predictores, objetivo=VARIABLE_OBJETIVO):
    """Ajusta una regresión logística por máxima verosimilitud (statsmodels.Logit) con intercepto."""
    X = sm.add_constant(entrenamiento[predictores], has_constant="add")
    return sm.Logit(entrenamiento[objetivo], X).fit(disp=0)


def tabla_coeficientes(modelo, escalador=None, numericas=(), unidades=None, confianza=0.95):
    """Coeficientes, errores estándar, valores p, odds ratios (OR) con IC y OR por unidad interpretable.

    Con predictores estandarizados, el OR es el cambio en las odds por **una desviación estándar**.
    Si se entrega el escalador y `unidades` ({variable: tamaño del cambio}), se agrega el OR por ese
    cambio en unidades originales: exp(β · cambio / desviación estándar).
    """
    alfa = 1 - confianza
    ic = modelo.conf_int(alfa)
    t = pd.DataFrame({
        "coef": modelo.params, "ee": modelo.bse, "z": modelo.tvalues, "p_valor": modelo.pvalues,
        "OR": np.exp(modelo.params), "OR_li": np.exp(ic[0]), "OR_ls": np.exp(ic[1]),
    })
    if escalador is not None and unidades:
        sd = pd.Series(escalador.scale_, index=list(numericas))
        t["OR_por_unidad"] = np.nan
        t["unidad"] = ""
        for var, cambio in unidades.items():
            t.loc[var, "OR_por_unidad"] = np.exp(t.loc[var, "coef"] * cambio / sd[var])
            t.loc[var, "unidad"] = f"+{cambio}"
    return t


def tabla_vif(datos, predictores):
    """Factor de inflación de la varianza (VIF) de cada predictor (con intercepto en el diseño)."""
    X = sm.add_constant(datos[predictores], has_constant="add")
    vif = [variance_inflation_factor(X.values, i) for i in range(1, X.shape[1])]
    return pd.DataFrame({"VIF": vif}, index=predictores)


def predecir_probabilidad(modelo, datos, predictores):
    """Probabilidad predicha de la clase positiva."""
    return modelo.predict(sm.add_constant(datos[predictores], has_constant="add"))


# ---------------------------------------------------------------------------
# Evaluación
# ---------------------------------------------------------------------------
def metricas_clasificacion(y_real, prob, umbral=0.5):
    """Matriz de confusión y métricas para un umbral de decisión."""
    y_pred = (np.asarray(prob) >= umbral).astype(int)
    vn, fp, fn, vp = confusion_matrix(y_real, y_pred, labels=[0, 1]).ravel()
    return {
        "umbral": umbral, "VP": vp, "FP": fp, "FN": fn, "VN": vn,
        "accuracy": accuracy_score(y_real, y_pred),
        "precision": precision_score(y_real, y_pred, zero_division=0),
        "recall": recall_score(y_real, y_pred),
        "especificidad": vn / (vn + fp),
        "f1": f1_score(y_real, y_pred),
        "auc": roc_auc_score(y_real, prob),
    }


def umbral_max_f1(y_real, prob, grilla=None):
    """Umbral que maximiza F1. Debe calcularse con datos de entrenamiento, nunca con la prueba."""
    grilla = np.arange(0.05, 0.951, 0.01) if grilla is None else grilla
    f1 = [f1_score(y_real, (np.asarray(prob) >= u).astype(int)) for u in grilla]
    return float(grilla[int(np.argmax(f1))]), pd.Series(f1, index=grilla, name="f1")


def curva_roc(y_real, prob):
    """Tasa de falsos positivos, tasa de verdaderos positivos y umbrales de la curva ROC."""
    fpr, tpr, umbrales = roc_curve(y_real, prob)
    return pd.DataFrame({"fpr": fpr, "tpr": tpr, "umbral": umbrales})


def nivel_auc(auc):
    """Escala de referencia del curso para interpretar el AUC."""
    for limite, nombre in [(0.9, "excelente"), (0.8, "bueno"), (0.7, "aceptable"), (0.6, "pobre")]:
        if auc >= limite:
            return nombre
    return "no mejor que el azar"


def bootstrap_metricas_bloques(datos, prob, bloque, objetivo=VARIABLE_OBJETIVO, umbral=0.5, B=2000,
                               rng=None, confianza=0.95):
    """IC bootstrap por bloques (estación × mes) del AUC, recall y F1 en el conjunto de prueba.

    Remuestrea bloques completos con reemplazo, de modo que respeta la dependencia entre días del mismo
    bloque (recomendación de S2: reportar la incertidumbre de las métricas por bloques).
    """
    d = pd.DataFrame({"y": datos[objetivo].to_numpy(), "p": np.asarray(prob), "b": datos[bloque].to_numpy()})
    grupos = [g.index.to_numpy() for _, g in d.groupby("b")]
    k = len(grupos)
    res = np.empty((B, 3))
    for i in range(B):
        idx = np.concatenate([grupos[j] for j in rng.integers(0, k, k)])
        y, p = d["y"].to_numpy()[idx], d["p"].to_numpy()[idx]
        yp = (p >= umbral).astype(int)
        res[i] = (roc_auc_score(y, p), recall_score(y, yp), f1_score(y, yp))
    alfa = (1 - confianza) / 2
    li, ls = np.quantile(res, [alfa, 1 - alfa], axis=0)
    return pd.DataFrame({"li": li, "ls": ls}, index=["auc", "recall", "f1"])
