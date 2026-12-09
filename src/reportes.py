"""Exportación de resultados al informe LaTeX.

Cada tabla y cada cifra que aparece en el informe se genera en el notebook y se escribe aquí:

- `exportar_tabla_latex` escribe un `tabular` (booktabs) en resultados/tablas/<nombre>.tex,
  que el informe incluye con \\input.
- `exportar_cifras` escribe resultados/cifras_<informe>.tex con un \\newcommand por cifra,
  que el informe usa en el texto (p. ej. \\cifNobs).

Así ningún número se escribe a mano en el .tex: si cambian los datos, basta con re-ejecutar
el notebook y recompilar.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import CARPETA_RESULTADOS, CARPETA_TABLAS


# ---------------------------------------------------------------------------
# Formato de números (convención en español: coma decimal y punto de miles)
# ---------------------------------------------------------------------------
def fmt_num(x, decimales=2, miles=True):
    """Formatea un número con coma decimal y punto de miles: 12345.678 → '12.345{,}68'.

    La coma va entre llaves ({,}) para que LaTeX no agregue espacio después de ella en modo
    matemático; en modo texto se ve igual que una coma normal. Los negativos llevan el signo menos
    tipográfico (\\ensuremath{-}, válido dentro y fuera de fórmulas) y un valor que redondea a cero
    se muestra sin signo (no '-0,00').
    """
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    if round(x, decimales) == 0:
        x = 0.0
    texto = f"{abs(x):,.{decimales}f}" if miles else f"{abs(x):.{decimales}f}"
    texto = texto.replace(",", "@").replace(".", "{,}").replace("@", ".")
    return f"\\ensuremath{{-}}{texto}" if x < 0 else texto


def fmt_entero(x):
    """Entero con punto de miles: 145460 → '145.460'."""
    return fmt_num(x, 0)


def fmt_pct(x, decimales=1):
    """Proporción como porcentaje LaTeX: 0.2242 → '22,4\\,\\%'."""
    return f"{fmt_num(100 * x, decimales)}\\,\\%"


def fmt_p(p):
    """Valor p para el texto: '< 0,001' si es muy pequeño."""
    return "$< 0{,}001$" if p < 0.001 else f"${fmt_num(p, 3)}$"


def fmt_fecha(fecha):
    """Fecha en español: 2007-11-01 → '1 de noviembre de 2007'."""
    meses = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
             "septiembre", "octubre", "noviembre", "diciembre"]
    f = pd.Timestamp(fecha)
    return f"{f.day} de {meses[f.month - 1]} de {f.year}"


def fmt_ic(li, ls, decimales=2):
    """Intervalo como '[li; ls]'."""
    return f"[{fmt_num(li, decimales)};\\ {fmt_num(ls, decimales)}]"


_LATEX_A_TEXTO = [
    ("\\ensuremath{-}", "−"), ("{,}", ","), ("\\,\\%", " %"), ("\\%", "%"), (";\\ ", "; "), ("\\,", " "),
    ("\\textit{t}", "t"), ("\\chi^2", "χ²"), ("\\times", "×"), ("\\geq", "≥"), ("\\leq", "≤"),
    ("\\rho_1", "ρ1"), ("n_{ef}", "n_ef"), ("H_0", "H0"), ("H_1", "H1"), ("$z_0$", "z0"), ("\\text{dif}", "dif"),
    ("\\textbf{", ""), ("$", ""), ("{", ""), ("}", ""),
]


def legible(obj):
    """Convierte texto con formato LaTeX a texto normal, para mostrarlo en el notebook o guardarlo en CSV.

    Ej.: '0{,}4641' → '0,4641'; '22{,}4\\,\\%' → '22,4 %'; '$\\chi^2 = 404{,}8$' → 'χ² = 404,8'.
    Acepta un string, una Series o un DataFrame (convierte también índice y encabezados).
    """
    if isinstance(obj, pd.DataFrame):
        t = obj.map(legible)
        t.columns = [legible(c) for c in t.columns]
        t.index = [legible(i) for i in t.index]
        return t
    if isinstance(obj, pd.Series):
        t = obj.map(legible)
        t.index = [legible(i) for i in t.index]
        return t
    if not isinstance(obj, str):
        return obj
    for latex, texto in _LATEX_A_TEXTO:
        obj = obj.replace(latex, texto)
    return obj


def escapar_latex(texto):
    """Escapa caracteres especiales de LaTeX en textos de tablas."""
    texto = str(texto)
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"),
                 ("#", r"\#"), ("_", r"\_"), ("{", r"\{"), ("}", r"\}")]:
        texto = texto.replace(a, b)
    return texto


# ---------------------------------------------------------------------------
# Exportación
# ---------------------------------------------------------------------------
def exportar_tabla_latex(tabla, nombre, alineacion=None, carpeta=CARPETA_TABLAS, escapar=False,
                         indice=True):
    """Escribe `tabla` (ya formateada como texto) como un entorno `tabular` con booktabs.

    Parámetros
    ----------
    tabla : DataFrame cuyas celdas ya son strings formateados (usar fmt_*).
    alineacion : especificación de columnas LaTeX, p. ej. "lrrr". Por defecto, l + r por columna.
    escapar : si True, escapa caracteres especiales en celdas y encabezados.
    indice : si True, incluye el índice como primera columna.
    """
    t = tabla.reset_index() if indice else tabla.copy()
    if escapar:
        t = t.map(escapar_latex)
        t.columns = [escapar_latex(c) for c in t.columns]
    alineacion = alineacion or ("l" + "r" * (t.shape[1] - 1))
    # Columnas de párrafo (p{...}) alineadas a la izquierda, sin justificar
    alineacion = alineacion.replace("p{", ">{\\raggedright\\arraybackslash}p{")
    lineas = [f"\\begin{{tabular}}{{{alineacion}}}", "\\toprule",
              " & ".join(f"\\textbf{{{c}}}" for c in t.columns) + " \\\\", "\\midrule"]
    lineas += [" & ".join(str(v) for v in fila) + " \\\\" for fila in t.itertuples(index=False)]
    lineas += ["\\bottomrule", "\\end{tabular}"]
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    ruta = carpeta / f"{nombre}.tex"
    ruta.write_text("\n".join(lineas) + "\n", encoding="utf-8")
    return ruta


def exportar_cifras(cifras, informe, carpeta=CARPETA_RESULTADOS):
    """Escribe un archivo con un \\newcommand por cifra: {"Nobs": "145.460"} → \\newcommand{\\cifNobs}{145.460}.

    Los nombres solo pueden tener letras (restricción de LaTeX).
    """
    for nombre in cifras:
        if not nombre.isalpha():
            raise ValueError(f"Nombre de cifra inválido para LaTeX (solo letras): {nombre!r}")
    lineas = [f"% Generado automáticamente por el notebook de {informe}. No editar a mano."]
    lineas += [f"\\newcommand{{\\cif{n}}}{{{v}}}" for n, v in cifras.items()]
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    ruta = carpeta / f"cifras_{informe}.tex"
    ruta.write_text("\n".join(lineas) + "\n", encoding="utf-8")
    return ruta
