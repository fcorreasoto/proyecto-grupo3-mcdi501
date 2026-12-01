"""Genera una versión autocontenida de un notebook para entregarla sin el resto del repositorio.

El notebook de trabajo importa funciones de `src/`. Para la entrega en Canvas se agrega, al inicio,
una sección con el código de cada módulo de `src/` en celdas `%%writefile`: al ejecutarlas se recrea
la carpeta `src/` junto al notebook, de modo que el resto del notebook queda idéntico al original y el
evaluador puede leer todo el código sin abrir el repositorio.

Uso (desde la raíz del repositorio):
    python scripts/generar_notebook_autocontenido.py notebooks/S1/S1_analisis_exploratorio_inferencial.ipynb

Escribe entregas/<nombre>_autocontenido.ipynb (sin salidas). Para incluir las salidas, ejecutarlo
después en una carpeta aislada (ver README, sección "Entrega").
"""
import argparse
import json
import uuid
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
# Orden de dependencias: cada módulo solo importa de los anteriores
MODULOS = ["__init__", "config", "utilidades", "estadistica", "graficos", "reportes"]


def _celda(tipo, texto):
    celda = {"cell_type": tipo, "id": uuid.uuid4().hex[:8], "metadata": {},
             "source": texto.strip("\n").splitlines(True)}
    if tipo == "code":
        celda.update({"execution_count": None, "outputs": []})
    return celda


def generar(origen, destino):
    nb = json.loads(Path(origen).read_text(encoding="utf-8"))
    cabecera = [
        _celda("markdown", """
## 0. Código del proyecto (`src/`)

Esta versión del notebook es **autocontenida**: las celdas de esta sección contienen el código completo
de los módulos del repositorio (`src/`) y, al ejecutarse, lo escriben en una carpeta `src/` junto al
notebook. Así el resto del notebook funciona igual que en el repositorio.

**Datos:** el notebook busca `weatherAUS.csv` en `data/raw/`, luego junto al notebook y, si no lo
encuentra, lo descarga desde el repositorio del proyecto (enlace en el informe).

| Módulo | Contenido |
|---|---|
| `config.py` | Rutas, semilla, diccionario de variables |
| `utilidades.py` | Carga, control de calidad y limpieza |
| `estadistica.py` | Descriptiva, relaciones, intervalos de confianza y pruebas de hipótesis |
| `graficos.py` | Gráficos y exportación de figuras |
| `reportes.py` | Exportación de tablas y cifras al informe LaTeX |
"""),
        _celda("code", 'import os\nos.makedirs("src", exist_ok=True)'),
    ]
    for modulo in MODULOS:
        codigo = (RAIZ / "src" / f"{modulo}.py").read_text(encoding="utf-8")
        cabecera.append(_celda("code", f"%%writefile src/{modulo}.py\n{codigo}"))

    celdas = [dict(c, outputs=[], execution_count=None) if c["cell_type"] == "code" else c
              for c in nb["cells"]]
    # La sección 0 va después de la celda de título
    nb["cells"] = celdas[:1] + cabecera + celdas[1:]
    destino = Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return destino


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("notebook", help="Notebook de origen (en notebooks/)")
    parser.add_argument("--salida", help="Ruta de salida (por defecto entregas/<nombre>_autocontenido.ipynb)")
    args = parser.parse_args()
    salida = args.salida or RAIZ / "entregas" / f"{Path(args.notebook).stem}_autocontenido.ipynb"
    print(generar(args.notebook, salida))
