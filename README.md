# proyecto-grupo3-mcdi501

**Estadística Computacional para la Toma de Decisiones (MCDI501)**
Magíster en Ciencia de Datos e Inteligencia Artificial, Universidad Andrés Bello (UNAB) · Grupo 3

Proyecto del curso sobre el dataset **Rain in Australia**: ¿lloverá mañana a partir de las
observaciones meteorológicas de hoy?

---

## Contenido

- [Problema y datos](#problema-y-datos)
- [Estructura del repositorio](#estructura-del-repositorio)
- [Instalación](#instalación)
- [Uso](#uso)
- [Informes en LaTeX](#informes-en-latex)
- [Evaluaciones](#evaluaciones)

---

## Problema y datos

| | |
| --- | --- |
| **Dataset** | Rain in Australia (`weatherAUS.csv`), [Kaggle](https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package); fuente original: Bureau of Meteorology de Australia |
| **Tamaño** | 145.460 observaciones diarias × 23 variables |
| **Cobertura** | 49 estaciones meteorológicas, noviembre 2007 a junio 2017 |
| **Variable respuesta** | `RainTomorrow` (Yes/No): llueve más de 1 mm al día siguiente; 22,4 % Yes |
| **Tipo de problema** | Clasificación binaria con clases desbalanceadas |

El archivo ya viene en el repositorio, en `data/raw/weatherAUS.csv`. Los datos de `data/raw/`
no se modifican; cualquier versión limpia o derivada va en `data/processed/`.

## Estructura del repositorio

```
proyecto-grupo3-mcdi501/
├── data/
│   └── raw/weatherAUS.csv          # datos originales (no se modifican)
├── src/                            # código reutilizable (los notebooks solo lo llaman)
│   ├── config.py                   # rutas, semilla, diccionario de variables, órdenes de categorías
│   ├── utilidades.py               # carga y preparación de datos
│   ├── estadistica.py              # descriptiva, relaciones, IC y pruebas de hipótesis
│   ├── graficos.py                 # gráficos y exportación de figuras
│   └── reportes.py                 # exportación de tablas y cifras al informe LaTeX
├── notebooks/
│   └── S1/                         # Fase 2
│       ├── F1_analisis_dataset.ipynb                    # Formativa 1: EDA e inferencia
│       └── S1_analisis_exploratorio_inferencial.ipynb   # Sumativa 1
├── resultados/
│   ├── figuras/                    # figuras exportadas por los notebooks
│   ├── tablas/                     # tablas exportadas (.tex) que el informe incluye con \input
│   └── cifras_s1.tex               # cifras del texto del informe (\newcommand)
├── informes/                       # informes LaTeX (no se versiona)
├── entregas/                       # notebooks autocontenidos para subir a Canvas
├── scripts/
│   └── generar_notebook_autocontenido.py
├── pyproject.toml                  # permite importar `src` desde cualquier carpeta
├── requirements.txt
└── README.md
```

## Instalación

Requisitos: Python 3.10 o superior y Git.

```bash
git clone https://github.com/fcorreasoto/proyecto-grupo3-mcdi501.git
cd proyecto-grupo3-mcdi501
```

**Linux / macOS**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell)**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Luego, en cualquier sistema:
```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`requirements.txt` incluye `-e .`, que instala el propio proyecto en modo editable. Gracias a eso,
`from src.utilidades import ...` funciona desde cualquier notebook, sin modificar `sys.path`, y los
cambios en `src/` se usan sin reinstalar.

Registrar el entorno como kernel de Jupyter (con el entorno activado). Se hace **una sola vez por
equipo**; solo se repite si se vuelve a crear el `.venv` o se mueve la carpeta del proyecto:
```bash
python -m ipykernel install --user --name grupo3 --display-name "Python (.venv grupo3)"
```

Para verificar que todo quedó bien:
```bash
python -c "from src.utilidades import cargar_inventario; print(cargar_inventario().shape)"
# (145460, 23)
```

## Uso

Abrir los notebooks con JupyterLab o VS Code, seleccionando el kernel **Python (.venv grupo3)**:
```bash
jupyter lab
```

Uso típico dentro de un notebook:
```python
from src.config import VARIABLE_OBJETIVO
from src.utilidades import cargar_inventario
from src import estadistica as est
from src import graficos as gr

df = cargar_inventario()                         # encuentra data/raw/ sin importar la carpeta del notebook
est.tabla_intervalos(df, ["Humidity3pm"])        # IC 95 % de la proporción de lluvia y de la media
est.prueba_t_welch(df, "Humidity3pm")            # t de Welch según RainTomorrow, con d de Cohen

fig = gr.graficar_caja_por_grupo(df, "Humidity3pm")
gr.guardar_figura(fig, "fig_humedad_objetivo")   # → resultados/figuras/fig_humedad_objetivo.png
```

| Módulo | Contenido |
| --- | --- |
| `config` | `SEMILLA`, rutas (`RAIZ`, `CARPETA_FIGURAS`, `CARPETA_TABLAS`…), `VARIABLE_OBJETIVO`, `DICCIONARIO_VARIABLES`, `DIRECCIONES_VIENTO`, `NIVELES_NUBOSIDAD`, `ORDEN_ESTACIONES` |
| `utilidades` | `cargar_inventario`, `localizar_raiz`, `objetivo_binario`, `estacion_del_anio`, `agregar_variables_derivadas`, `clasificar_variables`, `guardar_tabla` |
| `estadistica` | Panorama: `resumen_dataset`, `distribucion_objetivo` · Descriptiva: `resumen_descriptivo`, `frecuencias`, `tabla_contingencia` · Relaciones: `correlaciones_fuertes`, `relacion_numericas_objetivo`, `relacion_categoricas_objetivo`, `v_de_cramer` · IC: `ic_media`, `ic_proporcion`, `ic_proporcion_categoria`, `tabla_intervalos` · Pruebas: `prueba_t_welch`, `prueba_z_dos_proporciones`, `prueba_z_por_grupo`, `prueba_chi2` |
| `graficos` | `graficar_*` (todas devuelven `fig`) y `guardar_figura` |
| `reportes` | `exportar_tabla_latex`, `exportar_cifras`, formatos `fmt_*` (coma decimal) |

**Convención:** si una celda de un notebook necesita más de unas pocas líneas de lógica, esa lógica
va como función en `src/` y el notebook solo la llama.

Si se modifica algún archivo de `src/` con un notebook abierto, reiniciar el kernel o activar la recarga
automática al inicio del notebook:
```python
%load_ext autoreload
%autoreload 2
```

## Informes en LaTeX

Los notebooks exportan sus figuras a `resultados/figuras/`, que es donde las busca el `.tex`
(`\graphicspath`). Por eso, antes de compilar el informe hay que ejecutar el notebook completo.

**Instalar LaTeX (Debian / Ubuntu)**
```bash
sudo apt install texlive-latex-base texlive-latex-recommended texlive-latex-extra \
                 texlive-fonts-recommended latexmk
```

**Compilar**
```bash
cd informes/S1
latexmk -pdf informe_sumativa1.tex    # genera informe_sumativa1.pdf
latexmk -c                            # limpia archivos auxiliares
```

También se puede compilar en [Overleaf](https://www.overleaf.com): subir el `.tex`, `logo_unab.png`
y las figuras de `resultados/figuras/` en una carpeta `figuras/`. En VS Code, la extensión *LaTeX Workshop* compila al guardar.

## Entrega de notebooks (Canvas)

Los notebooks de `notebooks/` importan funciones de `src/`, así que no funcionan si se entregan solos.
Para Canvas se genera una versión **autocontenida**: agrega al inicio una sección con el código de cada
módulo de `src/` en celdas `%%writefile`, que al ejecutarse recrean `src/` junto al notebook. El CSV se
busca en `data/raw/`, luego junto al notebook y, si no está, se descarga desde este repositorio
(requiere que sea público).

```bash
python scripts/generar_notebook_autocontenido.py notebooks/S1/S1_analisis_exploratorio_inferencial.ipynb
# → entregas/S1_analisis_exploratorio_inferencial_autocontenido.ipynb (sin salidas)
```

Para entregarlo con salidas, ejecutarlo en una carpeta vacía (así se verifica que no depende del repositorio):
```bash
mkdir /tmp/prueba && cp entregas/S1_*_autocontenido.ipynb data/raw/weatherAUS.csv /tmp/prueba/
cd /tmp/prueba && jupyter nbconvert --to notebook --execute --inplace S1_*_autocontenido.ipynb
cp S1_*_autocontenido.ipynb <repo>/entregas/
```

## Evaluaciones

| Evaluación | Foco | Carpeta |
| --- | --- | --- |
| Formativa 1 | EDA e inferencia: descriptiva, intervalos de confianza y pruebas de hipótesis | [`notebooks/S1/F1_analisis_dataset.ipynb`](notebooks/S1/F1_analisis_dataset.ipynb) |
| Sumativa 1 | Informe técnico: calidad de datos, EDA, IC (con ajuste por autocorrelación) y pruebas de hipótesis | [`notebooks/S1/S1_analisis_exploratorio_inferencial.ipynb`](notebooks/S1/S1_analisis_exploratorio_inferencial.ipynb) |
