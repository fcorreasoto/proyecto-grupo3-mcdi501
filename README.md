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
│   ├── remuestreo.py               # bootstrap (percentil, BCa, por bloques), permutación, jackknife
│   ├── simulacion.py               # Monte Carlo (cadena de Markov de lluvia), datos sintéticos AR(1)
│   └── reportes.py                 # exportación de tablas y cifras al informe LaTeX
├── notebooks/
│   ├── S1/
│   │   └── S1_analisis_exploratorio_inferencial.ipynb   # Sumativa 1
│   └── S2/
│       └── S2_validacion_simulacion_remuestreo.ipynb    # Sumativa 2
├── resultados/
│   ├── figuras/                    # figuras exportadas por los notebooks
│   ├── tablas/                     # tablas exportadas (.tex) que el informe incluye con \input
│   ├── cifras_s1.tex, cifras_s2.tex   # cifras del texto de cada informe (\newcommand)
│   └── resultados_validados_s2.csv # resultados de S1 validados en S2: entrada de la Sumativa 3
├── informes/S1/, informes/S2/      # informes LaTeX (.tex); se compilan con los resultados de los notebooks
├── pyproject.toml                  # permite importar `src` desde cualquier carpeta
├── requirements.txt
└── README.md
```

## Instalación

Requisitos: **Python 3.12 o superior** (lo exigen numpy y scipy en las versiones fijadas) y Git.
Probado con Python 3.13 y 3.14.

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
from src import utilidades as ut
from src import estadistica as est
from src import graficos as gr

crudo = ut.cargar_inventario()                   # encuentra data/raw/ sin importar la carpeta del notebook
df, reporte = ut.limpiar_datos(crudo)            # limpieza documentada (devuelve el reporte de decisiones)
est.ic_media_con_autocorrelacion(df, "Humidity3pm")   # IC 95 % normal y ajustado por autocorrelación
est.prueba_t_welch(df, "Humidity3pm")            # t de Welch según RainTomorrow, con d de Cohen e IC

fig = gr.graficar_caja_por_grupo(df, "Humidity3pm")
gr.guardar_figura(fig, "s1_humedad")             # → resultados/figuras/s1_humedad.png
```

| Módulo | Contenido |
| --- | --- |
| `config` | `SEMILLA`, rutas (`RAIZ`, `CARPETA_FIGURAS`, `CARPETA_TABLAS`…), `VARIABLE_OBJETIVO`, `DICCIONARIO_VARIABLES`, `DIRECCIONES_VIENTO`, `NIVELES_NUBOSIDAD`, `ORDEN_ESTACIONES`, `variables_por_tipo` |
| `utilidades` | Carga: `cargar_inventario`, `ubicar_dataset` · Calidad: `clasificar_variables`, `faltantes_por_variable`, `verificar_consistencia` · Limpieza: `limpiar_datos`, `guardar_datos_procesados` · Apoyo: `objetivo_binario`, `estacion_del_anio`, `columnas_numericas` |
| `estadistica` | Descriptiva: `resumen_dataset`, `resumen_descriptivo`, `frecuencias`, `tabla_contingencia` · Relaciones: `correlaciones_fuertes`, `relacion_numericas_objetivo`, `relacion_categoricas_objetivo`, `v_de_cramer`, `tasa_con_ic` · IC: `ic_media`, `ic_proporcion`, `ic_proporcion_categoria`, `autocorrelacion_por_grupo`, `n_efectivo`, `ic_media_con_autocorrelacion`, `tabla_intervalos_ajustados` · Pruebas: `verificar_supuestos_t`, `prueba_t_welch`, `prueba_mann_whitney`, `prueba_chi2`, `medidas_riesgo_2x2` |
| `graficos` | `graficar_*` (todas devuelven `fig`) y `guardar_figura` |
| `remuestreo` | Bootstrap: `bootstrap_media`, `ic_percentil`, `ic_bca`, `bootstrap_bloques_media`, `validar_ic_bootstrap` · Permutación: `permutacion_diferencia_medias`, `permutacion_chi2` (por días o por bloques) · Correlaciones: `estabilidad_correlaciones` · Jackknife: `jackknife_por_grupo`, `influencia_media` |
| `simulacion` | Markov: `simular_markov`, `simular_independiente`, `resumir_meses`, `meses_observados`, `convergencia`, `sensibilidad_markov` · Datos sintéticos: `simular_ar1`, `cobertura_ic_media` |
| `reportes` | `exportar_tabla_latex`, `exportar_cifras`, formatos `fmt_*` (coma decimal), `escapar_latex` |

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

## Reproducir los resultados

El proyecto se revisa completo (no solo el notebook): los notebooks importan funciones de `src/`, que
quedan disponibles al instalar el entorno (ver [Instalación](#instalación)). Para regenerar todas las
figuras, tablas y cifras de un informe:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/S1/S1_analisis_exploratorio_inferencial.ipynb
cd informes/S1 && latexmk -pdf informe_sumativa1.tex && cd ../..

jupyter nbconvert --to notebook --execute --inplace notebooks/S2/S2_validacion_simulacion_remuestreo.ipynb   # ~1 min
cd informes/S2 && latexmk -pdf informe_sumativa2.tex
```

## Evaluaciones

| Evaluación | Foco | Carpeta |
| --- | --- | --- |
| Sumativa 1 | Informe técnico: calidad de datos, EDA, IC (con ajuste por autocorrelación) y pruebas de hipótesis | [`notebooks/S1/S1_analisis_exploratorio_inferencial.ipynb`](notebooks/S1/S1_analisis_exploratorio_inferencial.ipynb) |
| Sumativa 2 | Validación de S1: bootstrap (percentil, BCa, por bloques), permutación, estabilidad de correlaciones, Monte Carlo (cadena de Markov) y robustez | [`notebooks/S2/S2_validacion_simulacion_remuestreo.ipynb`](notebooks/S2/S2_validacion_simulacion_remuestreo.ipynb) |
