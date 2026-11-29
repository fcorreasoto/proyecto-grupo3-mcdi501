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
│   └── raw/weatherAUS.csv         # datos originales (no se modifican)
├── src/
│   └── utilidades.py              # funciones compartidas: carga, descriptiva, IC, pruebas, gráficos
├── F1/
│   ├── F1_analisis_dataset.ipynb  # Formativa 1: EDA e inferencia
│   └── informe/                   # informe LaTeX y figuras (no se versiona)
├── pyproject.toml                 # permite importar `src` desde cualquier carpeta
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

Uso típico de las utilidades dentro de un notebook:
```python
from src.utilidades import cargar_inventario, clasificar_variables, ic_media, prueba_t_welch

df = cargar_inventario()                  # encuentra data/raw/ sin importar la carpeta del notebook
clasificar_variables(df)                  # tipo estadístico, rol y % de faltantes por variable
ic_media(df["Humidity3pm"])               # IC 95 % para la media
prueba_t_welch(df, "Humidity3pm")         # t de Welch según RainTomorrow, con d de Cohen
```

| Módulo `src/utilidades.py` | Funciones |
| --- | --- |
| Carga | `localizar_raiz`, `cargar_inventario` |
| Variables | `DICCIONARIO_VARIABLES`, `clasificar_variables`, `estacion_del_anio` |
| Descriptiva | `resumen_descriptivo`, `frecuencias`, `correlaciones_fuertes`, `relacion_numericas_objetivo`, `relacion_categoricas_objetivo` |
| Inferencia | `ic_media`, `ic_proporcion`, `prueba_t_welch`, `prueba_z_dos_proporciones`, `prueba_chi2`, `v_de_cramer` |
| Gráficos | `graficar_*`, `guardar_figura` |

Si se modifica `utilidades.py` con un notebook abierto, reiniciar el kernel o activar la recarga
automática al inicio del notebook:
```python
%load_ext autoreload
%autoreload 2
```

## Informes en LaTeX

Los notebooks exportan sus figuras a la carpeta `informe/figuras/` de cada fase, que usa el `.tex`.
Por eso, antes de compilar el informe hay que ejecutar el notebook completo.

**Instalar LaTeX (Debian / Ubuntu)**
```bash
sudo apt install texlive-latex-base texlive-latex-recommended texlive-latex-extra \
                 texlive-fonts-recommended latexmk
```

**Compilar**
```bash
cd F1/informe
latexmk -pdf informe_formativa1.tex   # genera informe_formativa1.pdf
latexmk -c                            # limpia archivos auxiliares
```

También se puede compilar en [Overleaf](https://www.overleaf.com): subir el `.tex`, `logo_unab.png`
y la carpeta `figuras/`. En VS Code, la extensión *LaTeX Workshop* compila al guardar.

## Evaluaciones

| Evaluación | Foco | Carpeta |
| --- | --- | --- |
| Formativa 1 | EDA e inferencia: descriptiva, intervalos de confianza y pruebas de hipótesis | [`F1/`](F1/) |
