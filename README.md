# Mercado Laboral IT en Panamá

Proyecto académico de inteligencia de negocios orientado al análisis del mercado laboral tecnológico en Panamá. El sistema integra extracción de vacantes reales, limpieza y transformación de datos, análisis descriptivo, un modelo de Machine Learning, visualización en Streamlit y consultas en lenguaje natural mediante Google Gemini.

## Objetivo

Construir una solución capaz de recopilar, procesar y analizar vacantes tecnológicas publicadas para Panamá, con el propósito de identificar:

- Tecnologías y áreas con mayor demanda.
- Distribución geográfica de las oportunidades.
- Niveles de experiencia solicitados.
- Empresas con mayor cantidad de publicaciones.
- Salarios publicados y comportamiento salarial.
- Variables relevantes para la estimación de salarios.

El proyecto utiliza únicamente datos obtenidos de fuentes reales. No se generan vacantes, empresas, ubicaciones ni salarios ficticios.

## Funcionalidades principales

- Extracción automatizada de vacantes.
- Filtrado de ofertas relacionadas con tecnología.
- Normalización de empresas, ubicaciones, tecnologías y experiencia.
- Identificación de salarios publicados.
- Eliminación de registros duplicados.
- Entrenamiento de un modelo Random Forest.
- Generación de métricas MAE, RMSE y R².
- Exportación de archivos para análisis en Power BI.
- Dashboard interactivo desarrollado con Streamlit.
- Chat para consultar el dataset mediante lenguaje natural.
- Generación de un resumen ejecutivo con Google Gemini.

## Fuentes de datos

El extractor contempla las siguientes fuentes:

- Computrabajo Panamá.
- Konzerta Panamá.
- Empleos Panamá de MITRADEL.

La disponibilidad de resultados puede variar según la estructura, protección y carga dinámica de cada portal. Cuando una fuente no proporciona resultados válidos, el sistema lo informa y no inventa registros.

## Tecnologías utilizadas

- Python 3.11
- Pandas
- Requests
- Beautiful Soup
- Scikit-learn
- Streamlit
- Plotly
- Google Gemini
- Power BI
- Git y GitHub

## Estructura del proyecto

```text
mercado-laboral-it/
│
├── app.py
├── chat_datos.py
├── run_pipeline.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── src/
│   ├── __init__.py
│   ├── extractor.py
│   ├── transformer.py
│   ├── model.py
│   └── llm_analyzer.py
│
└── data/
    ├── raw/
    ├── processed/
    └── model/
        ├── columnas_modelo.pkl
        └── random_forest_mercado.pkl
```

## Descripción de los módulos

### `src/extractor.py`

Extrae vacantes tecnológicas reales, valida que correspondan a Panamá y conserva los datos publicados por cada fuente.

### `src/transformer.py`

Limpia, normaliza y clasifica los registros. Entre sus principales tareas se encuentran:

- Clasificación por categoría tecnológica.
- Clasificación del nivel de experiencia.
- Normalización de zonas de Panamá.
- Procesamiento de salarios publicados.
- Identificación de registros sin salario.
- Eliminación de duplicados.

### `src/model.py`

Entrena un modelo Random Forest utilizando únicamente las vacantes que contienen un salario numérico válido. También genera métricas de evaluación, predicciones e importancia de variables.

### `src/llm_analyzer.py`

Utiliza Google Gemini para generar un resumen ejecutivo basado en los resultados reales del pipeline.

### `run_pipeline.py`

Orquesta el flujo completo:

1. Extracción.
2. Transformación.
3. Validación y corrección salarial.
4. Almacenamiento del dataset.
5. Entrenamiento del modelo.
6. Generación del resumen ejecutivo.

### `app.py`

Dashboard interactivo en Streamlit para visualizar indicadores, gráficos y tablas del mercado laboral tecnológico.

### `chat_datos.py`

Interfaz conversacional en Streamlit que permite realizar preguntas en lenguaje natural sobre el dataset procesado. Las respuestas deben fundamentarse únicamente en los datos locales disponibles.

## Instalación

### 1. Clonar el repositorio

```bash
git clone https://github.com/maria-ramirez2/mercado-laboral-it.git
cd mercado-laboral-it
```

### 2. Crear el entorno virtual

En Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Instalar las dependencias

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Configuración del archivo `.env`

Crea un archivo llamado `.env` en la raíz del proyecto:

```env
GOOGLE_API_KEY=TU_CLAVE_DE_GOOGLE
GEMINI_MODEL=gemini-3.5-flash
GOOGLE_MODEL=gemini-3.5-flash

PAGINAS_COMPUTRABAJO=5
PAGINAS_KONZERTA=5
PAGINAS_MITRADEL=5

PAUSA_SOLICITUDES=1.0

SCRAPER_USER_AGENT=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/150.0.0.0 Safari/537.36
```

El archivo `.env` está excluido mediante `.gitignore` y no debe publicarse en GitHub.

## Ejecución

### Ejecutar el pipeline completo

```powershell
python run_pipeline.py
```

El pipeline genera principalmente:

```text
data/processed/mercado_laboral_limpio.csv
data/processed/metricas_modelo.csv
data/processed/impacto_variables.csv
data/processed/predicciones_modelo.csv
data/processed/resumen_ejecutivo.txt
```

### Ejecutar el dashboard

```powershell
streamlit run app.py
```

### Ejecutar el chat de consultas

```powershell
streamlit run chat_datos.py
```

## Consultas que puede responder el chat

Ejemplos:

- ¿Cuántas vacantes hay en total?
- ¿Qué tecnología tiene mayor demanda?
- ¿Cuántas vacantes no publicaron salario?
- ¿Qué zona concentra más ofertas?
- ¿Cuál es el salario promedio publicado?
- ¿Qué empresas tienen más vacantes?
- Muéstrame las cinco vacantes con mayor salario.
- Muéstrame las vacantes relacionadas con desarrollo.

## Integración con Power BI

El archivo principal para Power BI es:

```text
data/processed/mercado_laboral_limpio.csv
```

Este dataset puede utilizarse para crear:

- Indicadores de total de vacantes.
- Distribución por tecnología.
- Distribución por experiencia.
- Vacantes por empresa.
- Vacantes por zona.
- Salarios promedio publicados.
- Comparaciones por fuente.
- Segmentadores y filtros interactivos.

## Consideraciones sobre los salarios

No todas las ofertas publican salario. Por esta razón:

- El total de vacantes no debe confundirse con el total de salarios disponibles.
- Los cálculos salariales utilizan únicamente registros con valores numéricos válidos.
- Las ofertas sin salario se conservan para los análisis de demanda, empresa, ubicación y tecnología.
- Cuando una oferta publica un rango salarial, puede emplearse el punto medio como variable analítica.

## Limitaciones

- Los portales pueden modificar su estructura HTML.
- Algunas páginas cargan sus vacantes mediante JavaScript.
- La cantidad de datos depende de las publicaciones disponibles al ejecutar el pipeline.
- El rendimiento del modelo depende de la cantidad de vacantes con salario publicado.
- Las respuestas del chat están limitadas al dataset generado localmente.
- La ausencia de resultados en una fuente no implica que el portal no tenga vacantes, sino que estas podrían no estar disponibles para extracción directa.

## Seguridad

- No publiques el archivo `.env`.
- No incluyas claves de API en el código.
- Revoca y reemplaza cualquier clave que haya sido expuesta.
- Verifica los archivos preparados con `git status` antes de realizar un commit.

## Autora

**María Ramírez**  
Estudiante de Ingeniería de Software  
Universidad Tecnológica de Panamá

## Estado del proyecto

Proyecto académico en desarrollo. Actualmente incluye pipeline de datos, modelo de Machine Learning, dashboard, integración con Power BI y asistente de consultas en lenguaje natural.
