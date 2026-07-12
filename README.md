# Análisis del Mercado Laboral IT en Panamá
### *Proyecto Integrador - II Parcial | Gestión de la Información*

Este proyecto implementa una arquitectura de software híbrida para recopilar, procesar, analizar mediante Machine Learning y visualizar las tendencias de empleo y salarios en el sector tecnológico de la República de Panamá.



## Arquitectura del Sistema (Pipeline ETL + ML)

El sistema está diseñado bajo un enfoque modular desacoplado en las siguientes fases:

1. **Extracción (Ingesta Híbrida):** - **Fuente 1 (Simulada):** Simula la extracción semántica (*web scraping*) de ofertas laborales abstractas de portales de empleo.
   - **Fuente 2 (REAL):** Carga un dataset local (`salarios_reales_panama.csv`) con tabuladores salariales y métricas macroeconómicas reales del sector tecnológico en Panamá.
2. **Transformación (Procesamiento Semántico):** Limpia el texto plano, unifica ambas fuentes usando Pandas y emula la extracción de entidades de un modelo de lenguaje (LLM) para calcular salarios predictivos según la experiencia.
3. **Machine Learning (Modelado):** Entrena un algoritmo de *Random Forest Regressor* para correlacionar habilidades técnicas (*One-Hot Encoding*) con los salarios estimados.
4. **Visualización (Dashboard):** Interfaz gráfica interactiva y web desarrollada en *Streamlit* con gráficos dinámicos de *Plotly*.

---

## Requisitos e Instalación

Este proyecto requiere **Python 3.9 o superior**. Para garantizar la reproducibilidad del entorno de desarrollo y evitar conflictos de dependencias, se documentan los componentes explícitos del sistema.

1. **Clonar el repositorio:**
   ```bash
   git clone [https://github.com/maria-ramirez2/mercado-laboral-it.git](https://github.com/maria-ramirez2/mercado-laboral-it.git)
   cd mercado-laboral-it