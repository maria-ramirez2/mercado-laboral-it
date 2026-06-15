import streamlit as st
import pandas as pd
import plotly.express as px

# Configuración de la página web
st.set_page_config(page_title="Dashboard IT Panamá", layout="wide", initial_sidebar_state="expanded")

# Título Principal
st.title("Análisis del Mercado Laboral IT en Panamá")
st.markdown("### *Proyecto Integrador - II Parcial | Gestión de la Información*")
st.markdown("---")

# Cargar los datos generados por el pipeline de María
try:
    df = pd.read_csv("data/processed/mercado_laboral_limpio.csv")
    
    # ==========================================
    # BARRA LATERAL: FILTROS INTERACTIVOS
    # ==========================================
    st.sidebar.header("Filtros del Mercado")
    
    # Filtro por Nivel de Experiencia
    niveles_disponibles = ["Todos"] + list(df['nivel_experiencia'].unique())
    filtro_nivel = st.sidebar.selectbox("Selecciona Nivel de Experiencia:", niveles_disponibles)
    
    # Filtro por Región
    regiones_disponibles = ["Todas"] + list(df['region'].unique())
    filtro_region = st.sidebar.selectbox("Selecciona Región Laboral:", regiones_disponibles)
    
    # Aplicar filtros al DataFrame
    df_filtrado = df.copy()
    if filtro_nivel != "Todos":
        df_filtrado = df_filtrado[df_filtrado['nivel_experiencia'] == filtro_nivel]
    if filtro_region != "Todas":
        df_filtrado = df_filtrado[df_filtrado['region'] == filtro_region]

    # ==========================================
    # SECCIÓN 1: MÉTRICAS CLAVE (KPIs)
    # ==========================================
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(label="Total Vacantes Analizadas", value=len(df_filtrado))
    with col2:
        salario_promedio = df_filtrado['salario_estimado'].mean()
        st.metric(label="Salario Promedio Mensual", value=f"${salario_promedio:,.2f} USD")
    with col3:
        max_salario = df_filtrado['salario_estimado'].max()
        st.metric(label="Salario Máximo Detectado", value=f"${max_salario:,.2f} USD")
        
    st.markdown("---")

    # ==========================================
    # SECCIÓN 2: GRÁFICOS INTERACTIVOS
    # ==========================================
    col_graf1, col_graf2 = st.columns(2)
    
    with col_graf1:
        st.subheader("📈 Distribución de Salarios por Puesto")
        # Gráfico de caja (Boxplot) interactivo para ver rangos de salarios
        fig_box = px.box(
            df_filtrado, 
            x="titulo_puesto", 
            y="salario_estimado", 
            color="nivel_experiencia",
            labels={"titulo_puesto": "Puesto Tecnológico", "salario_estimado": "Salario (USD)"},
            template="plotly_dark"
        )
        st.plotly_chart(fig_box, use_container_width=True)

    with col_graf2:
        st.subheader("Demandas del Mercado por Nivel")
        # Gráfico de barras para contar vacantes por experiencia
        fig_bar = px.histogram(
            df_filtrado, 
            x="nivel_experiencia", 
            color="nivel_experiencia",
            labels={"nivel_experiencia": "Nivel de Experiencia", "count": "Cantidad de Vacantes"},
            template="plotly_dark"
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    # ==========================================
    # SECCIÓN 3: VISTA DE DATOS ESTRUCURADOS
    # ==========================================
    st.markdown("---")
    st.subheader("Tabla de Datos Enriquecida con IA (Muestra)")
    st.dataframe(df_filtrado[['id_vacante', 'titulo_puesto', 'nivel_experiencia', 'habilidades', 'salario_estimado', 'region']], use_container_width=True)

except FileNotFoundError:
    st.error("No se encontraron los datos procesados. Por favor, ejecuta primero el script 'python run_pipeline.py' en la terminal para generar el dataset.")