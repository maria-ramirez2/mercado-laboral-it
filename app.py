import streamlit as st
import pandas as pd
import plotly.express as px

# Configuración de la página
st.set_page_config(page_title="Dashboard Mercado IT Panamá", layout="wide")

# Cargar los datos procesados por el pipeline
try:
    df = pd.read_csv('data/processed/mercado_laboral_limpio.csv')
except FileNotFoundError:
    st.error("No se encontró el archivo de datos. Por favor, ejecuta primero 'python run_pipeline.py'.")
    st.stop()

st.title("Dashboard de Inteligencia de Negocios - Mercado IT Panamá")
st.markdown("Analítica predictiva y descriptiva de vacantes tecnológicas en tiempo real.")
st.markdown("---")


# CREACIÓN DE PESTAÑAS (TABS) PARA SEGMENTAR LAS FUENTES

tab_principal, tab_computrabajo, tab_konzerta = st.tabs([
    "Vista Consolidada (Ambas)", 
    "Ofertas de Computrabajo", 
    "Ofertas de Konzerta"
])


# 1. PESTAÑA PRINCIPAL: VISTA CONSOLIDADA

with tab_principal:
    st.subheader("Análisis Macroeconómico Unificado")
    
    # KPIs Principales
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Vacantes Consolidadas", len(df))
    with col2:
        st.metric("Salario Promedio General", f"${df['salario_final'].mean():,.2f} USD")
    with col3:
        st.metric("Tecnología Más Demandada", df['tecnologia'].mode()[0])
        
    st.markdown("---")
    
    # Gráficas de la Vista General
    col_g1, col_g2 = st.columns(2)
    
    with col_g1:
        st.markdown("#### **Distribución de Ofertas por Plataforma Origen**")
        fig_pie = px.pie(df, names='fuente_origen', hole=0.4,
                         color_discrete_sequence=px.colors.sequential.RdBu)
        st.plotly_chart(fig_pie, use_container_width=True)
        
    with col_g2:
        st.markdown("#### **Salario Promedio según Nivel de Experiencia**")
        df_exp_sal = df.groupby('experiencia')['salario_final'].mean().reset_index()
        fig_bar_exp = px.bar(df_exp_sal, x='experiencia', y='salario_final',
                             labels={'salario_final': 'Salario Promedio (USD)', 'experiencia': 'Experiencia'},
                             color='experiencia', color_discrete_sequence=px.colors.qualitative.Safe)
        st.plotly_chart(fig_bar_exp, use_container_width=True)

    st.markdown("#### **Dataset Maestro Integrado**")
    st.dataframe(df[['puesto', 'empresa', 'tecnologia', 'experiencia', 'zona', 'salario_final', 'fuente_origen']], use_container_width=True)


# 2. PESTAÑA DE COMPUTRABAJO

with tab_computrabajo:
    st.subheader("Métricas Específicas de Computrabajo")
    df_ct = df[df['fuente_origen'] == 'Computrabajo']
    
    if not df_ct.empty:
        col_ct1, col_ct2 = st.columns([1, 2])
        
        with col_ct1:
            st.metric("Vacantes Capturadas", len(df_ct))
            st.metric("Salario Máximo Detectado", f"${df_ct['salario_final'].max():,.2f} USD")
            
            st.markdown("**Top Empresas Contratantes:**")
            st.write(df_ct['empresa'].value_counts().head(5))
            
        with col_ct2:
            st.markdown("#### **Demanda del Mercado por Núcleo Tecnológico**")
            fig_ct_tech = px.histogram(df_ct, x='tecnologia', color='experiencia',
                                       barmode='group', color_discrete_sequence=px.colors.qualitative.Pastel)
            st.plotly_chart(fig_ct_tech, use_container_width=True)
            
        st.markdown("#### **Ubicaciones Geográficas con Mayor Concentración (Computrabajo)**")
        fig_ct_map = px.box(df_ct, x='zona', y='salario_final', color='zona', title="Dispersión Salarial por Corregimiento/Zona")
        st.plotly_chart(fig_ct_map, use_container_width=True)
    else:
        st.warning("No se encontraron registros activos provenientes de Computrabajo.")

# 3. PESTAÑA DE KONZERTA

with tab_konzerta:
    st.subheader("Métricas Específicas de Konzerta")
    df_kz = df[df['fuente_origen'] == 'Konzerta']
    
    if not df_kz.empty:
        col_kz1, col_kz2 = st.columns([1, 2])
        
        with col_kz1:
            st.metric("Vacantes Capturadas", len(df_kz))
            st.metric("Salario Mínimo Estimado", f"${df_kz['salario_final'].min():,.2f} USD")
            
            st.markdown("**Zonas de Mayor Reclutamiento:**")
            st.write(df_kz['zona'].value_counts())
            
        with col_kz2:
            st.markdown("#### **Evolución del Perfil Salarial por Tecnología**")
            df_kz_sal = df_kz.groupby('tecnologia')['salario_final'].mean().reset_index().sort_values(by='salario_final', ascending=False)
            fig_kz_bar = px.bar(df_kz_sal, x='salario_final', y='tecnologia', orientation='h',
                                labels={'salario_final': 'Salario Promedio (USD)', 'tecnologia': 'Tecnología'},
                                color='tecnologia', color_discrete_sequence=px.colors.sequential.Plasma)
            st.plotly_chart(fig_kz_bar, use_container_width=True)
            
        st.markdown("#### **Desglose de Puestos en Konzerta**")
        st.dataframe(df_kz[['puesto', 'empresa', 'zona', 'salario_final']], use_container_width=True)
    else:
        st.warning("No se encontraron registros activos provenientes de Konzerta.")