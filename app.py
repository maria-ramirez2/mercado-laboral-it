import pandas as pd
import plotly.express as px
import streamlit as st

RUTA_DATOS = "data/processed/mercado_laboral_limpio.csv"
FUENTES = ["Computrabajo", "Konzerta", "MITRADEL - Empleos Panamá"]

st.set_page_config(page_title="Dashboard Mercado IT Panamá", layout="wide")

try:
    df = pd.read_csv(RUTA_DATOS, sep=";", decimal=",")
except FileNotFoundError:
    st.error("No se encontró el dataset. Ejecuta primero: python run_pipeline.py")
    st.stop()
except Exception as error:
    st.error(f"No fue posible leer el dataset: {error}")
    st.stop()

for columna in ["salario_final"]:
    if columna in df.columns:
        df[columna] = pd.to_numeric(df[columna], errors="coerce")

st.title("Dashboard del Mercado Laboral Tecnológico de Panamá")
st.caption("Fuentes: Computrabajo Panamá, Konzerta Panamá y Empleos Panamá de MITRADEL")

salarios = df["salario_final"].dropna() if "salario_final" in df.columns else pd.Series(dtype=float)
tecnologia_moda = df["tecnologia"].mode().iloc[0] if "tecnologia" in df and not df["tecnologia"].dropna().empty else "No disponible"

c1, c2, c3, c4 = st.columns(4)
c1.metric("Vacantes reales", len(df))
c2.metric("Fuentes activas", df["fuente_origen"].nunique() if "fuente_origen" in df else 0)
c3.metric("Salarios publicados", len(salarios))
c4.metric("Tecnología más demandada", tecnologia_moda)

pestanas = st.tabs(["Vista consolidada"] + FUENTES)

with pestanas[0]:
    izquierda, derecha = st.columns(2)
    with izquierda:
        conteo = df["fuente_origen"].value_counts().reset_index()
        conteo.columns = ["fuente", "vacantes"]
        st.plotly_chart(px.pie(conteo, names="fuente", values="vacantes", hole=0.4, title="Vacantes por fuente"), use_container_width=True)
    with derecha:
        demanda = df["tecnologia"].value_counts().reset_index()
        demanda.columns = ["tecnologia", "vacantes"]
        st.plotly_chart(px.bar(demanda, x="tecnologia", y="vacantes", title="Demanda por categoría tecnológica"), use_container_width=True)
    if not salarios.empty:
        salarios_zona = df.dropna(subset=["salario_final"]).groupby("zona", as_index=False)["salario_final"].mean()
        st.plotly_chart(px.bar(salarios_zona, x="zona", y="salario_final", title="Salario promedio publicado por zona"), use_container_width=True)
    columnas = [c for c in ["puesto", "empresa", "ubicacion", "tecnologia", "experiencia", "salario_mostrado", "fuente_origen", "url_oferta"] if c in df.columns]
    st.dataframe(df[columnas], use_container_width=True, hide_index=True)

for pestana, fuente in zip(pestanas[1:], FUENTES):
    with pestana:
        datos = df[df["fuente_origen"] == fuente].copy()
        if datos.empty:
            st.warning(f"No se obtuvieron registros válidos de {fuente} en la última ejecución.")
            continue
        a, b, c = st.columns(3)
        a.metric("Vacantes", len(datos))
        b.metric("Empresas identificadas", datos["empresa"].replace("", pd.NA).nunique())
        salarios_fuente = datos["salario_final"].dropna()
        c.metric("Salario promedio publicado", "No disponible" if salarios_fuente.empty else f"${salarios_fuente.mean():,.2f}")
        demanda = datos["tecnologia"].value_counts().reset_index()
        demanda.columns = ["tecnologia", "vacantes"]
        st.plotly_chart(px.bar(demanda, x="tecnologia", y="vacantes", title=f"Categorías en {fuente}"), use_container_width=True)
        columnas = [c for c in ["puesto", "empresa", "ubicacion", "experiencia", "salario_mostrado", "url_oferta"] if c in datos.columns]
        st.dataframe(datos[columnas], use_container_width=True, hide_index=True)
