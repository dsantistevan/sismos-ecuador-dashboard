"""Sismos en Ecuador 2000-2026 · Panel de análisis visual (TICP1024, G11).

Ejecutar en local:  python -m streamlit run app.py
Datos: catálogo USGS preparado con preparar_datos.py -> data/sismos_ecuador.csv
"""
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

DATA = Path(__file__).parent / "data" / "sismos_ecuador.csv"

# Paleta categórica validada (azul / naranja) y rampa secuencial azul.
AZUL, NARANJA, GRIS = "#257de0", "#f47230", "#c2c2c2"
COLOR_PROF = {"Superficial (<70 km)": AZUL, "Intermedio (70–300 km)": NARANJA}
SECUENCIAL = ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
CLASES_MAG = ["Menor (<4)", "Ligero (4–4,9)", "Moderado (5–5,9)", "Fuerte (6–6,9)", "Mayor (≥7)"]
ORDEN = {"clase_profundidad": ["Superficial (<70 km)", "Intermedio (70–300 km)"]}
LAYOUT = dict(margin=dict(l=10, r=10, t=40, b=10), font=dict(size=13), plot_bgcolor="white",
              legend=dict(orientation="h", y=1.12, x=0, title=None))

st.set_page_config(page_title="Sismos en Ecuador 2000–2026", page_icon="🌎", layout="wide")


@st.cache_data
def cargar() -> pd.DataFrame:
    d = pd.read_csv(DATA, encoding="utf-8")
    d["fecha"] = pd.to_datetime(d["fecha"])
    d["clase_magnitud"] = pd.Categorical(d["clase_magnitud"], CLASES_MAG, ordered=True)
    return d


datos = cargar()

# ---------------- Encabezado ----------------
st.title("Sismos en Ecuador, 2000–2026")
st.caption("¿Dónde, cuándo y a qué profundidad tiembla en Ecuador? Panel para personal de gestión de "
           "riesgos y ciudadanía informada. Fuente: USGS Earthquake Catalog (M ≥ 2,5).")

# ---------------- Filtros (barra lateral) ----------------
with st.sidebar:
    st.header("Filtros")
    a0, a1 = int(datos["anio"].min()), int(datos["anio"].max())
    anios = st.slider("Período (años)", a0, a1, (a0, a1))
    mags = st.slider("Rango de magnitud", 2.5, 8.0, (2.5, 8.0), step=0.1)
    regiones = sorted(datos["region"].unique())
    reg_sel = st.multiselect("Región", regiones,
                             default=[r for r in regiones if r != "Fuera de Ecuador"],
                             help="Región natural de la provincia de la localidad de referencia de USGS.")
    prof_sel = st.multiselect("Profundidad", list(COLOR_PROF), default=list(COLOR_PROF))
    sin_replicas = st.checkbox("Excluir réplicas probables", value=False,
                               help="Réplica probable: ocurre ≤ 90 días y ≤ 150 km después de un sismo M ≥ 6,5.")
    st.divider()
    st.caption("Datos: earthquake.usgs.gov (consulta FDSN, 01-dic-2026). "
               "Preprocesamiento propio: clases de magnitud y profundidad, provincia, región, "
               "energía liberada y réplicas.")

f = datos[datos["anio"].between(*anios) & datos["magnitud"].between(*mags)
          & datos["region"].isin(reg_sel) & datos["clase_profundidad"].isin(prof_sel)]
if sin_replicas:
    f = f[f["es_replica"] == "Independiente"]

if f.empty:
    st.warning("Ningún sismo cumple los filtros. Amplía el período, la magnitud o las regiones.")
    st.stop()

# ---------------- Indicadores clave ----------------
k1, k2, k3, k4 = st.columns(4)
k1.metric("Sismos registrados", f"{len(f):,}".replace(",", "."))
mayor = f.loc[f["magnitud"].idxmax()]
k2.metric("Magnitud máxima", f"{mayor['magnitud']:.1f}",
          help=f"{mayor['fecha_hora']} · {mayor['lugar_usgs']}")
k3.metric("Sismos M ≥ 5", f"{(f['magnitud'] >= 5).sum():,}".replace(",", "."))
anio_top = f.groupby("anio")["energia_tj"].sum()
k4.metric("Año con más energía liberada", str(anio_top.idxmax()),
          help=f"{anio_top.max() / anio_top.sum():.0%} de la energía de todo el período filtrado")

# ---------------- Vista principal: mapa + tendencia ----------------
c1, c2 = st.columns([1.1, 1])
with c1:
    st.subheader("¿Dónde ocurren?")
    m = f.sort_values("magnitud")  # los más fuertes quedan encima
    fig = px.scatter_map(
        m, lat="lat", lon="lon", color="clase_profundidad", size=(m["magnitud"] - 2) ** 2,
        size_max=22, category_orders=ORDEN, color_discrete_map=COLOR_PROF, zoom=5.2, center=dict(lat=-1.6, lon=-78.6),
        hover_name="lugar_usgs", map_style="carto-positron", opacity=0.75, height=520,
        hover_data={"magnitud": ":.1f", "profundidad_km": ":.0f", "fecha_hora": True,
                    "lat": False, "lon": False, "clase_profundidad": False},
        labels={"magnitud": "Magnitud", "profundidad_km": "Profundidad (km)", "fecha_hora": "Fecha"})
    fig.update_layout(**LAYOUT)
    st.plotly_chart(fig, use_container_width=True, config={"scrollZoom": False})
    st.caption("Tamaño = magnitud · color = profundidad. Los sismos superficiales se concentran en la costa "
               "(subducción de la placa de Nazca); los intermedios, bajo la Amazonía (Morona Santiago y Pastaza).")

with c2:
    st.subheader("¿Cómo cambia en el tiempo?")
    por_anio = (f.groupby(["anio", "clase_profundidad"]).size().rename("sismos").reset_index())
    fig = px.line(por_anio, x="anio", y="sismos", color="clase_profundidad", markers=True,
                  category_orders=ORDEN, color_discrete_map=COLOR_PROF, height=250,
                  labels={"anio": "Año", "sismos": "Número de sismos"})
    fig.update_traces(line_width=2, marker_size=6)
    fig.update_layout(**LAYOUT)
    fig.update_yaxes(rangemode="tozero", gridcolor="#e7e7e7")
    st.plotly_chart(fig, use_container_width=True)

    energia = f.groupby("anio")["energia_tj"].sum().reset_index()
    fig = px.bar(energia, x="anio", y="energia_tj", height=250, color_discrete_sequence=[AZUL],
                 labels={"anio": "Año", "energia_tj": "Energía liberada (TJ)"})
    fig.update_layout(**LAYOUT, bargap=0.15)
    fig.update_yaxes(gridcolor="#e7e7e7")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("El conteo y la energía cuentan historias distintas: 2016 (Pedernales, M 7,8) concentra "
               "la mayor energía y un pico de réplicas.")

# ---------------- Vistas complementarias ----------------
c3, c4, c5 = st.columns(3)
with c3:
    st.subheader("Distribución de magnitudes")
    fig = px.histogram(f, x="magnitud", color="clase_profundidad", nbins=30, barmode="stack",
                       category_orders=ORDEN, color_discrete_map=COLOR_PROF, height=330,
                       labels={"magnitud": "Magnitud", "count": "Sismos"})
    fig.update_layout(**LAYOUT, yaxis_title="Número de sismos")
    fig.update_yaxes(gridcolor="#e7e7e7")
    st.plotly_chart(fig, use_container_width=True)

with c4:
    st.subheader("Provincias con más sismos")
    prov = (f[f["region"].isin(["Costa", "Sierra", "Amazonía"])]
            .groupby("provincia").size().nlargest(10).sort_values().reset_index(name="sismos"))
    fig = px.bar(prov, x="sismos", y="provincia", orientation="h", height=330, text="sismos",
                 color_discrete_sequence=[AZUL], labels={"sismos": "Número de sismos", "provincia": ""})
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_layout(**LAYOUT)
    st.plotly_chart(fig, use_container_width=True)

with c5:
    st.subheader("Profundidad vs. magnitud")
    fig = px.scatter(f, x="profundidad_km", y="magnitud", color="clase_profundidad", height=330,
                     category_orders=ORDEN, color_discrete_map=COLOR_PROF, opacity=0.6, hover_name="lugar_usgs",
                     labels={"profundidad_km": "Profundidad (km)", "magnitud": "Magnitud"})
    fig.update_traces(marker_size=7)
    fig.update_layout(**LAYOUT)
    fig.update_yaxes(gridcolor="#e7e7e7")
    st.plotly_chart(fig, use_container_width=True)

st.caption("Casi todos los sismos registrados están entre M 4 y 5: por debajo de M 4 el catálogo global "
           "de USGS es incompleto en Ecuador (detecta pocos sismos pequeños), no es que no ocurran.")

# ---------------- Detalle ----------------
st.subheader("Los 10 sismos más fuertes del filtro")
top = f.nlargest(10, "magnitud").round({"profundidad_km": 0})[["fecha_hora", "magnitud", "profundidad_km", "lugar_usgs", "provincia",
                                  "es_replica"]]
st.dataframe(top.rename(columns={"fecha_hora": "Fecha (hora Ecuador)", "magnitud": "Magnitud",
                                 "profundidad_km": "Profundidad (km)", "lugar_usgs": "Lugar (USGS)",
                                 "provincia": "Provincia", "es_replica": "Tipo"}),
             hide_index=True, use_container_width=True)

if st.checkbox("Mostrar todos los datos filtrados"):
    st.dataframe(f.drop(columns=["id"]), hide_index=True, use_container_width=True)
    st.download_button("Descargar CSV filtrado", f.to_csv(index=False).encode("utf-8"),
                       "sismos_filtrados.csv", "text/csv")
