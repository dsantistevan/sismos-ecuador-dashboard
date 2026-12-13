"""Preprocesamiento del catálogo USGS de sismos en Ecuador (2000-2026).

Entrada : data/raw/usgs_ecuador_2000_2026.csv  (descarga directa de la API FDSN de USGS)
Salida  : data/sismos_ecuador.csv               (lo que lee app.py)

Uso: python preparar_datos.py
"""
from pathlib import Path
import unicodedata

import numpy as np
import pandas as pd

BASE = Path(__file__).parent
RAW = BASE / "data" / "raw" / "usgs_ecuador_2000_2026.csv"
OUT = BASE / "data" / "sismos_ecuador.csv"

# Localidad de referencia de USGS -> provincia (solo localidades ecuatorianas del catálogo)
PROVINCIA = {
    "palora": "Morona Santiago", "macas": "Morona Santiago", "gualaquiza": "Morona Santiago",
    "sucua": "Morona Santiago",
    "bahia de caraquez": "Manabí", "manta": "Manabí", "jipijapa": "Manabí", "pedernales": "Manabí",
    "montecristi": "Manabí", "rocafuerte": "Manabí", "sucre": "Manabí", "chone": "Manabí",
    "portoviejo": "Manabí", "junin": "Manabí", "santa ana": "Manabí", "pajan": "Manabí",
    "tosagua": "Manabí", "calceta": "Manabí", "boca suno": "Manabí", "san miguel": "Manabí",
    "puyo": "Pastaza", "montalvo": "Pastaza",
    "muisne": "Esmeraldas", "esmeraldas": "Esmeraldas", "rosa zarate": "Esmeraldas",
    "valdez": "Esmeraldas", "eloy alfaro": "Esmeraldas", "san lorenzo de esmeraldas": "Esmeraldas",
    "la union": "Esmeraldas", "pampanal de bolivar": "Esmeraldas",
    "tena": "Napo", "archidona": "Napo",
    "balao": "Guayas", "playas": "Guayas", "naranjal": "Guayas", "pedro carbo": "Guayas",
    "guayaquil": "Guayas", "milagro": "Guayas", "coronel marcelino mariduena": "Guayas",
    "el triunfo": "Guayas", "alfredo baquerizo moreno": "Guayas", "samborondon": "Guayas",
    "colimes": "Guayas", "lomas de sargentillo": "Guayas", "naranjito": "Guayas",
    "yaguachi nuevo": "Guayas", "palestina": "Guayas", "velasco ibarra": "Guayas",
    "santa lucia": "Guayas",
    "salinas": "Santa Elena", "santa elena": "Santa Elena", "la libertad": "Santa Elena",
    "alausi": "Chimborazo", "riobamba": "Chimborazo",
    "el angel": "Carchi", "san gabriel": "Carchi", "tulcan": "Carchi",
    "la troncal": "Cañar", "canar": "Cañar", "azogues": "Cañar",
    "yantzaza": "Zamora Chinchipe", "zamora": "Zamora Chinchipe",
    "la mana": "Cotopaxi", "san miguel de salcedo": "Cotopaxi", "pujili": "Cotopaxi",
    "latacunga": "Cotopaxi", "saquisili": "Cotopaxi",
    "puerto bolivar": "El Oro", "pinas": "El Oro", "santa rosa": "El Oro", "machala": "El Oro",
    "pasaje": "El Oro", "zaruma": "El Oro", "portovelo": "El Oro",
    "quito": "Pichincha", "oyambarillo": "Pichincha", "sangolqui": "Pichincha",
    "cayambe": "Pichincha", "machachi": "Pichincha",
    "celica": "Loja", "loja": "Loja", "cariamanga": "Loja", "catamayo": "Loja", "macara": "Loja",
    "cotacachi": "Imbabura", "pimampiro": "Imbabura", "otavalo": "Imbabura",
    "santo domingo de los colorados": "Santo Domingo de los Tsáchilas",
    "cuenca": "Azuay", "gualaceo": "Azuay", "nulti": "Azuay",
    "pillaro": "Tungurahua", "banos": "Tungurahua", "ambato": "Tungurahua",
    "puerto francisco de orellana": "Orellana",
    "nueva loja": "Sucumbíos",
    "ventanas": "Los Ríos",
}

REGION = {
    "Esmeraldas": "Costa", "Manabí": "Costa", "Guayas": "Costa", "Santa Elena": "Costa",
    "El Oro": "Costa", "Los Ríos": "Costa", "Santo Domingo de los Tsáchilas": "Costa",
    "Carchi": "Sierra", "Imbabura": "Sierra", "Pichincha": "Sierra", "Cotopaxi": "Sierra",
    "Tungurahua": "Sierra", "Chimborazo": "Sierra", "Cañar": "Sierra", "Azuay": "Sierra",
    "Loja": "Sierra",
    "Sucumbíos": "Amazonía", "Napo": "Amazonía", "Orellana": "Amazonía", "Pastaza": "Amazonía",
    "Morona Santiago": "Amazonía", "Zamora Chinchipe": "Amazonía",
}

CLASES_MAG = ["Menor (<4)", "Ligero (4–4,9)", "Moderado (5–5,9)", "Fuerte (6–6,9)", "Mayor (≥7)"]
CLASES_PROF = ["Superficial (<70 km)", "Intermedio (70–300 km)"]


def sin_tildes(texto: str) -> str:
    texto = unicodedata.normalize("NFKD", texto)
    return "".join(c for c in texto if not unicodedata.combining(c)).lower().strip()


def localidad(place: str) -> str:
    """'27 km SSE of Muisne, Ecuador' -> 'Muisne'."""
    nombre = place.rsplit(", ", 1)[0] if ", " in place else place
    return nombre.split(" of ", 1)[1] if " of " in nombre else nombre


def pais(place: str) -> str:
    ultimo = place.rsplit(", ", 1)[-1].lower()
    if "peru" in ultimo:
        return "Perú"
    if "colombia" in ultimo:
        return "Colombia"
    return "Ecuador"


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def main() -> None:
    d = pd.read_csv(RAW, encoding="utf-8")
    n0 = len(d)

    # 1. Limpieza: solo terremotos, sin duplicados por id, con magnitud y coordenadas.
    d = d[d["type"] == "earthquake"].drop_duplicates("id").dropna(subset=["mag", "latitude", "longitude", "depth"])

    # 2. Selección de columnas útiles (se descartan errores, nst, gap, etc.).
    d = d[["id", "time", "latitude", "longitude", "depth", "mag", "magType", "place"]].copy()
    d["place"] = d["place"].str.replace("?", "í", regex=False)  # 1 registro con tilde dañada

    # 3. Atributos derivados.
    t = pd.to_datetime(d["time"], utc=True).dt.tz_convert("America/Guayaquil")
    d["fecha_hora"] = t.dt.strftime("%Y-%m-%d %H:%M")
    d["fecha"] = t.dt.date.astype(str)
    d["anio"] = t.dt.year
    d["mes"] = t.dt.month
    d["pais"] = d["place"].map(pais)
    d["localidad_ref"] = d["place"].map(localidad)
    d["provincia"] = np.where(
        d["pais"] == "Ecuador",
        d["localidad_ref"].map(lambda x: PROVINCIA.get(sin_tildes(x), "Sin localidad (mar o sin referencia)")),
        "Fuera de Ecuador",
    )
    d["region"] = d["provincia"].map(REGION).fillna(
        pd.Series(np.where(d["pais"] == "Ecuador", "Sin asignar", "Fuera de Ecuador"), index=d.index))
    d["clase_magnitud"] = pd.cut(d["mag"], [0, 3.95, 4.95, 5.95, 6.95, 10], labels=CLASES_MAG, right=False)
    d["clase_profundidad"] = pd.cut(d["depth"], [-1, 70, 300], labels=CLASES_PROF, right=False)
    # Energía sísmica liberada (Gutenberg-Richter): log10 E[J] = 1,5 M + 4,8
    d["energia_tj"] = 10 ** (1.5 * d["mag"] + 4.8) / 1e12  # en terajulios

    # Réplica probable: dentro de 90 días y 150 km de un sismo previo de M >= 6,5.
    principales = d[d["mag"] >= 6.5].sort_values("time")
    d["replica_de"] = ""
    tt = pd.to_datetime(d["time"], utc=True)
    for _, p in principales.iterrows():
        tp = pd.to_datetime(p["time"], utc=True)
        ventana = (tt > tp) & (tt <= tp + pd.Timedelta(days=90))
        cerca = haversine_km(d["latitude"], d["longitude"], p["latitude"], p["longitude"]) <= 150
        etiqueta = f"M{p['mag']:.1f} {tp.tz_convert('America/Guayaquil'):%Y-%m-%d}"
        d.loc[ventana & cerca & (d["replica_de"] == "") & (d["mag"] < p["mag"]), "replica_de"] = etiqueta
    d["es_replica"] = np.where(d["replica_de"] != "", "Réplica probable", "Independiente")

    d = d.rename(columns={"latitude": "lat", "longitude": "lon", "depth": "profundidad_km",
                          "mag": "magnitud", "magType": "tipo_magnitud", "place": "lugar_usgs"})
    d = d.drop(columns=["time"]).sort_values("fecha_hora")
    OUT.parent.mkdir(exist_ok=True)
    d.to_csv(OUT, index=False, encoding="utf-8")
    print(f"{n0} filas crudas -> {len(d)} filas limpias -> {OUT.name}")
    print(d["region"].value_counts().to_dict())
    print(d["es_replica"].value_counts().to_dict())


if __name__ == "__main__":
    main()
