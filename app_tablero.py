#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tablero Web Interactivo — Monitor Hidrológico de Concepción (v8.0)
Orden de lectura: nivel frente al muro, indicadores, proyección, situación y detalle por pestañas.
"""

from datetime import datetime
import html
import json
from pathlib import Path
import re
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import streamlit as st

import rio_concepcion_ml as motor

try:
    import noticias_concepcion as mod_noticias
    TIENE_NOTICIAS = True
except ImportError:
    mod_noticias = None
    TIENE_NOTICIAS = False

st.set_page_config(
    page_title="Río Paraguay en Concepción",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

ZONA_PY = ZoneInfo("America/Asuncion")
COORD_CONCEPCION = (-23.40, -57.43)
COTA_CORONAMIENTO_MURO = motor.COTA_CORONAMIENTO_MURO
FUENTE = "Barlow, 'Segoe UI', sans-serif"

TEMAS = {
    "Claro": {
        "es_oscuro": False, "bg": "#F2F5F5", "card": "#FFFFFF", "subtle": "#E6ECEE", "line": "#D3DDE0",
        "text": "#10252D", "muted": "#435963", "soft": "#5A6E77", "accent": "#0F6FA8", "proj": "#D9591C",
        "proj_fill": "rgba(217,89,28,0.14)", "success": "#1B7446", "warning": "#A34A08", "danger": "#B91C2B",
        "success_soft": "#E1F1E8", "warning_soft": "#FBEBDD", "danger_soft": "#FBE5E7", "map_style": "carto-positron",
    },
    "Oscuro": {
        "es_oscuro": True, "bg": "#0A161B", "card": "#11222A", "subtle": "#1A2F39", "line": "#28404A",
        "text": "#E8F0F2", "muted": "#B7C7CD", "soft": "#92A7AF", "accent": "#3D9BD1", "proj": "#E06A2C",
        "proj_fill": "rgba(224,106,44,0.20)", "success": "#5CC48B", "warning": "#F0A35C", "danger": "#FF8088",
        "success_soft": "#13352A", "warning_soft": "#3A2817", "danger_soft": "#3D1D23", "map_style": "carto-darkmatter",
    },
}

WMO_DESC = {
    0: "Despejado", 1: "Mayormente despejado", 2: "Parcialmente nublado", 3: "Nublado",
    45: "Niebla", 48: "Niebla con escarcha", 51: "Llovizna ligera", 53: "Llovizna moderada",
    55: "Llovizna intensa", 61: "Lluvia ligera", 63: "Lluvia moderada", 65: "Lluvia fuerte",
    80: "Chaparrones ligeros", 81: "Chaparrones moderados", 82: "Chaparrones intensos",
    95: "Tormenta eléctrica", 96: "Tormenta con granizo", 99: "Tormenta severa",
}


def calcular_riesgo_pluvial_seguro(lluvia_24h: float, max_1h: float, max_3h: float, nivel_rio: float) -> dict:
    """Usa motor.calcular_riesgo_pluvial si existe; de lo contrario aplica respaldo local."""
    if hasattr(motor, "calcular_riesgo_pluvial"):
        return motor.calcular_riesgo_pluvial(lluvia_24h, max_1h, max_3h, nivel_rio)
    factor_bloqueo = float(np.clip((nivel_rio - 6.00) / 2.50, 0.0, 1.0))
    score = int(round(min(
        100.0,
        min(40.0, (max(0.0, lluvia_24h) / 120.0) * 40.0)
        + min(20.0, (max(0.0, max_1h) / 35.0) * 20.0)
        + min(20.0, (max(0.0, max_3h) / 60.0) * 20.0)
        + factor_bloqueo * 20.0,
    )))
    if score >= 75:
        return {"score": score, "nivel": "Extremo", "color_key": "danger", "resumen": "Alta probabilidad de anegamiento brusco en barrios bajos."}
    if score >= 50:
        return {"score": score, "nivel": "Alto", "color_key": "warning", "resumen": "Riesgo elevado en Calaverita, San Antonio y Zanja León."}
    if score >= 25:
        return {"score": score, "nivel": "Moderado", "color_key": "accent", "resumen": "Presión pluvial manejable con drenaje lento."}
    return {"score": score, "nivel": "Bajo", "color_key": "success", "resumen": "Sin tormentas bruscas inmediatas."}


def cargar_geojson_satelital():
    ruta_sat = motor.BASE_DIR / "inundacion_satelital.geojson"
    if not ruta_sat.exists():
        return None
    try:
        datos = json.loads(ruta_sat.read_text(encoding="utf-8"))
        for idx, feat in enumerate(datos.get("features", [])):
            feat["id"] = str(feat.get("id", idx))
        return datos
    except Exception:
        return None


def direccion_viento_txt(grados: float) -> str:
    return ["N", "NE", "E", "SE", "S", "SO", "O", "NO"][int((grados + 22.5) // 45) % 8]



def nf(valor, dec: int = 2, signo: bool = False) -> str:
    """Número con coma decimal."""
    if valor is None or pd.isna(valor):
        return "s/d"
    return f"{float(valor):{'+' if signo else ''},.{dec}f}".replace(",", "§").replace(".", ",").replace("§", ".")


def fecha_corta(valor) -> str:
    return pd.to_datetime(valor).strftime("%d/%m")


def esc(texto) -> str:
    return html.escape(str(texto), quote=True)


def variacion_html(cm: float) -> str:
    if round(cm) > 0:
        return f'<span class="var sube">▲ {abs(cm):.0f} cm</span>'
    if round(cm) < 0:
        return f'<span class="var baja">▼ {abs(cm):.0f} cm</span>'
    return '<span class="var">Igual</span>'


def clasificar_nivel(nivel: float):
    if nivel >= COTA_CORONAMIENTO_MURO:
        return "Sobrepaso del muro", "#C81E2E"
    if nivel >= motor.UMBRAL_DESASTRE:
        return "Nivel de desastre", "#C81E2E"
    if nivel >= motor.UMBRAL_CRITICO:
        return "Nivel crítico", "#B4540A"
    if nivel >= motor.UMBRAL_ALERTA:
        return "Nivel de alerta", "#8F6400"
    return "Nivel normal", "#1B7446"


def aplicar_estilos_tema(t: dict):
    vars_css = "".join(f"--{k.replace('_', '-')}:{v};" for k, v in t.items() if isinstance(v, str))
    st.html("<style>@import url('https://fonts.googleapis.com/css2?family=Barlow:wght@400;500;600;700&display=swap');:root{" + vars_css + "}" + """
.stApp { background:var(--bg); color:var(--text); color-scheme:""" + ("dark" if t["es_oscuro"] else "light") + """; }
.stApp, .stApp p, .stApp button, .stApp input, .stApp label, .stApp a, .stApp h2, .stApp h3, .stApp div:not([data-testid="stIconMaterial"]) { font-family:Barlow,'Segoe UI',sans-serif; }
.stApp p, .stApp label, .stApp h2, .stApp h3, .stApp [data-testid="stWidgetLabel"] * { color:var(--text); }
header[data-testid="stHeader"] { background:transparent; }
.block-container { max-width:1240px; padding:2.6rem 1.5rem 3rem; }
section[data-testid="stSidebar"] { background:var(--card); border-right:1px solid var(--line); }
.stApp button[kind="secondary"], .stApp button[data-variant="segmented_control"], .stApp [data-testid="stSelectbox"] [role="group"] { background:var(--card); color:var(--text); border-color:var(--line); }
.stApp button[kind="primary"], .stApp button[data-variant="segmented_control"][aria-checked="true"], .stApp button[data-variant="segmented_control"][aria-checked="true"]:hover { background:#0F6FA8; border-color:#0F6FA8; color:#fff; }
header[data-testid="stHeader"] button, header[data-testid="stHeader"] [data-testid="stIconMaterial"] { color:var(--text); }
[data-testid="stMarkdownContainer"]:has(.portada), [data-testid="stMarkdownContainer"]:has(.tabla) { margin-bottom:0; }
.stApp button[data-variant="segmented_control"] * { color:inherit; }
[role="listbox"], [role="listbox"] [role="option"] { background:var(--card); color:var(--text); }
[role="listbox"] [role="option"]:hover, [role="listbox"] [role="option"][data-focused] { background:var(--subtle); }
.stApp button[kind="primary"] p { color:#fff; }
.stApp button:focus-visible, .stApp a:focus-visible { outline:3px solid var(--proj); outline-offset:2px; }
.stApp input { background:var(--card); color:var(--text); }
[data-stale="true"] { opacity:1 !important; }
.st-key-ctrl_seccion { border-bottom:1px solid var(--line); padding-bottom:14px; margin-top:8px; }
.stApp .st-key-ctrl_seccion button { padding:9px 18px; min-height:44px; } .stApp .st-key-ctrl_seccion button p { font-size:16px; font-weight:600; }

.barra h1 { font:700 24px/1.2 Barlow,'Segoe UI',sans-serif; margin:0; padding:0; color:var(--text); }
.barra p { margin:3px 0 0; font-size:15px; color:var(--muted); }
.aviso { background:var(--warning-soft); color:var(--text); border:1px solid var(--warning); border-radius:6px; padding:12px 16px; font-size:16px; line-height:1.45; }

.portada { display:grid; grid-template-columns:minmax(0,5fr) minmax(0,6fr); background:#0D2B36; color:#F1F7F8; border-radius:10px; overflow:hidden; }
.portada .dato { padding:32px 36px; display:flex; flex-direction:column; justify-content:center; }
.portada .estado { align-self:flex-start; color:#fff; font-size:16px; font-weight:600; padding:5px 12px; border-radius:4px; }
.portada .nivel { font-size:104px; font-weight:700; line-height:1; letter-spacing:-.03em; margin:18px 0 6px; }
.portada .nivel small { font-size:36px; font-weight:500; letter-spacing:0; margin-left:8px; color:#B9D0D7; }
.portada .frase { font-size:20px; line-height:1.4; margin:0; color:#F1F7F8; max-width:26em; }
.portada .fuente { font-size:14.5px; color:#A9C3CB; margin:14px 0 0; }
.portada figure { margin:0; background:#123A48; display:flex; flex-direction:column; justify-content:flex-end; }
.portada svg { display:block; width:100%; height:auto; }
.portada figcaption { font-size:13px; color:#B9D0D7; padding:8px 14px; background:#0D2B36; }

.stApp dl.indicadores { margin:0; padding:0; display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); background:var(--card); border:1px solid var(--line); border-radius:10px; }
.indicadores > div { padding:18px 22px; border-left:1px solid var(--line); }
.indicadores > div:first-child { border-left:0; }
.indicadores dt, .rotulo { font-size:15px; font-weight:500; color:var(--muted); }
.indicadores .v { font-size:32px; font-weight:700; line-height:1.15; margin:4px 0; color:var(--text); }
.indicadores .n { font-size:14.5px; line-height:1.4; color:var(--soft); }

.titulo { font:700 21px/1.25 Barlow,'Segoe UI',sans-serif; color:var(--text); margin:14px 0 0; padding:0; }
.bajada { font-size:15px; line-height:1.45; color:var(--muted); margin:4px 0 0; max-width:72ch; }
.var { font-weight:600; color:var(--muted); white-space:nowrap; }
.var.sube { color:var(--danger); } .var.baja { color:var(--success); }

.situacion { display:grid; grid-template-columns:minmax(0,1fr) minmax(0,1fr); gap:36px; }
.situacion h3, .panel h3 { font:700 18px/1.3 Barlow,'Segoe UI',sans-serif; margin:0 0 6px; padding:0; color:var(--text); }
.stApp ul.lista { margin:0; padding:0; list-style:none; }
.stApp ul.lista li { margin:0; padding:12px 0; border-top:1px solid var(--line); font-size:16px; line-height:1.5; color:var(--text); }
.lista b { font-weight:600; }
.lista .meta { display:block; font-size:14px; color:var(--soft); }
.lista a { color:var(--text); font-weight:600; text-decoration:none; } .lista a:hover { color:var(--accent); text-decoration:underline; }
.pri { display:inline-block; font-size:13.5px; font-weight:600; border-radius:4px; padding:1px 8px; margin-left:6px; background:var(--subtle); color:var(--muted); }
.pri.Alta { background:var(--danger-soft); color:var(--danger); } .pri.Media { background:var(--warning-soft); color:var(--warning); }

.tabla-caja { overflow-x:auto; background:var(--card); border:1px solid var(--line); border-radius:10px; }
.stApp table.tabla { margin:0; width:100%; border-collapse:collapse; font-size:15.5px; color:var(--text); font-variant-numeric:tabular-nums; }
.tabla th { text-align:left; font-size:14px; font-weight:500; color:var(--muted); padding:12px 16px; border-bottom:1px solid var(--line); white-space:nowrap; }
.stApp .tabla td, .stApp .tabla th { border-left:0; border-right:0; border-top:0; }
.tabla td { padding:10px 16px; border-bottom:1px solid var(--line); white-space:nowrap; }
.stApp .tabla tbody tr:last-child td { border-bottom:0; }
.tabla .num { text-align:right; } .tabla .foco td { background:var(--subtle); font-weight:700; }
.tabla small { display:block; font-size:13.5px; font-weight:400; color:var(--soft); }
.rango { position:relative; height:16px; min-width:220px; }
.rango i { position:absolute; top:6px; height:4px; border-radius:2px; background:var(--proj); opacity:.35; }
.rango b { position:absolute; top:3px; width:10px; height:10px; margin-left:-5px; border-radius:50%; background:var(--proj); }
.rango u { position:absolute; top:0; height:16px; width:1px; background:var(--danger); }

.stApp ul.sectores { max-height:500px; overflow-y:auto; background:var(--card); border:1px solid var(--line); border-radius:10px; padding:0 16px; }
.stApp ul.sectores li { display:grid; grid-template-columns:26px minmax(0,1fr); gap:12px; padding:11px 0; }
.stApp ul.sectores li:first-child { border-top:0; }
.sectores .nro { width:24px; height:24px; border-radius:50%; color:#fff; font-size:13px; font-weight:700; display:grid; place-items:center; margin-top:1px; }
.clave { display:flex; flex-wrap:wrap; gap:6px 20px; font-size:15px; color:var(--text); }
.clave i { display:inline-block; width:12px; height:12px; border-radius:50%; margin-right:7px; vertical-align:-1px; }

.dias { display:grid; grid-template-columns:repeat(7,minmax(0,1fr)); background:var(--card); border:1px solid var(--line); border-radius:10px; }
.dias > div { padding:14px; border-left:1px solid var(--line); font-size:14.5px; line-height:1.45; color:var(--muted); }
.dias > div:first-child { border-left:0; }
.dias strong { display:block; color:var(--text); font-size:16px; } .dias .t { color:var(--text); font-size:20px; font-weight:700; margin:4px 0; }
.dias .c { min-height:2.9em; }

@media (max-width:820px) {
  .block-container { padding:3.2rem 1rem 2rem; }
  .portada, .situacion { grid-template-columns:minmax(0,1fr); } .situacion { gap:24px; }
  .portada .dato { padding:22px 20px; } .portada .nivel { font-size:80px; margin-top:14px; } .portada .frase { font-size:18px; }
  .stApp dl.indicadores { grid-template-columns:repeat(2,minmax(0,1fr)); }
  .indicadores > div { padding:14px 16px; } .indicadores > div:nth-child(odd) { border-left:0; } .indicadores > div:nth-child(n+3) { border-top:1px solid var(--line); }
  .indicadores .v { font-size:26px; }
  .dias { grid-template-columns:minmax(0,1fr); }
  .dias > div { display:grid; grid-template-columns:4.6em minmax(0,1fr) auto; gap:2px 12px; border-left:0; border-top:1px solid var(--line); padding:11px 14px; }
  .dias > div:first-child { border-top:0; } .dias .t { margin:0; font-size:16px; order:3; } .dias .c { min-height:0; } .dias .l { grid-column:2 / -1; order:4; }
  .stApp .tabla td, .stApp .tabla th { padding-left:9px; padding-right:9px; } .opcional { display:none; } .stApp .tabla td:first-child { white-space:normal; }
  .stApp ul.sectores { max-height:none; }
}
</style>""")


@st.cache_data(ttl=1800)
def cargar_datos_tablero():
    if not motor.ARCHIVO_HISTORICO.exists() or not motor.ARCHIVO_PROYECCION.exists():
        motor.main()
    df_hist = pd.read_csv(motor.ARCHIVO_HISTORICO, parse_dates=["fecha"]).set_index("fecha").sort_index()
    df_proj = pd.read_csv(motor.ARCHIVO_PROYECCION)
    df_aud = pd.read_csv(motor.ARCHIVO_AUDITORIA) if motor.ARCHIVO_AUDITORIA.exists() else pd.DataFrame()
    validacion = json.loads(motor.ARCHIVO_VALIDACION.read_text(encoding="utf-8")) if motor.ARCHIVO_VALIDACION.exists() else {}
    ruta_meta = getattr(motor, "ARCHIVO_METADATOS", motor.BASE_DIR / "metadatos_fuentes.json")
    meta = json.loads(ruta_meta.read_text(encoding="utf-8")) if ruta_meta.exists() else {}
    return df_hist, df_proj, df_aud, validacion, meta


@st.cache_data(ttl=900)
def cargar_clima_concepcion_vivo():
    lat, lon = COORD_CONCEPCION
    params = {
        "latitude": lat, "longitude": lon, "timezone": "America/Asuncion", "models": "best_match",
        "current": "temperature_2m,relative_humidity_2m,apparent_temperature,precipitation,weather_code,wind_speed_10m,wind_direction_10m,surface_pressure",
        "hourly": "temperature_2m,precipitation_probability,precipitation,weather_code,wind_speed_10m",
        "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_sum,precipitation_probability_max,wind_speed_10m_max",
        "forecast_days": 7,
    }
    try:
        r = requests.get("https://api.open-meteo.com/v1/forecast", params=params, timeout=10)
        r.raise_for_status()
        data = r.json()
        data["_consultado_py"] = datetime.now(ZONA_PY).strftime("%d/%m %H:%M PY")
        return data
    except Exception as exc:
        return {"_error": str(exc)}


@st.cache_data(ttl=1800, show_spinner=False)
def cargar_paquete_noticias(en_vivo: bool = False) -> dict:
    """Usa lo que guardó el bot. Consultar los diarios tarda varios segundos: solo se hace si el usuario lo pide."""
    paq = {}
    if motor.ARCHIVO_NOTICIAS.exists():
        try:
            paq = json.loads(motor.ARCHIVO_NOTICIAS.read_text(encoding="utf-8"))
        except Exception:
            pass
    if en_vivo and TIENE_NOTICIAS:
        nuevo = mod_noticias.obtener_noticias_y_acciones()
        paq = nuevo if nuevo.get("noticias") else paq
    return paq


def cargar_noticias_locales(dias_max: int = 4) -> dict:
    paq = cargar_paquete_noticias(st.session_state.get("noticias_en_vivo", False))
    if TIENE_NOTICIAS and paq.get("noticias"):
        return mod_noticias.filtrar_por_dias(paq, dias_max)
    return {"actualizado_py": "No disponible", "noticias": [], "acciones": []}


def obtener_lluvia_efectiva(df_hist: pd.DataFrame, meta: dict):
    l24 = float(df_hist["lluvia_conc"].dropna().iloc[-1]) if "lluvia_conc" in df_hist.columns and df_hist["lluvia_conc"].notna().any() else 0.0
    l48 = float(df_hist["lluvia_conc"].dropna().tail(2).sum()) if "lluvia_conc" in df_hist.columns and df_hist["lluvia_conc"].notna().any() else 0.0
    dmh_hoy = meta.get("dmh_lluvia_auto_conc_mm")
    if dmh_hoy is not None and float(dmh_hoy) > l24:
        l48 = l48 - l24 + float(dmh_hoy)
        l24 = float(dmh_hoy)
    m1 = float(df_hist["lluvia_max_1h"].dropna().iloc[-1]) if "lluvia_max_1h" in df_hist.columns and df_hist["lluvia_max_1h"].notna().any() else float(meta.get("lluvia_max_1h_conc_mm") or 0.0)
    m3 = float(df_hist["lluvia_max_3h"].dropna().iloc[-1]) if "lluvia_max_3h" in df_hist.columns and df_hist["lluvia_max_3h"].notna().any() else float(meta.get("lluvia_max_3h_conc_mm") or 0.0)
    return l24, l48, m1, m3



def estilo_figura(fig: go.Figure, t: dict, alto: int, **extra) -> go.Figure:
    fig.update_layout(**{
        "template": "plotly_dark" if t["es_oscuro"] else "plotly_white",
        "paper_bgcolor": "rgba(0,0,0,0)", "plot_bgcolor": "rgba(0,0,0,0)", "separators": ",.",
        "font": dict(color=t["muted"], family=FUENTE, size=14), "height": alto,
        "hoverlabel": dict(bgcolor=t["card"], bordercolor=t["line"], font=dict(color=t["text"], family=FUENTE, size=14)),
        "legend": dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(color=t["text"])),
        "margin": dict(l=44, r=12, t=40, b=32), "dragmode": False, **extra,
    })
    fig.update_xaxes(gridcolor=t["line"], linecolor=t["line"], showgrid=False, zeroline=False)
    fig.update_yaxes(gridcolor=t["line"], linecolor=t["line"], zeroline=False)
    return fig


def mostrar_figura(fig: go.Figure, clave: str, mapa: bool = False):
    config = {"displayModeBar": False, "scrollZoom": False}
    if mapa:  # Zoom con botones: con la rueda, el mapa atrapaba el desplazamiento de la página.
        config |= {"displayModeBar": True, "displaylogo": False, "modeBarButtons": [["zoomInMap", "zoomOutMap", "resetViewMap"]]}
    st.plotly_chart(fig, width="stretch", theme=None, key=clave, config=config)


def selector(rotulo: str, opciones: list, inicial, clave: str, **extra):
    """segmented_control que siempre conserva una opción: tocar la elegida no la desmarca, y se recuerda al cambiar de sección."""
    previa = f"_{clave}"
    if st.session_state.get(previa) not in opciones:
        st.session_state[previa] = inicial
    if st.session_state.get(clave) not in opciones:
        st.session_state[clave] = st.session_state[previa]

    def conservar():
        if st.session_state[clave] is None:
            st.session_state[clave] = st.session_state[previa]

    st.session_state[previa] = st.segmented_control(rotulo, opciones, key=clave, on_change=conservar, **extra)
    return st.session_state[previa]


def html_con_svg(codigo: str):
    """st.html elimina los <svg>; st.markdown los conserva."""
    st.markdown(codigo, unsafe_allow_html=True)


def titulo(texto: str, bajada: str = ""):
    st.html(f'<h2 class="titulo">{texto}</h2>' + (f'<p class="bajada">{bajada}</p>' if bajada else ""))


def tabla_html(encabezados: list, filas: list, foco: int = -1) -> str:
    """encabezados: (texto, clase). filas: listas de celdas ya formateadas."""
    th = "".join(f'<th class="{c}">{h}</th>' for h, c in encabezados)
    tr = "".join(
        f'<tr class="{"foco" if i == foco else ""}">' + "".join(f'<td class="{c}">{v}</td>' for v, (_, c) in zip(f, encabezados)) + "</tr>"
        for i, f in enumerate(filas)
    )
    return f'<div class="tabla-caja"><table class="tabla"><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table></div>'


def corte_rio_svg(nivel: float, pico: float) -> str:
    """Corte esquemático río / muro / ciudad con la regla de alturas."""
    ancho, alto = 440, 262
    piso = min(5.0, float(np.floor(nivel)) - 1.0)
    techo = max(10.0, float(np.ceil(max(nivel, pico) + 0.4)))

    def y(m):
        return 16 + (techo - m) / (techo - piso) * (alto - 16)

    muro = COTA_CORONAMIENTO_MURO
    p = []
    fin_agua = ancho if nivel >= muro else 276
    p.append(f'<rect x="46" y="{y(nivel):.1f}" width="{fin_agua - 46}" height="{alto - y(nivel):.1f}" fill="#1F7FB0"/>')
    p.append(f'<polygon points="290,{alto} 290,{y(6.9):.1f} 372,{y(7.7):.1f} 440,{y(9.6):.1f} 440,{alto}" fill="#56483B"/>')
    p.append(f'<rect x="272" y="{y(muro):.1f}" width="18" height="{alto - y(muro):.1f}" fill="#D5DADB"/>')
    p.append(f'<rect x="0" y="0" width="46" height="{alto}" fill="#0D2B36"/>')
    paso = 1 if techo - piso <= 8 else 2
    for m in range(int(np.ceil(piso)), int(techo) + 1):
        largo = 10 if (m % paso == 0) else 5
        p.append(f'<line x1="{46 - largo}" x2="46" y1="{y(m):.1f}" y2="{y(m):.1f}" stroke="#B9D0D7" stroke-width="1.5"/>')
        if m % paso == 0 and y(m) < alto - 4:
            p.append(f'<text x="31" y="{y(m) + 4.3:.1f}" text-anchor="end" fill="#D7E5E9" font-size="13">{m}</text>')
    for ref, txt in ((motor.RECORD_HISTORICO_1992, "Récord 1992"), (motor.UMBRAL_DESASTRE, "Desastre")):
        p.append(f'<line x1="46" x2="272" y1="{y(ref):.1f}" y2="{y(ref):.1f}" stroke="#F1F7F8" stroke-opacity=".55"/>')
        p.append(f'<text x="264" y="{y(ref) + 14:.1f}" text-anchor="end" fill="#F1F7F8" font-size="13">{txt} {nf(ref)}</text>')
    p.append(f'<line x1="46" x2="{fin_agua}" y1="{y(nivel):.1f}" y2="{y(nivel):.1f}" stroke="#9BDBFA" stroke-width="2.5"/>')
    p.append(f'<text x="56" y="{y(nivel) - 7:.1f}" fill="#FFFFFF" font-size="14" font-weight="700">Hoy {nf(nivel)}</text>')
    if pico > nivel + 0.02:
        p.append(f'<line x1="150" x2="{ancho}" y1="{y(pico):.1f}" y2="{y(pico):.1f}" stroke="#FFB27D" stroke-width="2" stroke-dasharray="6 4"/>')
        p.append(f'<text x="432" y="{y(pico) - 7:.1f}" text-anchor="end" fill="#FFC9A3" font-size="13.5" font-weight="600">Pico previsto {nf(pico)}</text>')
    p.append(f'<text x="298" y="{y(muro) + 15:.1f}" fill="#FFFFFF" font-size="13.5" font-weight="600">Muro {nf(muro)}</text>')
    p.append(f'<text x="298" y="{y(6.9) + 22:.1f}" fill="#F3E9DE" font-size="13">Barrios bajos</text>')
    alt = f"Corte esquemático: río a {nf(nivel)} metros, coronamiento del muro a {nf(muro)} metros"
    return f'<svg viewBox="0 0 {ancho} {alto}" role="img" aria-label="{alt}">{"".join(p)}</svg>'


def renderizar_portada(nivel, var_cm, pico, fecha_hoy, es_manual):
    estado, color = clasificar_nivel(nivel)
    dif = (nivel - COTA_CORONAMIENTO_MURO) * 100
    dist = f"{abs(dif):.0f} cm" if abs(dif) < 100 else f"{nf(abs(dif) / 100)} m"
    rel = f"El río está <b>{dist} por {'encima' if dif >= 0 else 'debajo'} del muro</b>"
    ref = "la última lectura oficial" if es_manual else "el parte anterior"
    if round(var_cm) == 0:
        mov = "sin cambios respecto " + ("de la última lectura oficial" if es_manual else "del parte anterior")
    else:
        mov = f"{'subió' if var_cm > 0 else 'bajó'} {abs(var_cm):.0f} cm desde {ref}"
    origen = "Lectura manual cargada en este tablero (COE / Puerto)" if es_manual else f"Parte oficial DMH del {fecha_hoy.strftime('%d/%m/%Y')}, 07:00"
    html_con_svg(f"""<section class="portada">
<div class="dato"><span class="estado" style="background:{color}">{estado}</span>
<div class="nivel">{nf(nivel)}<small>metros</small></div>
<p class="frase">{rel} y {mov}.</p><p class="fuente">{origen}</p></div>
<figure>{corte_rio_svg(nivel, pico)}<figcaption>Esquema ilustrativo. Alturas en metros, distancias sin escala.</figcaption></figure>
</section>""")


def renderizar_indicadores(df_hist, df_proj, df_aud, meta, nivel, n_pico, f_pico):
    l24, l48, m1, m3 = obtener_lluvia_efectiva(df_hist, meta)
    rp = calcular_riesgo_pluvial_seguro(l24, m1, m3, nivel)
    dr = (nivel - motor.RECORD_HISTORICO_1992) * 100
    sem = df_proj["horizonte_dias"] <= 7
    mae_cv = float(df_proj.loc[sem, "mae_cm"].mean())
    aud7 = df_aud[(df_aud["horizonte_dias"] <= 7) & (df_aud["modelo_usado"] == motor.NOMBRE_MODELO)] if not df_aud.empty else df_aud
    if len(aud7) >= 5:
        err, nota = float(aud7["error_abs_cm"].mean()), f"Medido en {len(aud7)} pronósticos recientes. En la validación histórica: ±{nf(mae_cv, 0)} cm"
    else:
        err, nota = mae_cv, "Medido en crecidas pasadas, con el río en esta misma situación"
    celdas = [
        ("Máximo previsto en 15 días", f"{nf(n_pico)} m", f"Hacia el {fecha_corta(f_pico)}"),
        ("Frente al récord de 1992", f"{nf(dr, 0, True)} cm", f"El récord era {nf(motor.RECORD_HISTORICO_1992)} m"),
        ("Riesgo por lluvia en la ciudad", rp["nivel"], f"{rp['score']} de 100. Cayeron {nf(l48, 0)} mm en 48 h"),
        ("Error medio, 1 a 7 días", f"±{nf(err, 0)} cm", nota),
    ]
    st.html('<dl class="indicadores">' + "".join(f'<div><dt>{a}</dt><dd class="v" style="margin-left:0">{b}</dd><dd class="n" style="margin-left:0">{c}</dd></div>' for a, b, c in celdas) + "</dl>")


def renderizar_situacion(df_hist, df_proj, nivel_hoy, meta, noticias_pkg):
    l24, l48, m1, _ = obtener_lluvia_efectiva(df_hist, meta)
    if l24 >= 100:
        lluvia = "El río alto bloquea la salida de los arroyos Calaverita, Guasu y Zanja León. Puede haber anegamientos bruscos lejos de la ribera."
    elif l24 >= 40:
        lluvia = "El suelo saturado frena el drenaje. Las zonas bajas dependen del bombeo."
    else:
        lluvia = "La tendencia depende sobre todo del agua que baja desde el norte."
    partes = []
    for col, nom in [("vallemi", "Vallemí"), ("isla_margarita", "Isla Margarita"), ("rosario", "Rosario"), ("asuncion", "Asunción")]:
        s = df_hist[col].dropna() if col in df_hist.columns else pd.Series(dtype=float)
        if len(s) >= 2:
            partes.append(f"{nom} {nf(s.iloc[-1])} m {variacion_html((float(s.iloc[-1]) - float(s.iloc[-2])) * 100)}")
    ult = df_proj.iloc[-1]
    items = []
    if nivel_hoy >= COTA_CORONAMIENTO_MURO:
        items.append("<b>Muro.</b> El agua supera la altura de la defensa, por lo que el avance hacia los barrios bajos puede ser rápido e irregular.")
    items += [
        f"<b>Lluvia.</b> {nf(l24, 1)} mm en el último día, con un máximo de {nf(m1, 1)} mm en una hora. {lluvia}",
        f"<b>Cuenca.</b> {'; '.join(partes) or 'Sin datos recientes'}.",
        f"<b>Incertidumbre.</b> Para el {fecha_corta(ult['fecha_objetivo'])} el rango probable va de {nf(ult['escenario_conservador_p10_m'])} a {nf(ult['escenario_critico_p90_m'])} m. Después de los {motor.DIAS_CONFIABLES} días tomalo solo como tendencia.",
    ]
    acciones = [a for a in (noticias_pkg.get("acciones") or []) if a.get("prioridad") == "Alta"][:2]
    if nivel_hoy >= motor.UMBRAL_DESASTRE and TIENE_NOTICIAS:
        # Con el río en nivel de desastre las recomendaciones no dependen de los titulares.
        acciones = [{"categoria": r[0], "accion": r[4]} for r in mod_noticias.REGLAS_ACCION if r[1] == "Alta"]
    li_acc = "".join(f"<li><b>{esc(a['categoria'])}.</b> {esc(a['accion'])}</li>" for a in acciones) or "<li>Sin alertas nuevas en las noticias locales.</li>"
    st.html(f"""<section class="situacion"><div><h3>Situación</h3><ul class="lista">{''.join(f'<li>{i}</li>' for i in items)}</ul></div>
<div><h3>Recomendaciones</h3><ul class="lista">{li_acc}<li>Ante cualquier diferencia, valen los avisos del COE y de la DMH.</li></ul></div></section>""")


def renderizar_riesgo(f_hoy, t):
    """Riesgo de que el río vuelva a subir. Solo se muestra si corresponde al último parte."""
    if not motor.ARCHIVO_RIESGO.exists():
        return
    r = json.loads(motor.ARCHIVO_RIESGO.read_text(encoding="utf-8"))
    if not r.get("aplica") or r.get("fecha") != str(f_hoy.date()):
        return
    titulo("Riesgo de que vuelva a subir", "Probabilidad de que el río suba por encima del nivel del último parte, según el modelo y los escenarios de lluvia.")
    colores = {"Bajo": t["success"], "Medio": t["warning"], "Alto": t["danger"]}
    celdas = [(f"{x['cm']} cm o más en {x['dias']} días", f'<span style="color:{colores[x["nivel"]]}">{x["nivel"]}</span>', f"{motor.texto_probabilidad(x['probabilidad'])} de probabilidad") for x in r["riesgos"].values()]
    activas = sum(x["activa"] for x in r["senales"])
    celdas.append(("Señales de alerta", f"{activas} de {len(r['senales'])}", "Se revisan con cada parte"))
    st.html('<dl class="indicadores">' + "".join(f'<div><dt>{a}</dt><dd class="v" style="margin-left:0">{b}</dd><dd class="n" style="margin-left:0">{c}</dd></div>' for a, b, c in celdas) + "</dl>")

    li_s = "".join(f'<li><b>{esc(x["nombre"])}.</b> <b style="color:{t["danger"] if x["activa"] else t["success"]}">{"Activa" if x["activa"] else "Inactiva"}</b><span class="meta">{esc(x["detalle"])}</span></li>' for x in r["senales"])
    li_l = "".join(f'<li><b>En {x["dias"]} días.</b> Con poca lluvia, {nf(x["poca_m"])} m. Con mucha, {nf(x["mucha_m"])} m.</li>' for x in r.get("segun_lluvia", []))
    if q := r.get("lluvia_10d_mm"):
        li_l += f'<li><b>Lluvia en 10 días.</b> Lo más probable son {nf(q["p50"], 0)} mm en la cuenca cercana; en 1 de cada 10 escenarios, más de {nf(q["p90"], 0)} mm.</li>'
    st.html(f"""<section class="situacion"><div><h3>Señales de alerta</h3><ul class="lista">{li_s}</ul></div>
<div><h3>Según cuánto llueva</h3><ul class="lista">{li_l or '<li>Hoy no se pudieron consultar los escenarios de lluvia.</li>'}</ul></div></section>""")
    v = r["riesgos"]["20cm_15d"]
    st.html(f'<p class="bajada">Probado en crecidas pasadas con el río sin subir: detectó {v["detectados"]} de {v["repuntes"]} repuntes de 20 cm a 15 días, y {v["avisos"] - v["detectados"]} de sus {v["avisos"]} avisos fueron falsas alarmas. La crecida de diciembre de 2026 superó todos los registros anteriores, así que un riesgo bajo no significa que no pueda pasar.</p>')


def construir_sparkline_svg(valores: list, color: str) -> str:
    if len(valores) < 2:
        return ""
    vmin, vmax = min(valores), max(valores)
    span = max(0.08, vmax - vmin)
    pts = " ".join(f"{(i/(len(valores)-1))*108+2:.1f},{27-((v-vmin)/span)*22:.1f}" for i, v in enumerate(valores))
    return f'<svg width="112" height="30" viewBox="0 0 112 30" aria-hidden="true"><polyline fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" points="{pts}"/></svg>'


def construir_grafico_proyeccion(df_hist, df_proj, t, dias_historia, nivel_hoy) -> go.Figure:
    s = df_hist["concepcion"].dropna().tail(dias_historia)
    f_hoy = s.index[-1]
    f_proj = pd.to_datetime(df_proj["fecha_objetivo"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=pd.concat([f_proj, f_proj[::-1]]),
        y=pd.concat([df_proj["escenario_critico_p90_m"], df_proj["escenario_conservador_p10_m"][::-1]]),
        fill="toself", fillcolor=t["proj_fill"], line=dict(width=0), hoverinfo="skip", name="Rango probable",
    ))
    fig.add_trace(go.Scatter(
        x=s.index, y=s.values, mode="lines", name="Medido (DMH)", line=dict(color=t["accent"], width=2.5),
        hovertemplate="%{y:.2f} m<extra>Medido</extra>",
    ))
    corte = motor.DIAS_CONFIABLES
    x, y = [f_hoy, *f_proj], [nivel_hoy, *df_proj["nivel_estimado_m"]]
    rango = [[nivel_hoy, nivel_hoy], *df_proj[["escenario_conservador_p10_m", "escenario_critico_p90_m"]].values.tolist()]
    for nom, a, b, trazo in (("Pronóstico", 0, corte + 1, "6px,4px"), ("Tendencia incierta", corte, len(x), "2px,5px")):
        fig.add_trace(go.Scatter(
            x=x[a:b], y=y[a:b], mode="lines", name=nom, line=dict(color=t["proj"], width=2.5, dash=trazo), customdata=rango[a:b],
            hovertemplate="%{y:.2f} m (rango %{customdata[0]:.2f} a %{customdata[1]:.2f})<extra>" + nom + "</extra>",
        ))
    if len(x) > corte + 1:
        fig.add_vline(x=x[corte], line_width=1, line_color=t["soft"], line_dash="2px,3px", opacity=0.7)
    fig.add_trace(go.Scatter(x=[f_hoy], y=[nivel_hoy], mode="markers", showlegend=False, hoverinfo="skip",
                             marker=dict(size=11, color=t["accent"], line=dict(width=2, color=t["bg"]))))
    for val, txt, color in (
        (motor.UMBRAL_DESASTRE, "Desastre", t["soft"]), (motor.UMBRAL_BARRERA_8M, "Barrera", t["soft"]),
        (motor.RECORD_HISTORICO_1992, "Récord", t["soft"]), (COTA_CORONAMIENTO_MURO, "Muro", t["danger"]),
    ):
        fig.add_hline(y=val, line_width=1.6 if txt == "Muro" else 1, line_color=color, opacity=0.9 if txt == "Muro" else 0.55)
        fig.add_annotation(x=1.005, xref="paper", y=val, yshift={"Muro": 4, "Récord": -4}.get(txt, 0), text=f"{txt} {nf(val)}", showarrow=False, xanchor="left", font=dict(size=12.5, color=color))
    idx = df_proj["nivel_estimado_m"].idxmax()
    if idx != df_proj.index[0]:
        fig.add_annotation(x=pd.to_datetime(df_proj.loc[idx, "fecha_objetivo"]), y=float(df_proj.loc[idx, "nivel_estimado_m"]),
                           text=f"<b>{nf(df_proj.loc[idx, 'nivel_estimado_m'])}</b>", showarrow=False, yshift=14, font=dict(color=t["text"], size=14))
    fig.add_annotation(x=f_hoy, y=nivel_hoy, text=f"<b>Hoy {nf(nivel_hoy)}</b>", showarrow=False, yshift=18, xshift=-14, xanchor="right", font=dict(color=t["text"], size=14))
    estilo_figura(fig, t, 430, hovermode="x unified", margin=dict(l=36, r=96, t=40, b=32))
    fig.update_xaxes(tickformat="%d/%m", hoverformat="%d/%m/%Y", nticks=6, tickangle=0, tickfont=dict(size=13))
    fig.update_yaxes(ticksuffix=" m", showgrid=False, ticks="outside", tickcolor=t["line"])
    return fig


SECTORES = [
    ("San José Olero", "Norte (Detrás del muro)", -23.3949, -57.4561, 7.45, True, "Crecida Río Paraguay + Filtración muro", "Extremo noroeste; zona de olerías afectada por el avance del río y lluvias."),
    ("Barrio Inmaculada", "Norte", -23.3952, -57.4494, 7.60, True, "Arroyo Calaverita + Crecida Río", "Sector norte afectado por repunte del río y Arroyo Calaverita."),
    ("Sector Calaverita (San Roque)", "Norte", -23.3918, -57.4435, 7.55, True, "Desborde Arroyo Calaverita + Lluvia", "Cauce represado por el nivel alto del río Paraguay."),
    ("Barrio Redención", "Extremo Norte", -23.3885, -57.4410, 7.70, True, "Arroyo Calaverita + Lluvia intensa", "Comunidad norte afectada por desborde y saturación."),
    ("Terminal / Acceso Ruta PY22", "Norte (Acceso vial)", -23.3965, -57.4255, 8.85, False, "Movilidad / Conectividad Norte", "Punto clave de referencia para ingreso y egreso hacia el norte."),
    ("Barrio Itacurubí", "Noreste", -23.3955, -57.4310, 8.15, True, "Lluvias + Cañadas locales", "Sectores bajos cercanos a cañadas internas."),
    ("Campus FCEA - UNC", "Noreste Alto", -23.3895, -57.4195, 10.20, False, "Cota alta (Sin afectación fluvial)", "Zona elevada fuera de crecidas históricas."),
    ("Isla Chaco'i / Isla Bonita", "Oeste (Insular)", -23.4045, -57.4585, 6.20, False, "Crecida directa Río Paraguay", "Zona insular frente al puerto; evacuación fluvial."),
    ("Puerto Antiguo / Muelle", "Centro-Oeste (Ribera)", -23.4055, -57.4470, 7.20, False, "Crecida Río + Socavación", "Muelle histórico con peligro de derrumbe."),
    ("Paseo Costero / Costanera", "Centro-Oeste (Ribera)", -23.4090, -57.4472, 7.10, False, "Línea de ribera / Defensa", "Referencia visual directa del avance del río sobre el borde urbano."),
    ("Centro Urbano / Catedral", "Centro Alto", -23.4035, -57.4355, 9.60, False, "Cota alta (Sin afectación fluvial)", "Casco urbano elevado; zona segura."),
    ("Estación de Bombeo (A. Guasu)", "Sur-Oeste (Operativo)", -23.4125, -57.4458, 6.80, True, "Infraestructura crítica de drenaje", "Punto clave para monitorear el desagote del sector sur."),
    ("Barrio San Antonio / A. Guasu", "Sur-Oeste", -23.4135, -57.4445, 6.90, True, "Arroyo Guasu + Río (Efecto tapón)", "Río alto bloquea salida del Arroyo Guasu; depende de bombeo."),
    ("Zanja León / Barrio Fátima", "Sur-Centro", -23.4150, -57.4350, 7.80, True, "Canal Zanja León + Lluvia urbana", "Corredor de drenaje pluvial crítico ante tormentas."),
    ("Puente Nanawa / Ruta PY05", "Extremo Sur", -23.4557, -57.4458, 8.50, False, "Crecida Río en valle", "Terraplén vial de acceso al puente."),
]


def renderizar_mapa_concepcion(df_hist, meta, nivel_evaluado, t):
    _, lluvia_48h, _, _ = obtener_lluvia_efectiva(df_hist, meta)
    ajuste = min(0.85, max(0.0, (lluvia_48h - 40.0) / 140.0))
    geojson_sat = cargar_geojson_satelital()
    c1, c2 = st.columns([2.4, 1], vertical_alignment="center")
    mostrar_sat = False
    with c1:
        if geojson_sat and geojson_sat.get("features"):
            periodo = re.sub(r"\d{4}-(\d\d)-(\d\d)", r"\2/\1", str(geojson_sat.get("metadata", {}).get("periodo_evento", "reciente")))
            mostrar_sat = st.toggle(f"Agua vista por satélite ({periodo})", value=True, key="ctrl_capa_agua")
    with c2:
        vista = selector("Fondo del mapa", ["Calles", "Satélite"], "Calles", "ctrl_fondo_mapa", label_visibility="collapsed")

    estados = {"Bajo la cota del río": "#C81E2E", "Cerca del límite": "#B4540A", "Por encima": "#1B7446"}
    filas = []
    for i, (nom, zona, lat, lon, cota, interno, causa, _) in enumerate(SECTORES, 1):
        margen = (cota - (ajuste if interno else 0.0) - nivel_evaluado) * 100
        if margen <= 0:
            causa = causa.replace(" (Sin afectación fluvial)", "")
            est, det = "Bajo la cota del río", f"{abs(margen):.0f} cm por debajo del nivel del río"
        elif margen <= 45:
            est, det = "Cerca del límite", f"A {margen:.0f} cm del límite"
        else:
            est, det = "Por encima", f"{margen:.0f} cm por encima del nivel del río"
        filas.append(dict(n=i, nom=nom, zona=zona, lat=lat, lon=lon, est=est, det=det, causa=causa))
    df_m = pd.DataFrame(filas)

    nuevo = hasattr(go, "Scattermap") and hasattr(go, "Choroplethmap")
    choro, scat = (go.Choroplethmap, go.Scattermap) if nuevo else (go.Choroplethmapbox, go.Scattermapbox)
    fig = go.Figure()
    if mostrar_sat:
        ids = [f["id"] for f in geojson_sat["features"]]
        fig.add_trace(choro(geojson=geojson_sat, locations=ids, z=[1] * len(ids), zmin=0, zmax=1, showscale=False,
                            colorscale=[[0, "rgba(31,127,176,.55)"], [1, "rgba(31,127,176,.55)"]], marker_line_width=0, hoverinfo="skip"))
    for est, color in estados.items():
        g = df_m[df_m["est"] == est]
        if g.empty:
            continue
        fig.add_trace(scat(lat=g["lat"], lon=g["lon"], mode="markers", below="", marker=dict(size=27, color="#FFFFFF"), hoverinfo="skip"))
        fig.add_trace(scat(
            lat=g["lat"], lon=g["lon"], mode="markers+text", below="", marker=dict(size=23, color=color, allowoverlap=True),
            text=g["n"].astype(str), textposition="middle center", textfont=dict(size=11, color="#FFFFFF"),
            customdata=g[["nom", "det", "causa"]].values, hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}<br>%{customdata[2]}<extra></extra>",
        ))
    centro = dict(lat=-23.404, lon=-57.441)
    if vista == "Satélite":
        geo = dict(style="white-bg", center=centro, zoom=13.2, layers=[{
            "below": "traces", "sourcetype": "raster", "sourceattribution": "Esri World Imagery",
            "source": ["https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"]}])
    else:
        geo = dict(style=t["map_style"], center=centro, zoom=13.2)
    estilo_figura(fig, t, 500, margin=dict(l=0, r=0, t=0, b=0), showlegend=False, dragmode="pan", **{"map" if nuevo else "mapbox": geo})

    cuenta = df_m["est"].value_counts()
    clave = "".join(f'<span><i style="background:{c}"></i>{e} ({int(cuenta.get(e, 0))})</span>' for e, c in estados.items())
    if mostrar_sat:
        clave += '<span><i style="background:#1F7FB0;border-radius:2px"></i>Agua detectada por satélite</span>'
    st.html(f'<div class="clave">{clave}</div>')
    cm, cl = st.columns([1.9, 1])
    with cm:
        mostrar_figura(fig, "fig_mapa", mapa=True)
    with cl:
        st.html('<ul class="lista sectores">' + "".join(
            f'<li><span class="nro" style="background:{estados[f["est"]]}">{f["n"]}</span><div><b>{esc(f["nom"])}</b><span class="meta">{f["det"]}</span><span class="meta">{esc(f["causa"])}</span></div></li>'
            for f in filas) + "</ul>")
    st.html('<p class="bajada">Estimación a partir de una cota de referencia por sector. No confirma que haya agua en el lugar: el muro, el bombeo y la distancia al río cambian la situación real. Mové el mapa para ver los puntos que quedan fuera del encuadre.</p>')


def renderizar_modulo_clima(clima, t, meta, nivel_hoy):
    c1, c2 = st.columns([4, 1], vertical_alignment="bottom")
    with c1:
        titulo("Clima en Concepción", f"Open-Meteo, consultado {clima.get('_consultado_py', 'recién')}")
    with c2:
        if st.button("Actualizar clima", width="stretch"):
            cargar_clima_concepcion_vivo.clear()
            st.rerun(scope="fragment")
    if "_error" in clima:
        st.warning("No se pudo consultar Open-Meteo. Probá de nuevo en unos minutos.")
        return
    cur, hrly, dly = clima.get("current", {}), clima.get("hourly", {}), clima.get("daily", {})
    df_h = pd.DataFrame({"hora": pd.to_datetime(hrly.get("time", [])), "lluvia": hrly.get("precipitation", []), "prob": hrly.get("precipitation_probability", [])})
    ahora = datetime.now(ZONA_PY).replace(tzinfo=None)
    df_h = df_h[df_h["hora"] >= ahora - pd.Timedelta(hours=1)].head(48)
    d1 = df_h.head(24)
    l24, m1, m3, pmax = (float(d1["lluvia"].sum()), float(d1["lluvia"].max()), float(d1["lluvia"].rolling(3, min_periods=1).sum().max()), float(d1["prob"].max())) if not d1.empty else (0.0,) * 4
    rf = calcular_riesgo_pluvial_seguro(l24, m1, m3, nivel_hoy)
    dmh = meta.get("dmh_lluvia_auto_conc_mm")
    celdas = [
        ("Ahora", f"{nf(cur.get('temperature_2m', 0), 1)} °C", f"{WMO_DESC.get(int(cur.get('weather_code', 0)), 'Variable')}, humedad {cur.get('relative_humidity_2m', 0):.0f} %"),
        ("Lluvia prevista en 24 h", f"{nf(l24, 1)} mm", f"Hasta {nf(m1, 1)} mm en una hora, probabilidad {pmax:.0f} %"),
        ("Viento", f"{cur.get('wind_speed_10m', 0):.0f} km/h {direccion_viento_txt(cur.get('wind_direction_10m', 0))}", f"Presión {cur.get('surface_pressure', 0):.0f} hPa"),
        ("Riesgo de anegamiento en 24 h", rf["nivel"], f"{rf['score']} de 100" + (f". DMH midió {nf(dmh, 1)} mm hoy" if dmh is not None else "")),
    ]
    st.html('<dl class="indicadores">' + "".join(f'<div><dt>{a}</dt><dd class="v" style="margin-left:0">{b}</dd><dd class="n" style="margin-left:0">{c}</dd></div>' for a, b, c in celdas) + "</dl>")
    if not df_h.empty:
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.62, 0.38], vertical_spacing=0.16,
                            subplot_titles=("Lluvia por hora (mm)", "Probabilidad de lluvia (%)"))
        fig.add_trace(go.Bar(x=df_h["hora"], y=df_h["lluvia"], marker_color=t["accent"], hovertemplate="%{y:.1f} mm<extra>Lluvia</extra>"), row=1, col=1)
        fig.add_trace(go.Scatter(x=df_h["hora"], y=df_h["prob"], mode="lines", line=dict(color=t["accent"], width=2), hovertemplate="%{y:.0f} %<extra>Probabilidad</extra>"), row=2, col=1)
        estilo_figura(fig, t, 380, showlegend=False, hovermode="x unified", bargap=0.25, margin=dict(l=36, r=8, t=34, b=30))
        fig.update_annotations(x=0, xanchor="left", font=dict(size=15, color=t["text"], family=FUENTE))
        fig.update_xaxes(tickformat="%d/%m %Hh", nticks=8)
        fig.update_yaxes(range=[0, 105], dtick=50, row=2, col=1)
        fig.update_yaxes(rangemode="tozero", range=[0, max(2.0, float(df_h["lluvia"].max()) * 1.1)], row=1, col=1)
        mostrar_figura(fig, "fig_lluvia")
    if dly.get("time"):
        dias = ["Lun", "Mar", "Mié", "Jue", "Vie", "Sáb", "Dom"]
        celdas = []
        for f, cod, mn, mx, ll, pr in zip(dly["time"], dly["weather_code"], dly["temperature_2m_min"], dly["temperature_2m_max"], dly["precipitation_sum"], dly["precipitation_probability_max"]):
            d = pd.to_datetime(f)
            celdas.append(f'<div><strong>{dias[d.weekday()]} {d.strftime("%d/%m")}</strong><div class="c">{WMO_DESC.get(int(cod or 0), "Variable")}</div><div class="t">{nf(mn, 0)}° / {nf(mx, 0)}°</div><div class="l">{nf(ll, 1)} mm, {nf(pr, 0)} %</div></div>')
        st.html(f'<div class="dias">{"".join(celdas)}</div>')


def renderizar_cuenca(df_hist, meta, t):
    titulo("De norte a sur", "Lo que pasa aguas arriba llega a Concepción días después. Aguas abajo, un nivel alto frena el desagote.")
    filas, foco = [], -1
    for col in ["ladario", "bahia_negra", "fuerte_olimpo", "puerto_murtinho", "isla_margarita", "vallemi", "concepcion", "rio_ypane", "rosario", "asuncion", "paso_de_patria"]:
        s = df_hist[col].dropna() if col in df_hist.columns else pd.Series(dtype=float)
        if s.empty:
            continue
        if col == "concepcion":
            foco = len(filas)
        nom, sub = motor.INFO_ESTACIONES.get(col, (col, ""))
        de = (float(s.iloc[-1]) - float(s.iloc[-2])) * 100 if len(s) >= 2 else 0.0
        filas.append([f"{esc(nom)}<small>{esc(sub.replace(' · ', ', '))}</small>", f"{nf(s.iloc[-1])} m", variacion_html(de),
                      construir_sparkline_svg(s.tail(14).tolist(), t["accent"]), meta.get("dmh_fechas_por_estacion", {}).get(col, "")[:5]])
    html_con_svg(tabla_html([("Estación", ""), ("Nivel", "num"), ("En 24 h", "num"), ("Últimos 14 días", "opcional"), ("Parte", "num opcional")], filas, foco))

    ops = [c for c in ["vallemi", "isla_margarita", "puerto_murtinho", "fuerte_olimpo", "bahia_negra", "ladario", "rosario", "asuncion", "paso_de_patria"] if c in df_hist.columns and df_hist[c].notna().any()]
    if not ops:
        return
    c1, c2 = st.columns([2.4, 1], vertical_alignment="bottom")
    with c1:
        titulo("Comparar con Concepción", "Últimos 90 días. Cada regla tiene su propio cero: compará la forma de las curvas, no la altura.")
    with c2:
        otra = st.selectbox("Estación", ops, format_func=lambda c: motor.INFO_ESTACIONES.get(c, (c,))[0])
    fig = go.Figure()
    for col, color in (("concepcion", t["accent"]), (otra, t["proj"])):
        s = df_hist[col].dropna().tail(90)
        fig.add_trace(go.Scatter(x=s.index, y=s.values, mode="lines", name=motor.INFO_ESTACIONES.get(col, (col,))[0], line=dict(color=color, width=2.5), hovertemplate="%{y:.2f} m"))
    estilo_figura(fig, t, 360, hovermode="x unified")
    fig.update_xaxes(tickformat="%d/%m", hoverformat="%d/%m/%Y", nticks=8)
    fig.update_yaxes(ticksuffix=" m")
    mostrar_figura(fig, "fig_cuenca")


def renderizar_tabla_proyeccion(df_proj, f_hoy):
    titulo("Pronóstico día por día", "El punto es el valor del escenario elegido, la barra es el rango probable (P10 a P90) y la línea roja es el muro.")
    lo = min(float(df_proj["escenario_conservador_p10_m"].min()), COTA_CORONAMIENTO_MURO) - 0.2
    hi = max(float(df_proj["escenario_critico_p90_m"].max()), COTA_CORONAMIENTO_MURO) + 0.2
    pos = lambda v: (float(v) - lo) / (hi - lo) * 100
    filas = []
    for _, r in df_proj.iterrows():
        a, b, m = r["escenario_conservador_p10_m"], r["escenario_critico_p90_m"], r["nivel_estimado_m"]
        barra = f'<div class="rango"><i style="left:{pos(a):.1f}%;width:{pos(b) - pos(a):.1f}%"></i><u style="left:{pos(COTA_CORONAMIENTO_MURO):.1f}%"></u><b style="left:{pos(m):.1f}%"></b></div>'
        incierto = "<small>Tendencia incierta</small>" if r["horizonte_dias"] > motor.DIAS_CONFIABLES else ""
        filas.append([pd.to_datetime(r["fecha_objetivo"]).strftime("%d/%m/%Y") + incierto, f"+{r['horizonte_dias']}", f"<b>{nf(m)} m</b>", barra, nf(a), nf(b), f"±{nf(r['mae_cm'], 0)} cm"])
    st.html(tabla_html([("Fecha", ""), ("Días", "num opcional"), ("Nivel", "num"), ("Rango probable", "opcional"), ("P10", "num"), ("P90", "num"), ("Error histórico", "num opcional")], filas))
    tv = df_proj[["fecha_objetivo", "horizonte_dias", "nivel_estimado_m", "escenario_conservador_p10_m", "escenario_critico_p90_m", "mae_cm", "skill_score_pct"]].copy()
    tv.columns = ["Fecha", "Días", "Estimado (m)", "Conservador P10 (m)", "Crítico P90 (m)", "Margen MAE (cm)", "Mejora vs Base (%)"]
    st.download_button("Descargar pronóstico en CSV", tv.to_csv(index=False).encode("utf-8"), f"proyeccion_concepcion_{f_hoy.strftime('%Y%m%d')}.csv", "text/csv")


TRAMOS = {"corto_1_3d": "1 a 3 días", "medio_4_8d": "4 a 8 días", "largo_9_15d": "9 a 15 días"}


def nombre_variable(v: str) -> str:
    """Traduce nombres técnicos (vallemi_diff_3d) a texto legible."""
    est = {k: n[0].split(" (")[0] for k, n in motor.INFO_ESTACIONES.items()} | {"conc": "Concepción"}
    for clave in sorted(est, key=len, reverse=True):
        if m := re.fullmatch(rf"{clave}_diff_(\d+)d", v):
            return f"{est[clave]}: cambio en {m[1]} d"
        if v == f"gradiente_{clave}_conc":
            return f"Desnivel {est[clave]}-Concepción"
    return {
        "api_saturacion_suelo": "Saturación del suelo", "lluvia_cuenca_futura_h": "Lluvia prevista, hasta 5 d",
        "lluvia_cuenca_pasada_7d": "Lluvia en la cuenca, 7 d", "lluvia_cuenca_pasada_30d": "Lluvia en la cuenca, 30 d",
        "nivel_conc": "Concepción: nivel actual", "sin_anio": "Época del año", "cos_anio": "Época del año (2)",
    }.get(v, v.replace("_", " ").capitalize())


def barras_horizontales(nombres, valores, t, alto) -> go.Figure:
    fig = go.Figure(go.Bar(x=valores, y=nombres, orientation="h", marker=dict(color=t["accent"], cornerradius=4), text=[f"{nf(v, 0)} %" for v in valores],
                           textposition="outside", cliponaxis=False, textfont=dict(color=t["text"]), hovertemplate="%{y}: %{x:.1f} %<extra></extra>"))
    estilo_figura(fig, t, alto, bargap=0.4, margin=dict(l=8, r=44, t=8, b=8))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(autorange="reversed", automargin=True, showgrid=False, tickfont=dict(color=t["text"], size=14), ticksuffix="  ")
    return fig


def renderizar_pronosticado_y_real(df_aud, t):
    titulo("Pronosticado y real", "Lo que se había pronosticado para cada fecha contra lo que midió la DMH. Se actualiza con cada parte nuevo.")
    if df_aud.empty:
        st.info("Todavía no hay pronósticos vencidos para comparar.")
        return
    df = df_aud.assign(fecha=pd.to_datetime(df_aud["fecha_objetivo"]), emision=pd.to_datetime(df_aud["fecha_emision"]))
    plazos = [h for h in (1, 3, 5, 7, 10, 15) if (df["horizonte_dias"] == h).any()]
    sel = selector("Pronóstico hecho", ["ultimo", *plazos], "ultimo", "ctrl_anticipacion",
                   format_func=lambda h: "El más reciente" if h == "ultimo" else f"{h} día{'s' if h > 1 else ''} antes")
    if sel != "ultimo":
        df = df[df["horizonte_dias"] == sel]
    # Si dos versiones del modelo pronosticaron el mismo día, queda la última en guardarse.
    df = df.sort_values(["fecha", "emision"], kind="stable").drop_duplicates("fecha", keep="last")
    dentro = df["nivel_real_m"].between(df["escenario_conservador_p10_m"], df["escenario_critico_p90_m"])

    err, peor = df["error_cm"], df.loc[df["error_cm"].abs().idxmax()]
    celdas = [
        ("Fechas comparadas", f"{len(df)}", f"Del {fecha_corta(df['fecha'].iloc[0])} al {fecha_corta(df['fecha'].iloc[-1])}"),
        ("Diferencia media", f"{nf(err.abs().mean(), 0)} cm", "Sin importar si fue de más o de menos"),
        ("Mayor diferencia", f"{nf(peor['error_cm'], 0, True)} cm", f"El {fecha_corta(peor['fecha'])}"),
        ("Dentro del rango probable", f"{int(dentro.sum())} de {len(df)}", "Lo esperable es 8 de cada 10"),
    ]
    st.html('<dl class="indicadores">' + "".join(f'<div><dt>{a}</dt><dd class="v" style="margin-left:0">{b}</dd><dd class="n" style="margin-left:0">{c}</dd></div>' for a, b, c in celdas) + "</dl>")

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.62, 0.38], vertical_spacing=0.14, subplot_titles=("Nivel (m)", "Diferencia (cm)"))
    info = [[e.strftime("%d/%m"), h] for e, h in zip(df["emision"], df["horizonte_dias"])]
    fig.add_trace(go.Scatter(x=df["fecha"], y=df["nivel_real_m"], mode="lines+markers", name="Medido (DMH)", line=dict(color=t["accent"], width=2.5), marker=dict(size=8),
                             hovertemplate="%{y:.2f} m<extra>Medido</extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(x=df["fecha"], y=df["nivel_estimado_m"], mode="lines+markers", name="Pronosticado", line=dict(color=t["proj"], width=2.5, dash="6px,4px"), marker=dict(size=8, symbol="diamond"),
                             customdata=info, hovertemplate="%{y:.2f} m (hecho el %{customdata[0]}, %{customdata[1]} d antes)<extra>Pronosticado</extra>"), row=1, col=1)
    fig.add_trace(go.Bar(x=df["fecha"], y=err, marker=dict(color=t["proj"], cornerradius=4), showlegend=False, hovertemplate="%{y:+.0f} cm<extra>Diferencia</extra>"), row=2, col=1)
    estilo_figura(fig, t, 460, hovermode="x unified", bargap=0.45, margin=dict(l=48, r=12, t=72, b=32), legend=dict(orientation="h", yanchor="bottom", y=1.09, xanchor="left", x=0, font=dict(color=t["text"])))
    fig.update_annotations(x=0, xanchor="left", font=dict(size=15, color=t["text"], family=FUENTE))
    fig.update_xaxes(tickformat="%d/%m", hoverformat="%d/%m/%Y", nticks=8, tickangle=0)
    fig.add_hline(y=0, line_width=1, line_color=t["soft"], row=2, col=1)
    mostrar_figura(fig, "fig_real")

    version = lambda m: "Actual" if m == motor.NOMBRE_MODELO else "Anterior"
    filas = [[r.fecha.strftime("%d/%m/%Y"), f"{r.emision.strftime('%d/%m')}<small>{r.horizonte_dias} día{'s' if r.horizonte_dias > 1 else ''} antes</small>", f"{nf(r.nivel_estimado_m)} m", f"{nf(r.nivel_real_m)} m",
              f"<b>{nf(r.error_cm, 0, True)} cm</b>", "Sí" if d else "No", version(r.modelo_usado)] for r, d in zip(df.itertuples(), dentro)][::-1]
    st.html(tabla_html([("Fecha", ""), ("Hecho el", "opcional"), ("Pronóstico", "num"), ("Real", "num"), ("Diferencia", "num"), ("Dentro del rango", "opcional"), ("Modelo", "opcional")], filas))
    st.html('<p class="bajada">Con signo menos, el río estuvo más alto de lo pronosticado. Si el bot no emitió un día, se compara el último pronóstico que había.</p>')
    csv = df_aud[["fecha_objetivo", "fecha_emision", "horizonte_dias", "nivel_estimado_m", "nivel_real_m", "error_cm", "modelo_usado"]]
    st.download_button("Descargar todas las comparaciones en CSV", csv.to_csv(index=False).encode("utf-8"), "pronosticado_y_real.csv", "text/csv")


def renderizar_precision(df_aud, validacion, t):
    renderizar_pronosticado_y_real(df_aud, t)
    titulo("Error según los días de anticipación", "Diferencia promedio de todos los pronósticos. Por debajo de cero, el río estuvo más alto de lo previsto.")
    if not df_aud.empty and "modelo_usado" in df_aud.columns:
        vigente = df_aud[df_aud["modelo_usado"] == motor.NOMBRE_MODELO]
        if len(vigente) >= 5:
            df_aud = vigente
        else:
            df_aud = df_aud[df_aud["modelo_usado"] != motor.NOMBRE_MODELO]
            st.html('<p class="bajada">Estos casos son del modelo anterior. El actual empezó el 27/12/2026 y aparecerá acá cuando venzan sus primeros pronósticos.</p>')
    if not df_aud.empty and "error_cm" in df_aud.columns:
        g = df_aud.groupby("horizonte_dias").agg(n=("error_cm", "count"), sesgo=("error_cm", "mean"), mae=("error_abs_cm", "mean")).reset_index()
        c1, c2 = st.columns([1.5, 1])
        with c1:
            fig = go.Figure(go.Bar(x=g["horizonte_dias"], y=g["sesgo"], marker=dict(color=t["accent"], cornerradius=4), customdata=g[["n"]].values,
                                   hovertemplate="A %{x} días: %{y:.1f} cm (%{customdata[0]} casos)<extra></extra>"))
            fig.add_hline(y=0, line_width=1, line_color=t["soft"])
            estilo_figura(fig, t, 420, bargap=0.35, margin=dict(l=44, r=8, t=16, b=46))
            fig.update_xaxes(title_text="Días de anticipación", dtick=1)
            fig.update_yaxes(ticksuffix=" cm")
            mostrar_figura(fig, "fig_sesgo")
        with c2:
            st.html(tabla_html([("Días", "num"), ("Casos", "num"), ("Error medio", "num"), ("Sesgo", "num")],
                               [[int(r.horizonte_dias), int(r.n), f"{nf(r.mae, 0)} cm", f"{nf(r.sesgo, 0, True)} cm"] for r in g.itertuples()]))
    else:
        st.info("Todavía no hay pronósticos vencidos para comparar.")

    ruta_imp = motor.BASE_DIR / "importancia_variables.json"
    if ruta_imp.exists():
        imp = json.loads(ruta_imp.read_text(encoding="utf-8"))
        titulo("Qué pesa en el pronóstico")
        tramo = selector("Plazo", list(imp), list(imp)[0], "ctrl_imp_tramo", format_func=lambda k: TRAMOS.get(k, k))
        c1, c2 = st.columns(2)
        with c1:
            st.html('<p class="rotulo">Por factor</p>')
            cat = sorted(imp[tramo]["por_categoria"].items(), key=lambda x: -x[1])
            mostrar_figura(barras_horizontales([k for k, _ in cat], [v for _, v in cat], t, 240), "fig_cat")
        with c2:
            st.html('<p class="rotulo">Las 10 variables principales</p>')
            top = imp[tramo]["top_variables"]
            mostrar_figura(barras_horizontales([nombre_variable(v["variable"]) for v in top], [v["peso_pct"] for v in top], t, 380), "fig_top")

    plazos = validacion.get("plazos", {})
    if plazos:
        titulo("Prueba con crecidas pasadas", f"Error medio en centímetros con el río a {nf(motor.UMBRAL_ALERTA)} m o más. Cada una de las {len(validacion['crecidas'])} crecidas se pronosticó sin que el modelo la hubiera visto.")
        val = lambda d, k: nf(d[k], 0) if k in d else "s/d"
        filas = []
        for h in (1, 3, 5, 7, 10, 13, 15):
            p = plazos.get(str(h))
            if p:
                baja, sube = p.get("alto_baja", {}), p.get("alto_sube", {})
                filas.append([f"{h} día{'s' if h > 1 else ''}", f"<b>{val(baja, 'mae')}</b>", val(baja, "mae_sin_cambio"), f"<b>{val(sube, 'mae')}</b>", val(sube, "mae_sin_cambio")])
        st.html(tabla_html([("Plazo", ""), ("Río bajando", "num"), ("Si se repitiera el nivel de hoy", "num opcional"), ("Río subiendo", "num"), ("Si se repitiera el nivel de hoy", "num opcional")], filas))
        st.html('<p class="bajada">En esta prueba se usó la lluvia que realmente cayó, no la prevista: el error real puede ser algo mayor.</p>')


def renderizar_tab_noticias():
    c1, c2 = st.columns([4, 1], vertical_alignment="bottom")
    with c1:
        dias = selector("Período", [2, 4, 7], 4, "ctrl_noticias", format_func=lambda d: f"{d} días")
    with c2:
        if st.button("Buscar ahora", width="stretch"):
            st.session_state["noticias_en_vivo"] = True
            with st.spinner("Consultando los diarios..."):
                cargar_paquete_noticias.clear()
                cargar_paquete_noticias(True)
    paq = cargar_noticias_locales(dias_max=dias)
    li_n = "".join(f'<li><a href="{esc(n.get("link", ""))}" target="_blank" rel="noopener noreferrer">{esc(n.get("titulo", "Sin título"))}</a><span class="meta">{esc(n.get("fuente", ""))}, {esc(n.get("fecha_txt", ""))}</span></li>' for n in paq.get("noticias", []))
    li_a = "".join(f'<li><b>{esc(a["categoria"])}</b><span class="pri {esc(a["prioridad"])}">{esc(a["prioridad"])}</span><br>{esc(a["accion"])}<span class="meta">Por: {esc(a["disparado_por"])} ({esc(a["fuente"])})</span></li>' for a in paq.get("acciones", []))
    st.html(f"""<section class="situacion"><div><h3>Titulares</h3><ul class="lista">{li_n or '<li>No se pudieron cargar titulares. Probá de nuevo en unos minutos.</li>'}</ul></div>
<div><h3>Acciones sugeridas</h3><ul class="lista">{li_a or '<li>Sin alertas nuevas en los titulares.</li>'}</ul></div></section>
<p class="bajada">Actualizado {esc(paq.get('actualizado_py', 's/d'))}. Las acciones se generan por palabras clave: verificá la nota original antes de reenviar.</p>""")


# ==============================================================================
# INICIO DE LA APLICACIÓN
# ==============================================================================
with st.sidebar:
    st.subheader("Administración")
    if st.button("Actualizar datos ahora", width="stretch", type="primary"):
        with st.spinner("Actualizando DMH, clima y modelo. Puede tardar varios minutos."):
            motor.main()
            st.cache_data.clear()
            st.rerun()
    st.divider()
    usar_manual = st.toggle("Usar lectura manual (COE / Puerto)", value=False, key="toggle_coe")
    nivel_manual = st.number_input("Altura reportada (m)", min_value=0.0, max_value=12.0, value=9.05, step=0.01, format="%.2f", disabled=not usar_manual, key="input_coe_m")

col_tit, col_tema = st.columns([4, 1], vertical_alignment="center")
with col_tema:
    nombre_tema = selector("Apariencia", list(TEMAS), "Claro", "ctrl_tema", label_visibility="collapsed")
tema = TEMAS[nombre_tema]
aplicar_estilos_tema(tema)

df_hist, df_proj, df_aud, validacion, meta = cargar_datos_tablero()
noticias_pkg = cargar_noticias_locales(dias_max=4)

s_conc = df_hist["concepcion"].dropna()
f_hoy, n_hoy = s_conc.index[-1], float(s_conc.iloc[-1])
v_hoy = (n_hoy - float(s_conc.iloc[-2])) * 100 if len(s_conc) >= 2 else 0.0
if usar_manual:
    v_hoy, n_hoy = (float(nivel_manual) - n_hoy) * 100, float(nivel_manual)

with col_tit:
    st.html(f'<div class="barra"><h1>Río Paraguay en Concepción</h1><p>Última actualización: {esc(meta.get("ultima_ejecucion_bot", "s/d")).replace(" (PY)", "")}</p></div>')

atraso = (datetime.now(ZONA_PY).date() - f_hoy.date()).days
if atraso >= 2:
    st.html(f'<div class="aviso" role="alert"><b>Datos atrasados.</b> El último parte cargado es del {f_hoy.strftime("%d/%m/%Y")}, hace {atraso} días. El nivel actual puede ser distinto: consultá a la DMH o al COE.</div>')

hueco_portada = st.container()

esc_sel = selector("Escenario", ["Probable", "Favorable (P10)", "Crítico (P90)"], "Probable", "ctrl_escenario")

df_pv = df_proj.copy()
if "P10" in esc_sel:
    df_pv["nivel_estimado_m"] = df_pv["escenario_conservador_p10_m"]
elif "P90" in esc_sel:
    df_pv["nivel_estimado_m"] = df_pv["escenario_critico_p90_m"]
idx_p = df_pv["nivel_estimado_m"].idxmax()
n_pico, f_pico = float(df_pv.loc[idx_p, "nivel_estimado_m"]), df_pv.loc[idx_p, "fecha_objetivo"]

with hueco_portada:
    renderizar_portada(n_hoy, v_hoy, n_pico, f_hoy, usar_manual)
    renderizar_indicadores(df_hist, df_pv, df_aud, meta, n_hoy, n_pico, f_pico)
    titulo("Nivel medido y pronóstico a 15 días")


# Los fragmentos evitan que tocar un control vuelva a procesar toda la página.
@st.fragment
def bloque_grafico():
    dias_ver = st.select_slider("Historial visible", [20, 30, 45, 60, 90, 120], value=45, format_func=lambda d: f"{d} días", key="ctrl_dias_ver")
    mostrar_figura(construir_grafico_proyeccion(df_hist, df_pv, tema, dias_ver, n_hoy), "fig_principal")


bloque_grafico()
if not usar_manual:
    renderizar_riesgo(f_hoy, tema)
renderizar_situacion(df_hist, df_pv, n_hoy, meta, noticias_pkg)
st.write("")


def renderizar_barrios():
    ops = [f"Hoy, {nf(n_hoy)} m"] + [f"{fecha_corta(r['fecha_objetivo'])}, {nf(r['nivel_estimado_m'])} m" for _, r in df_pv.iterrows()]
    sel = st.select_slider("Fecha a simular", ops, value=ops[0])
    nivel = n_hoy if sel == ops[0] else float(df_pv.iloc[ops.index(sel) - 1]["nivel_estimado_m"])
    renderizar_mapa_concepcion(df_hist, meta, nivel, tema)


SECCIONES = {
    "Barrios": renderizar_barrios,
    "Día por día": lambda: renderizar_tabla_proyeccion(df_pv, f_hoy),
    "Cuenca": lambda: renderizar_cuenca(df_hist, meta, tema),
    "Clima": lambda: renderizar_modulo_clima(cargar_clima_concepcion_vivo(), tema, meta, n_hoy),
    "Noticias": renderizar_tab_noticias,
    "Precisión": lambda: renderizar_precision(df_aud, validacion, tema),
}


@st.fragment
def bloque_secciones():
    # Solo se dibuja la sección elegida: antes se armaban las seis en cada cambio.
    seccion = selector("Sección", list(SECCIONES), "Barrios", "ctrl_seccion", label_visibility="collapsed")
    with st.container(key=f"seccion_{list(SECCIONES).index(seccion)}"):
        SECCIONES[seccion]()


bloque_secciones()
