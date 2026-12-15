#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tablero Web Interactivo — Monitor Hidrológico de Concepción
Ejecutar con: streamlit run app_tablero.py
Compatible con despliegue directo en GitHub + Streamlit Community Cloud.
"""

from datetime import datetime
from zoneinfo import ZoneInfo
import json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import streamlit as st

import rio_concepcion_ml as motor

st.set_page_config(
    page_title="Monitor Hidrológico · Concepción",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

ZONA_PY = ZoneInfo("America/Asuncion")
COORD_CONCEPCION = (-23.40, -57.43)

TEMAS = {
    "Claro": {
        "es_oscuro": False,
        "bg_app": "#F8FAFC",
        "bg_card": "#FFFFFF",
        "bg_subtle": "#F1F5F9",
        "bg_input": "#FFFFFF",
        "border": "#E2E8F0",
        "text_main": "#0F172A",
        "text_muted": "#475569",
        "text_soft": "#64748B",
        "shadow": "0 1px 3px rgba(15, 23, 42, 0.06), 0 4px 12px rgba(15, 23, 42, 0.03)",
        "accent": "#2563EB",
        "accent_soft": "rgba(37, 99, 235, 0.10)",
        "proj_color": "#DC2626",
        "proj_fill": "rgba(220, 38, 38, 0.13)",
        "success": "#16A34A",
        "success_soft": "rgba(22, 163, 74, 0.12)",
        "warning": "#D97706",
        "warning_soft": "rgba(217, 119, 6, 0.12)",
        "danger": "#DC2626",
        "danger_soft": "rgba(220, 38, 38, 0.12)",
        "plotly_template": "plotly_white",
        "grid_color": "#E2E8F0",
        "hoy_box_bg": "#EFF6FF",
        "hoy_box_border": "#2563EB",
        "hoy_box_text": "#1E3A8A",
        "pico_box_bg": "#FEF2F2",
        "pico_box_border": "#DC2626",
        "pico_box_text": "#991B1B",
        "sidebar_bg": "#FFFFFF",
        "map_style": "open-street-map",
    },
    "Oscuro": {
        "es_oscuro": True,
        "bg_app": "#0B1120",
        "bg_card": "#131C31",
        "bg_subtle": "#1E293B",
        "bg_input": "#172036",
        "border": "#26334D",
        "text_main": "#F1F5F9",
        "text_muted": "#CBD5E1",
        "text_soft": "#94A3B8",
        "shadow": "0 4px 16px rgba(0, 0, 0, 0.38)",
        "accent": "#38BDF8",
        "accent_soft": "rgba(56, 189, 248, 0.14)",
        "proj_color": "#FB7185",
        "proj_fill": "rgba(251, 113, 133, 0.18)",
        "success": "#22C55E",
        "success_soft": "rgba(34, 197, 94, 0.15)",
        "warning": "#F59E0B",
        "warning_soft": "rgba(245, 158, 11, 0.15)",
        "danger": "#FB7185",
        "danger_soft": "rgba(251, 113, 133, 0.16)",
        "plotly_template": "plotly_dark",
        "grid_color": "#1E293B",
        "hoy_box_bg": "#0F2942",
        "hoy_box_border": "#38BDF8",
        "hoy_box_text": "#E0F2FE",
        "pico_box_bg": "#3B1219",
        "pico_box_border": "#FB7185",
        "pico_box_text": "#FFE4E6",
        "sidebar_bg": "#0F172A",
        "map_style": "carto-darkmatter",
    },
}

WMO_DESCRIPCIONES = {
    0: "Despejado",
    1: "Mayormente despejado",
    2: "Parcialmente nublado",
    3: "Nublado",
    45: "Niebla",
    48: "Niebla con escarcha",
    51: "Llovizna ligera",
    53: "Llovizna moderada",
    55: "Llovizna intensa",
    61: "Lluvia ligera",
    63: "Lluvia moderada",
    65: "Lluvia fuerte",
    80: "Chaparrones ligeros",
    81: "Chaparrones moderados",
    82: "Chaparrones intensos",
    95: "Tormenta eléctrica",
    96: "Tormenta con granizo",
    99: "Tormenta severa",
}


def direccion_viento_txt(grados: float) -> str:
    dirs = ["N", "NE", "E", "SE", "S", "SO", "O", "NO"]
    return dirs[int((grados + 22.5) // 45) % 8]


def aplicar_estilos_tema(t: dict):
    st.markdown(f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap');

    :root {{
        --mh-bg: {t['bg_app']};
        --mh-card: {t['bg_card']};
        --mh-subtle: {t['bg_subtle']};
        --mh-border: {t['border']};
        --mh-text: {t['text_main']};
        --mh-muted: {t['text_muted']};
        --mh-soft: {t['text_soft']};
        --mh-accent: {t['accent']};
        --mh-accent-soft: {t['accent_soft']};
        --mh-danger: {t['danger']};
        --mh-danger-soft: {t['danger_soft']};
        --mh-warning: {t['warning']};
        --mh-warning-soft: {t['warning_soft']};
        --mh-success: {t['success']};
        --mh-success-soft: {t['success_soft']};
    }}

    html, body, .stApp {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        background-color: var(--mh-bg);
        color: var(--mh-text);
    }}
    .stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5 {{
        color: var(--mh-text);
    }}
    section[data-testid="stSidebar"] {{
        background-color: {t['sidebar_bg']};
        border-right: 1px solid var(--mh-border);
    }}
    header[data-testid="stHeader"] {{
        background-color: transparent;
    }}
    .block-container {{
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1280px;
    }}

    /* Controles nativos en modo claro/oscuro */
    .stSelectbox [data-baseweb="select"] > div,
    .stMultiSelect [data-baseweb="select"] > div {{
        background-color: {t['bg_input']};
        border-color: var(--mh-border);
        color: var(--mh-text);
    }}
    .stButton > button {{
        border-radius: 10px;
        border: 1px solid var(--mh-border);
        background-color: var(--mh-card);
        color: var(--mh-text);
        font-weight: 600;
    }}
    .stButton > button[kind="primary"] {{
        background-color: var(--mh-accent);
        border-color: var(--mh-accent);
        color: {"#082F49" if t["es_oscuro"] else "#FFFFFF"};
    }}
    .stTabs [data-baseweb="tab-list"] {{
        gap: 6px;
        background-color: var(--mh-subtle);
        padding: 5px;
        border-radius: 12px;
        border: 1px solid var(--mh-border);
    }}
    .stTabs [data-baseweb="tab"] {{
        border-radius: 8px;
        padding: 8px 14px;
        font-weight: 600;
        font-size: 13px;
        color: var(--mh-muted);
    }}
    .stTabs [aria-selected="true"] {{
        background-color: var(--mh-card) !important;
        color: var(--mh-text) !important;
        box-shadow: 0 1px 4px rgba(0, 0, 0, 0.10);
    }}

    /* Componentes Bento propios */
    .tabular {{
        font-variant-numeric: tabular-nums;
    }}
    .mh-telemetry-grid {{
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 10px;
        margin: 10px 0 14px 0;
    }}
    @media (max-width: 900px) {{
        .mh-telemetry-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    }}
    .mh-telemetry-chip {{
        background: var(--mh-card);
        border: 1px solid var(--mh-border);
        border-radius: 10px;
        padding: 8px 12px;
        font-size: 12px;
        color: var(--mh-soft);
        display: flex;
        align-items: center;
        gap: 8px;
        box-shadow: {t['shadow']};
    }}
    .mh-telemetry-chip strong {{
        color: var(--mh-text);
        font-weight: 600;
    }}
    .mh-card {{
        background: var(--mh-card);
        border: 1px solid var(--mh-border);
        border-radius: 16px;
        padding: 16px 18px;
        box-shadow: {t['shadow']};
    }}
    .mh-kpi-label {{
        font-size: 11px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: var(--mh-soft);
    }}
    .mh-kpi-value {{
        font-size: 30px;
        font-weight: 800;
        letter-spacing: -0.02em;
        line-height: 1.15;
        margin-top: 6px;
        color: var(--mh-text);
    }}
    .mh-kpi-sub {{
        font-size: 12.5px;
        color: var(--mh-muted);
        margin-top: 6px;
    }}
    .mh-pill {{
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 700;
    }}
    .mh-pulse {{
        width: 8px;
        height: 8px;
        border-radius: 999px;
        display: inline-block;
        animation: mh-pulse-anim 2s infinite;
    }}
    @keyframes mh-pulse-anim {{
        0%, 100% {{ opacity: 1; transform: scale(1); }}
        50% {{ opacity: 0.45; transform: scale(1.3); }}
    }}
    .mh-summary {{
        background: var(--mh-accent-soft);
        border: 1px solid var(--mh-border);
        border-left: 4px solid var(--mh-accent);
        border-radius: 12px;
        padding: 13px 16px;
        font-size: 14px;
        line-height: 1.55;
        color: var(--mh-text);
        margin-bottom: 14px;
    }}
    .mh-station-card {{
        background: var(--mh-card);
        border: 1px solid var(--mh-border);
        border-radius: 14px;
        padding: 14px 16px;
        box-shadow: {t['shadow']};
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 12px;
        margin-bottom: 10px;
    }}
</style>
    """, unsafe_allow_html=True)


@st.cache_data(ttl=1800)
def cargar_datos_tablero():
    if not motor.ARCHIVO_HISTORICO.exists() or not motor.ARCHIVO_PROYECCION.exists():
        motor.main()

    df_hist = pd.read_csv(motor.ARCHIVO_HISTORICO, parse_dates=["fecha"]).set_index("fecha").sort_index()
    df_proj = pd.read_csv(motor.ARCHIVO_PROYECCION)
    df_aud = pd.read_csv(motor.ARCHIVO_AUDITORIA) if motor.ARCHIVO_AUDITORIA.exists() else pd.DataFrame()
    hp_cfg = json.loads(motor.ARCHIVO_HIPERPARAMS.read_text(encoding="utf-8")) if motor.ARCHIVO_HIPERPARAMS.exists() else {}

    ruta_meta = getattr(motor, "ARCHIVO_METADATOS", motor.BASE_DIR / "metadatos_fuentes.json")
    meta = json.loads(ruta_meta.read_text(encoding="utf-8")) if ruta_meta.exists() else {}

    return df_hist, df_proj, df_aud, hp_cfg, meta


@st.cache_data(ttl=900)
def cargar_clima_concepcion_vivo():
    """
    Consulta pronóstico meteorológico de alta resolución en vivo para Concepción
    usando Open-Meteo (ECMWF IFS + Best Match) con caché de 15 minutos.
    """
    lat, lon = COORD_CONCEPCION
    params = {
        "latitude": lat,
        "longitude": lon,
        "timezone": "America/Asuncion",
        "models": "best_match",
        "current": ",".join([
            "temperature_2m",
            "relative_humidity_2m",
            "apparent_temperature",
            "precipitation",
            "weather_code",
            "wind_speed_10m",
            "wind_direction_10m",
            "surface_pressure",
        ]),
        "hourly": ",".join([
            "temperature_2m",
            "precipitation_probability",
            "precipitation",
            "weather_code",
            "wind_speed_10m",
        ]),
        "daily": ",".join([
            "weather_code",
            "temperature_2m_max",
            "temperature_2m_min",
            "precipitation_sum",
            "precipitation_probability_max",
            "wind_speed_10m_max",
        ]),
        "forecast_days": 7,
    }
    try:
        resp = requests.get("https://api.open-meteo.com/v1/forecast", params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        data["_consultado_py"] = datetime.now(ZONA_PY).strftime("%d/%m %H:%M PY")
        return data
    except Exception as exc:
        return {"_error": str(exc)}


def renderizar_gauge_hidrologico(nivel_hoy: float, nivel_pico: float, fecha_pico: str, t: dict):
    escala_max = 9.50
    pct_hoy = min(97.0, max(3.0, (nivel_hoy / escala_max) * 100.0))
    pct_pico = min(97.0, max(3.0, (nivel_pico / escala_max) * 100.0))

    # Proporciones de la barra: 0-5.50 (57.89%), 5.50-6.50 (10.53%), 6.50-7.13 (6.63%), 7.13-8.00 (9.16%), 8.00-9.50 (15.79%)
    aviso_pico = (
        f"Pico estimado: <b>{nivel_pico:.2f} m</b> ({fecha_pico})"
        if nivel_pico < motor.UMBRAL_BARRERA_8M
        else f"<span style='color:{t['danger']}; font-weight:700;'>Supera barrera 8,00 m · Pico {nivel_pico:.2f} m ({fecha_pico})</span>"
    )

    st.markdown(f"""
<div class="mh-card" style="margin-bottom: 14px;">
    <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:8px; margin-bottom:10px;">
        <span class="mh-kpi-label">Escala de Riesgo Hidrológico · Concepción (0,00 m – 9,50 m)</span>
        <span style="font-size:12.5px; color:{t['text_muted']};">{aviso_pico}</span>
    </div>
    <div style="position:relative; padding: 26px 0 24px 0;">
        <div style="height:12px; width:100%; border-radius:999px; overflow:hidden; display:flex; background:{t['bg_subtle']}; border:1px solid {t['border']};">
            <div style="width:57.89%; background:rgba(22, 163, 74, 0.72);" title="Normal (< 5,50 m)"></div>
            <div style="width:10.53%; background:rgba(234, 179, 8, 0.78);" title="Alerta (5,50 - 6,50 m)"></div>
            <div style="width:6.63%; background:rgba(245, 158, 11, 0.92);" title="Crítico (6,50 - 7,13 m)"></div>
            <div style="width:9.16%; background:rgba(239, 68, 68, 0.85);" title="Desastre (7,13 - 8,00 m)"></div>
            <div style="width:15.79%; background:#DC2626;" title="Sobre Barrera (≥ 8,00 m)"></div>
        </div>
        <div style="position:absolute; left:{pct_hoy:.2f}%; top:0; transform:translateX(-50%); display:flex; flex-direction:column; align-items:center;">
            <span class="tabular" style="background:{t['text_main']}; color:{t['bg_card']}; font-size:11px; font-weight:700; padding:2px 7px; border-radius:6px; white-space:nowrap;">HOY {nivel_hoy:.2f} m</span>
            <div style="width:2px; height:18px; background:{t['text_main']};"></div>
        </div>
        <div style="position:absolute; left:{pct_pico:.2f}%; top:24px; transform:translateX(-50%); display:flex; flex-direction:column; align-items:center;">
            <div style="width:12px; height:12px; border-radius:999px; background:{t['accent']}; border:2px solid {t['bg_card']}; box-shadow:0 1px 4px rgba(0,0,0,0.3);"></div>
            <span class="tabular" style="margin-top:16px; background:{t['accent_soft']}; color:{t['accent']}; border:1px solid {t['accent']}55; font-size:11px; font-weight:700; padding:1px 6px; border-radius:6px; white-space:nowrap;">Pico {nivel_pico:.2f} m</span>
        </div>
        <div class="tabular" style="position:relative; height:16px; margin-top:6px; font-size:11px; color:{t['text_soft']};">
            <span style="position:absolute; left:57.89%; transform:translateX(-50%);">5,50</span>
            <span style="position:absolute; left:68.42%; transform:translateX(-50%);">6,50</span>
            <span style="position:absolute; left:75.05%; transform:translateX(-50%);">7,13</span>
            <span style="position:absolute; left:84.21%; transform:translateX(-50%); color:{t['danger']}; font-weight:700;">8,00</span>
            <span style="position:absolute; left:91.16%; transform:translateX(-50%);">8,66</span>
        </div>
    </div>
</div>
    """, unsafe_allow_html=True)


def construir_sparkline_svg(valores: list, color: str) -> str:
    if len(valores) < 2:
        return ""
    vmin, vmax = min(valores), max(valores)
    span = max(0.08, vmax - vmin)
    pts = []
    for i, v in enumerate(valores):
        x = (i / (len(valores) - 1)) * 112
        y = 30 - ((v - vmin) / span) * 24
        pts.append(f"{x:.1f},{y:.1f}")
    pts_str = " ".join(pts)
    return (
        f'<svg width="112" height="34" viewBox="0 0 112 34" style="flex-shrink:0; overflow:visible;">'
        f'<polyline fill="none" stroke="{color}" stroke-width="2.2" stroke-linecap="round" '
        f'stroke-linejoin="round" points="{pts_str}" />'
        f'</svg>'
    )


def construir_grafico_adaptativo(df_hist: pd.DataFrame, df_proj: pd.DataFrame, t: dict, dias_historia: int = 45) -> go.Figure:
    serie_real = df_hist["concepcion"].dropna().tail(dias_historia)
    fecha_hoy = serie_real.index[-1]
    nivel_hoy = float(serie_real.iloc[-1])
    var_hoy_cm = (nivel_hoy - float(serie_real.iloc[-2])) * 100 if len(serie_real) >= 2 else 0.0

    fechas_proj = pd.to_datetime(df_proj["fecha_objetivo"])
    fechas_linea = pd.concat([pd.Series([fecha_hoy]), fechas_proj])
    valores_linea = pd.concat([pd.Series([nivel_hoy]), df_proj["nivel_estimado_m"]])

    idx_pico = df_proj["nivel_estimado_m"].idxmax()
    fecha_pico = pd.to_datetime(df_proj.loc[idx_pico, "fecha_objetivo"])
    nivel_pico = float(df_proj.loc[idx_pico, "nivel_estimado_m"])

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=pd.concat([fechas_proj, fechas_proj[::-1]]),
        y=pd.concat([df_proj["escenario_critico_p90_m"], df_proj["escenario_conservador_p10_m"][::-1]]),
        fill="toself",
        fillcolor=t["proj_fill"],
        line=dict(color="rgba(0,0,0,0)"),
        hoverinfo="skip",
        name="Rango probable (P10 – P90)",
    ))
    fig.add_trace(go.Scatter(
        x=serie_real.index,
        y=serie_real.values,
        mode="lines+markers",
        name="Observado (DMH)",
        line=dict(color=t["accent"], width=3.2),
        marker=dict(size=5, color=t["accent"]),
        hovertemplate="<b>Fecha:</b> %{x|%d/%m/%Y}<br><b>Nivel real:</b> %{y:.2f} m<extra></extra>",
    ))

    custom_data = np.stack([
        df_proj["escenario_conservador_p10_m"],
        df_proj["escenario_critico_p90_m"],
        df_proj["mae_cm"],
        df_proj["horizonte_dias"],
    ], axis=-1)
    custom_total = np.vstack([np.array([[nivel_hoy, nivel_hoy, 0.0, 0]]), custom_data])

    fig.add_trace(go.Scatter(
        x=fechas_linea,
        y=valores_linea,
        mode="lines+markers",
        name="Proyección (15 días)",
        line=dict(color=t["proj_color"], width=3, dash="dash"),
        marker=dict(size=7, color=t["proj_color"]),
        customdata=custom_total,
        hovertemplate=(
            "<b>Fecha:</b> %{x|%d/%m/%Y} (+%{customdata[3]}d)<br>"
            "<b>Estimado:</b> %{y:.2f} m<br>"
            "<b>Rango P10–P90:</b> %{customdata[0]:.2f} m – %{customdata[1]:.2f} m<br>"
            "<b>Margen típico (MAE):</b> ±%{customdata[2]:.1f} cm<extra></extra>"
        ),
    ))
    fig.add_trace(go.Scatter(
        x=[fecha_hoy],
        y=[nivel_hoy],
        mode="markers",
        name=f"HOY ({fecha_hoy.strftime('%d/%m')}): {nivel_hoy:.2f} m",
        marker=dict(size=13, color=t["accent"], line=dict(width=3, color=t["bg_card"])),
        hovertemplate=f"<b>NIVEL ACTUAL ({fecha_hoy.strftime('%d/%m/%Y')})</b><br><b>Altura:</b> {nivel_hoy:.2f} m ({var_hoy_cm:+.0f} cm)<extra></extra>",
    ))

    fig.add_vline(x=fecha_hoy, line_width=1.5, line_dash="dot", line_color=t["accent"])
    fig.add_hline(y=motor.UMBRAL_DESASTRE, line_dash="dashdot", line_color=t["warning"], line_width=1.3, annotation_text=f"Desastre ({motor.UMBRAL_DESASTRE:.2f} m)", annotation_position="top left", annotation_font_color=t["warning"])
    fig.add_hline(y=motor.UMBRAL_BARRERA_8M, line_dash="dot", line_color=t["proj_color"], line_width=1.5, annotation_text=f"Barrera Crítica ({motor.UMBRAL_BARRERA_8M:.2f} m)", annotation_position="top left", annotation_font_color=t["proj_color"])
    fig.add_hline(y=motor.RECORD_HISTORICO_1992, line_dash="dash", line_color=t["text_soft"], line_width=1.2, annotation_text=f"Récord 1992 ({motor.RECORD_HISTORICO_1992:.2f} m)", annotation_position="top left", annotation_font_color=t["text_soft"])

    fig.add_annotation(
        x=fecha_hoy, y=nivel_hoy,
        text=f"<b>HOY ({fecha_hoy.strftime('%d/%m')}): {nivel_hoy:.2f} m ({var_hoy_cm:+.0f} cm)</b>",
        showarrow=True, arrowhead=2, ax=-95, ay=-42,
        bgcolor=t["hoy_box_bg"], bordercolor=t["hoy_box_border"], borderwidth=1.5, borderpad=6,
        font=dict(color=t["hoy_box_text"], size=12),
    )
    fig.add_annotation(
        x=fecha_pico, y=nivel_pico,
        text=f"<b>Pico est. ({fecha_pico.strftime('%d/%m')}): {nivel_pico:.2f} m</b>",
        showarrow=True, arrowhead=2, ax=0, ay=-38,
        bgcolor=t["pico_box_bg"], bordercolor=t["pico_box_border"], borderwidth=1.4, borderpad=5,
        font=dict(color=t["pico_box_text"], size=11.5),
    )

    fig.update_layout(
        template=t["plotly_template"],
        paper_bgcolor=t["bg_card"],
        plot_bgcolor=t["bg_card"],
        font=dict(color=t["text_main"], family="Inter, sans-serif"),
        xaxis=dict(title="Fecha", gridcolor=t["grid_color"], zerolinecolor=t["grid_color"], tickformat="%d/%m"),
        yaxis=dict(title="Altura del río (metros)", gridcolor=t["grid_color"], zerolinecolor=t["grid_color"]),
        hovermode="x unified",
        height=490,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=52, r=20, t=55, b=40),
    )
    return fig


def renderizar_mapa_concepcion(df_hist: pd.DataFrame, nivel_evaluado: float, etiqueta_fecha: str, tema: dict):
    """
    Mapa territorial de Concepción con ubicación geográfica real por cuadrantes,
    polígonos sombreados y ajuste por lluvia reciente en arroyos internos.
    """
    lluvia_48h = 0.0
    if "lluvia_conc" in df_hist.columns:
        lluvia_48h = float(df_hist["lluvia_conc"].dropna().tail(2).sum())

    ajuste_lluvia_interna = min(0.85, max(0.0, (lluvia_48h - 40.0) / 140.0))

    sectores_base = [
        ("San José Olero", "Norte (Detrás del muro)", -23.3949, -57.4561, 7.45, True, 0.0028, "Crecida Río Paraguay + Filtración muro", "Extremo noroeste; zona de olerías afectada por el avance del río y lluvias."),
        ("Barrio Inmaculada", "Norte", -23.3952, -57.4494, 7.60, True, 0.0028, "Arroyo Calaverita + Crecida Río", "Sector norte afectado por el repunte del río Paraguay y el Arroyo Calaverita."),
        ("Sector Calaverita (San Roque)", "Norte", -23.3918, -57.4435, 7.55, True, 0.0026, "Desborde Arroyo Calaverita + Lluvia", "Cauce del Arroyo Calaverita represado por el nivel alto del río."),
        ("Barrio Redención", "Extremo Norte", -23.3885, -57.4410, 7.70, True, 0.0028, "Arroyo Calaverita + Lluvia intensa", "Comunidad norte afectada por desborde y saturación de drenajes."),
        ("Barrio Itacurubí", "Noreste", -23.3955, -57.4310, 8.15, True, 0.0032, "Lluvias + Cañadas locales", "Sectores bajos cercanos a cañadas internas con acumulación pluvial."),
        ("Campus FCEA - UNC", "Noreste Alto", -23.3895, -57.4195, 10.20, False, 0.0036, "Cota alta (Sin afectación fluvial)", "Zona elevada fuera del alcance de crecidas históricas; punto seguro."),
        ("Isla Chaco'i / Isla Bonita", "Oeste (Insular)", -23.4045, -57.4585, 6.20, False, 0.0038, "Crecida directa Río Paraguay", "Zona insular frente al puerto; anegamiento directo y evacuación fluvial."),
        ("Puerto Antiguo / Muelle", "Centro-Oeste (Ribera)", -23.4055, -57.4470, 7.20, False, 0.0022, "Crecida Río + Socavación", "Muelle histórico con peligro de socavación y derrumbe."),
        ("Centro Urbano / Catedral", "Centro Alto", -23.4035, -57.4355, 9.60, False, 0.0034, "Cota alta (Sin afectación fluvial)", "Casco urbano elevado; resguardo frente a crecidas del río."),
        ("Barrio San Antonio / A. Guasu", "Sur-Oeste", -23.4135, -57.4445, 6.90, True, 0.0034, "Arroyo Guasu + Río (Efecto tapón)", "El río alto bloquea la salida del Arroyo Guasu; depende de bombeo."),
        ("Zanja León / Barrio Fátima", "Sur-Centro", -23.4150, -57.4350, 7.80, True, 0.0032, "Canal Zanja León + Lluvia urbana", "Corredor de drenaje pluvial crítico ante lluvias intensas."),
        ("Puente Nanawa / Ruta PY05", "Extremo Sur", -23.4557, -57.4458, 8.50, False, 0.0038, "Crecida Río en valle de inundación", "Terraplén vial de acceso al puente; monitoreo crítico cerca de 8,66 m."),
    ]

    filas = []
    features_geojson = []

    for idx, (nombre, zona, lat, lon, cota, es_interno, radio_deg, causa, desc) in enumerate(sectores_base):
        cota_efectiva = cota - (ajuste_lluvia_interna if es_interno else 0.0)
        margen_cm = (cota_efectiva - nivel_evaluado) * 100

        if margen_cm <= 0:
            estado, color = "Bajo agua / Impacto directo", "#DC2626"
            detalle = f"Superado por {abs(margen_cm):.0f} cm"
        elif margen_cm <= 45:
            estado, color = "Alerta alta / Saturación", "#EA580C"
            detalle = f"A {margen_cm:.0f} cm de cota crítica"
        else:
            estado, color = "Zona alta / Sin desborde", "#16A34A"
            detalle = f"Resguardo de {margen_cm:.0f} cm"

        filas.append({
            "id": str(idx),
            "Sector / Barrio": nombre,
            "Ubicación": zona,
            "lat": lat,
            "lon": lon,
            "Estado": estado,
            "Causa Principal": causa,
            "Color": color,
            "Detalle": detalle,
            "Situación Operativa": desc,
        })

        angulos = np.linspace(0, 2 * np.pi, 9)
        coords_poli = [[round(lon + radio_deg * 1.15 * np.cos(a), 6), round(lat + radio_deg * np.sin(a), 6)] for a in angulos]
        features_geojson.append({
            "type": "Feature",
            "id": str(idx),
            "properties": {"name": nombre},
            "geometry": {"type": "Polygon", "coordinates": [coords_poli]},
        })

    df_mapa = pd.DataFrame(filas)
    geojson_zonas = {"type": "FeatureCollection", "features": features_geojson}

    fig_map = go.Figure()
    usar_map_nuevo = hasattr(go, "Scattermap") and hasattr(go, "Choroplethmap")
    choro_cls = go.Choroplethmap if usar_map_nuevo else go.Choroplethmapbox
    mapa_colores = {"Bajo agua / Impacto directo": 0, "Alerta alta / Saturación": 1, "Zona alta / Sin desborde": 2}
    z_vals = [mapa_colores[e] for e in df_mapa["Estado"]]

    fig_map.add_trace(choro_cls(
        geojson=geojson_zonas,
        locations=df_mapa["id"],
        z=z_vals,
        zmin=0,
        zmax=2,
        colorscale=[
            [0.0, "rgba(220, 38, 38, 0.36)"],
            [0.5, "rgba(234, 88, 12, 0.34)"],
            [1.0, "rgba(22, 163, 74, 0.28)"],
        ],
        showscale=False,
        marker_line_width=2,
        marker_line_color=df_mapa["Color"],
        hoverinfo="skip",
    ))

    scatter_cls = go.Scattermap if usar_map_nuevo else go.Scattermapbox
    for estado_grp, grp in df_mapa.groupby("Estado"):
        fig_map.add_trace(scatter_cls(
            lat=grp["lat"],
            lon=grp["lon"],
            mode="markers+text",
            name=estado_grp,
            marker=dict(size=12, color=grp["Color"], opacity=0.95),
            text=grp["Sector / Barrio"],
            textposition="top center",
            textfont=dict(size=11, color=tema["text_main"]),
            customdata=np.stack([grp["Ubicación"], grp["Causa Principal"], grp["Detalle"], grp["Situación Operativa"]], axis=-1),
            hovertemplate=(
                "<b>%{text}</b> (%{customdata[0]})<br>"
                "<b>Causa:</b> %{customdata[1]}<br>"
                "<b>Situación:</b> %{customdata[2]}<br>"
                "<i>%{customdata[3]}</i><extra></extra>"
            ),
        ))

    layout_geo = dict(style=tema["map_style"], center=dict(lat=-23.402, lon=-57.441), zoom=12.6)
    geo_key = "map" if usar_map_nuevo else "mapbox"
    fig_map.update_layout(**{
        geo_key: layout_geo,
        "margin": dict(l=0, r=0, t=44, b=0),
        "height": 520,
        "title": f"Mapa Territorial — {etiqueta_fecha} ({nivel_evaluado:.2f} m | Lluvia 48h: {lluvia_48h:.0f} mm)",
        "legend": dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
        "paper_bgcolor": tema["bg_card"],
        "font": dict(color=tema["text_main"], family="Inter, sans-serif"),
    })

    st.plotly_chart(fig_map, use_container_width=True)
    st.dataframe(
        df_mapa[["Sector / Barrio", "Ubicación", "Estado", "Causa Principal", "Detalle", "Situación Operativa"]],
        use_container_width=True,
        hide_index=True,
    )


def renderizar_modulo_clima(clima: dict, tema: dict, meta: dict):
    col_h1, col_h2 = st.columns([3.5, 1])
    with col_h1:
        st.markdown("##### Pronóstico Meteorológico de Alta Resolución · Concepción (-23.40°, -57.43°)")
        consultado = clima.get("_consultado_py", "Reciente")
        st.caption(f"Open-Meteo Multi-Modelo (Best Match) · Caché automático cada 15 min · Última consulta: {consultado}")
    with col_h2:
        if st.button("Actualizar clima", use_container_width=True):
            cargar_clima_concepcion_vivo.clear()
            st.rerun()

    if "_error" in clima:
        st.warning(f"No se pudo obtener el pronóstico en vivo desde Open-Meteo: {clima['_error']}")
        return

    cur = clima.get("current", {})
    hourly = clima.get("hourly", {})
    daily = clima.get("daily", {})

    temp = cur.get("temperature_2m", 0.0)
    sens = cur.get("apparent_temperature", temp)
    hr = cur.get("relative_humidity_2m", 0)
    viento = cur.get("wind_speed_10m", 0.0)
    vdir = direccion_viento_txt(cur.get("wind_direction_10m", 0.0))
    pres = cur.get("surface_pressure", 0.0)
    wmo = int(cur.get("weather_code", 0))
    cond_txt = WMO_DESCRIPCIONES.get(wmo, "Condición variable")

    df_h = pd.DataFrame({
        "hora": pd.to_datetime(hourly.get("time", [])),
        "temp": hourly.get("temperature_2m", []),
        "lluvia_mm": hourly.get("precipitation", []),
        "prob_pct": hourly.get("precipitation_probability", []),
        "viento_kmh": hourly.get("wind_speed_10m", []),
    })

    ahora_py = datetime.now(ZONA_PY).replace(tzinfo=None)
    df_h_fut = df_h[df_h["hora"] >= ahora_py - pd.Timedelta(hours=1)].head(48).copy()
    lluvia_24h = float(df_h_fut.head(24)["lluvia_mm"].sum()) if not df_h_fut.empty else 0.0
    prob_max_24h = float(df_h_fut.head(24)["prob_pct"].max()) if not df_h_fut.empty else 0.0

    lluvia_7d = float(sum(daily.get("precipitation_sum", []) or [0.0]))
    lluvia_auto_dmh = meta.get("dmh_lluvia_auto_conc_mm")
    dmh_txt = f"Sensor DMH hoy: {lluvia_auto_dmh:.1f} mm" if lluvia_auto_dmh is not None else "Sensor DMH: sin dato hoy"

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""
<div class="mh-card">
    <div class="mh-kpi-label">Clima Actual · Concepción</div>
    <div class="mh-kpi-value tabular">{temp:.1f} °C</div>
    <div class="mh-kpi-sub">{cond_txt} · Sensación {sens:.1f} °C · HR {hr:.0f}%</div>
</div>""", unsafe_allow_html=True)
    with c2:
        color_24h = tema["danger"] if lluvia_24h >= 30 else (tema["warning"] if lluvia_24h >= 10 else tema["accent"])
        st.markdown(f"""
<div class="mh-card">
    <div class="mh-kpi-label">Lluvia Próximas 24h</div>
    <div class="mh-kpi-value tabular" style="color:{color_24h};">{lluvia_24h:.1f} mm</div>
    <div class="mh-kpi-sub">Prob. máxima {prob_max_24h:.0f}% · {dmh_txt}</div>
</div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
<div class="mh-card">
    <div class="mh-kpi-label">Viento & Presión</div>
    <div class="mh-kpi-value tabular">{viento:.0f} km/h {vdir}</div>
    <div class="mh-kpi-sub">Presión superficial: {pres:.0f} hPa</div>
</div>""", unsafe_allow_html=True)
    with c4:
        color_7d = tema["danger"] if lluvia_7d >= 80 else (tema["warning"] if lluvia_7d >= 35 else tema["text_main"])
        st.markdown(f"""
<div class="mh-card">
    <div class="mh-kpi-label">Acumulado Próximos 7 días</div>
    <div class="mh-kpi-value tabular" style="color:{color_7d};">{lluvia_7d:.1f} mm</div>
    <div class="mh-kpi-sub">{"Alerta drenajes internos" if lluvia_7d >= 40 else "Sin saturación pluvial prevista"}</div>
</div>""", unsafe_allow_html=True)

    st.write("")
    if not df_h_fut.empty:
        fig_clima = make_subplots(specs=[[{"secondary_y": True}]])
        fig_clima.add_trace(
            go.Bar(
                x=df_h_fut["hora"],
                y=df_h_fut["lluvia_mm"],
                name="Precipitación (mm/h)",
                marker_color=tema["accent"],
                opacity=0.82,
                hovertemplate="<b>%{x|%d/%m %H:%M}</b><br>Lluvia: %{y:.1f} mm<extra></extra>",
            ),
            secondary_y=False,
        )
        fig_clima.add_trace(
            go.Scatter(
                x=df_h_fut["hora"],
                y=df_h_fut["prob_pct"],
                name="Probabilidad (%)",
                mode="lines",
                line=dict(color=tema["warning"], width=2.2, dash="dot"),
                hovertemplate="<b>%{x|%d/%m %H:%M}</b><br>Probabilidad: %{y:.0f}%<extra></extra>",
            ),
            secondary_y=True,
        )
        fig_clima.update_layout(
            template=tema["plotly_template"],
            paper_bgcolor=tema["bg_card"],
            plot_bgcolor=tema["bg_card"],
            font=dict(color=tema["text_main"], family="Inter, sans-serif"),
            title="Precipitación Horaria y Probabilidad (Próximas 48 horas)",
            height=340,
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            margin=dict(l=45, r=45, t=55, b=35),
        )
        fig_clima.update_xaxes(gridcolor=tema["grid_color"], tickformat="%d/%m %Hh")
        fig_clima.update_yaxes(title_text="Lluvia (mm)", gridcolor=tema["grid_color"], secondary_y=False)
        fig_clima.update_yaxes(title_text="Probabilidad (%)", range=[0, 105], showgrid=False, secondary_y=True)
        st.plotly_chart(fig_clima, use_container_width=True)

    if daily.get("time"):
        df_d = pd.DataFrame({
            "Fecha": pd.to_datetime(daily["time"]).strftime("%d/%m/%Y"),
            "Condición": [WMO_DESCRIPCIONES.get(int(c), "Variable") for c in daily.get("weather_code", [])],
            "Mín (°C)": daily.get("temperature_2m_min", []),
            "Máx (°C)": daily.get("temperature_2m_max", []),
            "Lluvia (mm)": daily.get("precipitation_sum", []),
            "Prob. (%)": daily.get("precipitation_probability_max", []),
            "Viento máx (km/h)": daily.get("wind_speed_10m_max", []),
        })
        st.dataframe(
            df_d,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Mín (°C)": st.column_config.NumberColumn(format="%.1f °C"),
                "Máx (°C)": st.column_config.NumberColumn(format="%.1f °C"),
                "Lluvia (mm)": st.column_config.ProgressColumn(min_value=0, max_value=max(50.0, float(df_d["Lluvia (mm)"].max() or 50.0)), format="%.1f mm"),
                "Prob. (%)": st.column_config.NumberColumn(format="%.0f %%"),
                "Viento máx (km/h)": st.column_config.NumberColumn(format="%.0f km/h"),
            },
        )


# ==============================================================================
# SIDEBAR & ESTADO DE TEMA
# ==============================================================================
if "tema_nombre" not in st.session_state:
    st.session_state["tema_nombre"] = "Claro"

with st.sidebar:
    st.subheader("Administración del Modelo")
    st.caption("Sincronización con DMH, Open-Meteo y NOAA.")
    if st.button("Actualizar datos DMH ahora", use_container_width=True, type="primary"):
        with st.spinner("Descargando últimos partes de DMH y recalculando..."):
            motor.main(forzar_tuning=False)
            st.cache_data.clear()
            st.rerun()
    if st.button("Recalibrar hiperparámetros (MAE)", use_container_width=True):
        with st.spinner("Optimizando parámetros con validación temporal..."):
            motor.main(forzar_tuning=True)
            st.cache_data.clear()
            st.rerun()
    st.divider()
    st.markdown(
        "**Variables activas:**\n"
        "- 10 estaciones DMH (Vallemí, I. Margarita, Murtinho, Olimpo, B. Negra, Ladário, Rosario, Asunción, Paso de Patria)\n"
        "- Subcuencas Río Aquidabán y Río Apa\n"
        "- Humedad real del suelo (0–28 cm) y ET0\n"
        "- Efecto laminación en planicie (> 6,80 m)\n"
        "- Índice ONI + Niño 3.4 semanal (NOAA)"
    )

col_titulo, col_ctrl_top = st.columns([3.0, 1.5])
with col_ctrl_top:
    tema_elegido = st.segmented_control(
        "Apariencia",
        options=["Claro", "Oscuro"],
        default=st.session_state["tema_nombre"],
        label_visibility="collapsed",
        key="ctrl_tema",
    )
    if tema_elegido in TEMAS:
        st.session_state["tema_nombre"] = tema_elegido

tema = TEMAS[st.session_state["tema_nombre"]]
aplicar_estilos_tema(tema)

# ==============================================================================
# CARGA DE DATOS
# ==============================================================================
df_hist, df_proj, df_aud, hp_cfg, meta = cargar_datos_tablero()
clima_vivo = cargar_clima_concepcion_vivo()

serie_conc = df_hist["concepcion"].dropna()
fecha_hoy = serie_conc.index[-1]
nivel_hoy = float(serie_conc.iloc[-1])
var_hoy_cm = (nivel_hoy - float(serie_conc.iloc[-2])) * 100 if len(serie_conc) >= 2 else 0.0

if nivel_hoy >= motor.UMBRAL_DESASTRE:
    badge_txt, badge_bg, badge_fg = "NIVEL DE DESASTRE (≥ 7,13 m)", tema["danger_soft"], tema["danger"]
elif nivel_hoy >= motor.UMBRAL_CRITICO:
    badge_txt, badge_bg, badge_fg = "NIVEL CRÍTICO (≥ 6,50 m)", tema["warning_soft"], tema["warning"]
elif nivel_hoy >= motor.UMBRAL_ALERTA:
    badge_txt, badge_bg, badge_fg = "NIVEL DE ALERTA (≥ 5,50 m)", tema["warning_soft"], tema["warning"]
else:
    badge_txt, badge_bg, badge_fg = "NIVEL NORMAL", tema["success_soft"], tema["success"]

with col_titulo:
    st.markdown(f"""
<div style="display:flex; flex-wrap:wrap; align-items:center; gap:12px; margin-bottom:4px;">
    <div style="width:36px; height:36px; border-radius:10px; background:{tema['accent_soft']}; border:1px solid {tema['accent']}44; display:flex; align-items:center; justify-content:center; color:{tema['accent']};">
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M2 6c.6.5 1.2 1 2.5 1C7 7 7 5 9.5 5c2.6 0 2.4 2 5 2 2.5 0 2.5-2 5-2 1.3 0 1.9.5 2.5 1"/><path d="M2 12c.6.5 1.2 1 2.5 1 2.5 0 2.5-2 5-2 2.6 0 2.4 2 5 2 2.5 0 2.5-2 5-2 1.3 0 1.9.5 2.5 1"/><path d="M2 18c.6.5 1.2 1 2.5 1 2.5 0 2.5-2 5-2 2.6 0 2.4 2 5 2 2.5 0 2.5-2 5-2 1.3 0 1.9.5 2.5 1"/></svg>
    </div>
    <span style="font-size:26px; font-weight:800; letter-spacing:-0.02em; color:{tema['text_main']};">Monitor Hidrológico · Concepción</span>
    <span class="mh-pill" style="background:{badge_bg}; color:{badge_fg}; border:1px solid {badge_fg}44;">
        <span class="mh-pulse" style="background:{badge_fg};"></span>
        {badge_txt}
    </span>
</div>
<div style="font-size:13px; color:{tema['text_soft']};">
    Cuenca del Río Paraguay · Entrenado con <b>{len(df_hist):,} días</b> reales · Ensamble Ridge + XGBoost (L1/MAE)
</div>
    """, unsafe_allow_html=True)

lluvia_48h_hist = float(df_hist["lluvia_conc"].dropna().tail(2).sum()) if "lluvia_conc" in df_hist.columns else 0.0
temp_actual_txt = (
    f"{clima_vivo['current']['temperature_2m']:.1f} °C"
    if "current" in clima_vivo and "temperature_2m" in clima_vivo["current"]
    else "Sin conexión"
)

st.markdown(f"""
<div class="mh-telemetry-grid">
    <div class="mh-telemetry-chip"><span>DMH Concepción: <strong>{meta.get('dmh_fecha_parte_concepcion', fecha_hoy.strftime('%d/%m/%Y'))} · 07:00 PY</strong></span></div>
    <div class="mh-telemetry-chip"><span>Clima en vivo: <strong>{temp_actual_txt} · Lluvia 48h: {lluvia_48h_hist:.0f} mm</strong></span></div>
    <div class="mh-telemetry-chip"><span>ENSO (ONI / 3.4): <strong>{meta.get('noaa_oni_ultimo_valor', 0):+.2f} / {meta.get('noaa_nino34_semanal', 0):+.2f}</strong></span></div>
    <div class="mh-telemetry-chip"><span>Último sync: <strong>{meta.get('ultima_ejecucion_bot', 'Hoy')}</strong></span></div>
</div>
""", unsafe_allow_html=True)

# Controles principales
ctrl1, ctrl2 = st.columns([2.4, 1.2])
with ctrl1:
    escenario_sel = st.segmented_control(
        "Escenario de proyección",
        options=["Base (Probable)", "Conservador P10", "Crítico P90"],
        default="Base (Probable)",
    ) or "Base (Probable)"
with ctrl2:
    dias_ver = st.select_slider(
        "Historial visible",
        options=[20, 30, 45, 60, 90, 120],
        value=45,
        format_func=lambda d: f"{d} días",
    )

df_proj_vista = df_proj.copy()
if "Conservador" in escenario_sel:
    df_proj_vista["nivel_estimado_m"] = df_proj_vista["escenario_conservador_p10_m"]
elif "Crítico" in escenario_sel:
    df_proj_vista["nivel_estimado_m"] = df_proj_vista["escenario_critico_p90_m"]

idx_pico = df_proj_vista["nivel_estimado_m"].idxmax()
nivel_pico = float(df_proj_vista.loc[idx_pico, "nivel_estimado_m"])
fecha_pico = pd.to_datetime(df_proj_vista.loc[idx_pico, "fecha_objetivo"]).strftime("%d/%m/%Y")
mae_7d = float(df_proj_vista.loc[df_proj_vista["horizonte_dias"] <= 7, "mae_cm"].mean())
skill_7d = float(df_proj_vista.loc[df_proj_vista["horizonte_dias"] <= 7, "skill_score_pct"].mean())

# Gauge de cotas
renderizar_gauge_hidrologico(nivel_hoy, nivel_pico, fecha_pico, tema)

# Resumen ejecutivo
tendencia_txt = (
    f"subió <b>{var_hoy_cm:+.0f} cm</b> en las últimas 24h"
    if var_hoy_cm > 0
    else (f"bajó <b>{abs(var_hoy_cm):.0f} cm</b> en las últimas 24h" if var_hoy_cm < 0 else "se mantuvo estable")
)
cruce_8m_rows = df_proj_vista[df_proj_vista["nivel_estimado_m"] >= 8.00]
if nivel_hoy >= 8.00:
    aviso_8m = f"El cauce ya superó la barrera de 8,00 m por <b>{(nivel_hoy - 8.00)*100:.0f} cm</b>."
elif not cruce_8m_rows.empty:
    f_8m = pd.to_datetime(cruce_8m_rows.iloc[0]["fecha_objetivo"]).strftime("%d/%m/%Y")
    aviso_8m = f"Bajo el escenario seleccionado, cruzaría la barrera de <b>8,00 m</b> alrededor del <b>{f_8m}</b>."
else:
    aviso_8m = "Bajo el escenario seleccionado, se mantendría por debajo de los 8,00 m en los próximos 15 días."

st.markdown(f"""
<div class="mh-summary">
    <b>Lectura rápida del día:</b> El río Paraguay en Concepción registra <b>{nivel_hoy:.2f} m</b> ({tendencia_txt}).
    {aviso_8m} El techo proyectado dentro de los próximos 15 días se ubica en <b>{nivel_pico:.2f} m</b> hacia el <b>{fecha_pico}</b>.
</div>
""", unsafe_allow_html=True)

# Bento KPIs
k1, k2, k3, k4 = st.columns(4)
color_var_hoy = tema["danger"] if var_hoy_cm > 0 else (tema["success"] if var_hoy_cm < 0 else tema["text_soft"])
bg_var_hoy = tema["danger_soft"] if var_hoy_cm > 0 else (tema["success_soft"] if var_hoy_cm < 0 else tema["bg_subtle"])

with k1:
    st.markdown(f"""
<div class="mh-card">
    <div style="display:flex; justify-content:space-between; align-items:center;">
        <span class="mh-kpi-label">Altura Actual</span>
        <span class="mh-pill tabular" style="background:{bg_var_hoy}; color:{color_var_hoy};">{var_hoy_cm:+.0f} cm / 24h</span>
    </div>
    <div class="mh-kpi-value tabular">{nivel_hoy:.2f} m</div>
    <div class="mh-kpi-sub">Parte oficial del {fecha_hoy.strftime('%d/%m/%Y')}</div>
</div>""", unsafe_allow_html=True)

dist_8m_cm = (8.00 - nivel_hoy) * 100
dist_rec_cm = (8.66 - nivel_hoy) * 100
with k2:
    st.markdown(f"""
<div class="mh-card">
    <div class="mh-kpi-label">Distancia a Cota 8,00 m</div>
    <div class="mh-kpi-value tabular">{abs(dist_8m_cm):.0f} cm</div>
    <div class="mh-kpi-sub">{"Por debajo de 8,00 m" if dist_8m_cm > 0 else "Por encima de 8,00 m"} · A {max(0, dist_rec_cm):.0f} cm del récord 92</div>
</div>""", unsafe_allow_html=True)

with k3:
    st.markdown(f"""
<div class="mh-card">
    <div class="mh-kpi-label">Pico Estimado (15 días)</div>
    <div class="mh-kpi-value tabular">{nivel_pico:.2f} m</div>
    <div class="mh-kpi-sub">Fecha probable: <b>{fecha_pico}</b></div>
</div>""", unsafe_allow_html=True)

with k4:
    st.markdown(f"""
<div class="mh-card">
    <div style="display:flex; justify-content:space-between; align-items:center;">
        <span class="mh-kpi-label">Precisión (1–7 días)</span>
        <span class="mh-pill tabular" style="background:{tema['success_soft']}; color:{tema['success']};">+{skill_7d:.0f}% skill</span>
    </div>
    <div class="mh-kpi-value tabular">±{mae_7d:.1f} cm</div>
    <div class="mh-kpi-sub">MAE promedio frente a persistencia</div>
</div>""", unsafe_allow_html=True)

st.write("")
st.plotly_chart(construir_grafico_adaptativo(df_hist, df_proj_vista, tema, dias_historia=dias_ver), use_container_width=True)

# ==============================================================================
# PESTAÑAS PRINCIPALES
# ==============================================================================
tab_clima, tab_mapa, tab_cuenca, tab_tabla, tab_tecnico = st.tabs([
    "Clima en Concepción (En Vivo)",
    "Mapa Territorial",
    "Cuenca & Sparklines",
    "Proyección Día por Día",
    "Precisión y Calibración",
])

with tab_clima:
    renderizar_modulo_clima(clima_vivo, tema, meta)

with tab_mapa:
    @st.fragment
    def fragmento_mapa_concepcion():
        opciones_dia = [f"Hoy ({fecha_hoy.strftime('%d/%m/%Y')} · {nivel_hoy:.2f} m real)"] + [
            f"{row['fecha_objetivo']} (+{row['horizonte_dias']}d · {row['nivel_estimado_m']:.2f} m est.)"
            for _, row in df_proj_vista.iterrows()
        ]
        dia_mapa = st.select_slider("Deslizá para simular el avance por día:", options=opciones_dia, value=opciones_dia[0])
        if dia_mapa == opciones_dia[0]:
            renderizar_mapa_concepcion(df_hist, nivel_hoy, f"Hoy {fecha_hoy.strftime('%d/%m/%Y')}", tema)
        else:
            idx_sel = opciones_dia.index(dia_mapa) - 1
            fila_sel = df_proj_vista.iloc[idx_sel]
            renderizar_mapa_concepcion(
                df_hist,
                float(fila_sel["nivel_estimado_m"]),
                f"Proyección {fila_sel['fecha_objetivo']} (+{fila_sel['horizonte_dias']}d)",
                tema,
            )

    fragmento_mapa_concepcion()

with tab_cuenca:
    st.markdown("##### Comportamiento Hidrológico de la Cuenca (Ordenado de Norte a Sur · Últimos 14 días)")
    estaciones_norte_sur = [
        "ladario", "bahia_negra", "fuerte_olimpo",
        "puerto_murtinho", "isla_margarita", "vallemi",
        "rio_ypane", "rosario", "asuncion", "paso_de_patria",
    ]
    cols_cuenca = st.columns(3)
    idx_card = 0
    for col in estaciones_norte_sur:
        if col in df_hist.columns and not df_hist[col].dropna().empty:
            s_est = df_hist[col].dropna()
            val_e = float(s_est.iloc[-1])
            var_e = (val_e - float(s_est.iloc[-2])) * 100 if len(s_est) >= 2 else 0.0
            nombre_est, sub_est = motor.INFO_ESTACIONES.get(col, (col, ""))
            fecha_parte_est = meta.get("dmh_fechas_por_estacion", {}).get(col, "")
            c_var = tema["danger"] if var_e > 0 else (tema["success"] if var_e < 0 else tema["text_soft"])
            bg_var = tema["danger_soft"] if var_e > 0 else (tema["success_soft"] if var_e < 0 else tema["bg_subtle"])
            spark_color = tema["danger"] if var_e > 15 else tema["accent"]
            spark_svg = construir_sparkline_svg(s_est.tail(14).tolist(), spark_color)
            with cols_cuenca[idx_card % 3]:
                st.markdown(f"""
<div class="mh-station-card">
    <div style="min-width:0;">
        <div style="display:flex; align-items:center; gap:8px; flex-wrap:wrap;">
            <span style="font-size:14px; font-weight:700; color:{tema['text_main']};">{nombre_est}</span>
            <span class="mh-pill tabular" style="background:{bg_var}; color:{c_var};">{var_e:+.0f} cm</span>
        </div>
        <div class="tabular" style="font-size:24px; font-weight:800; margin:5px 0 2px 0; color:{tema['text_main']};">{val_e:.2f} m</div>
        <div style="font-size:11.5px; color:{tema['text_soft']};">{sub_est}{f' · {fecha_parte_est}' if fecha_parte_est else ''}</div>
    </div>
    {spark_svg}
</div>""", unsafe_allow_html=True)
            idx_card += 1

    st.write("")
    cols_graf = [c for c in ["concepcion", "vallemi", "isla_margarita", "fuerte_olimpo", "rosario", "asuncion"] if c in df_hist.columns]
    df_cuenca_90 = df_hist[cols_graf].tail(90).reset_index()
    fig_cuenca = px.line(
        df_cuenca_90, x="fecha", y=cols_graf,
        labels={"fecha": "Fecha", "value": "Altura (m)", "variable": "Estación"},
        template=tema["plotly_template"],
    )
    fig_cuenca.update_layout(
        paper_bgcolor=tema["bg_card"],
        plot_bgcolor=tema["bg_card"],
        font=dict(color=tema["text_main"], family="Inter, sans-serif"),
        xaxis=dict(gridcolor=tema["grid_color"]),
        yaxis=dict(gridcolor=tema["grid_color"]),
        height=400,
        hovermode="x unified",
        title="Comparativa Histórica de Cuenca (Últimos 90 días)",
    )
    st.plotly_chart(fig_cuenca, use_container_width=True)

with tab_tabla:
    tabla_mostrar = df_proj_vista[[
        "fecha_objetivo", "horizonte_dias", "nivel_estimado_m",
        "escenario_conservador_p10_m", "escenario_critico_p90_m", "mae_cm", "skill_score_pct",
    ]].copy()
    tabla_mostrar.columns = ["Fecha", "Días", "Estimado (m)", "Conservador P10 (m)", "Crítico P90 (m)", "Margen MAE (cm)", "Mejora vs Base (%)"]
    st.dataframe(
        tabla_mostrar,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Estimado (m)": st.column_config.NumberColumn(format="%.2f m"),
            "Conservador P10 (m)": st.column_config.NumberColumn(format="%.2f m"),
            "Crítico P90 (m)": st.column_config.NumberColumn(format="%.2f m"),
            "Margen MAE (cm)": st.column_config.NumberColumn(format="±%.1f cm"),
            "Mejora vs Base (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f %%"),
        },
    )
    st.download_button(
        label="Descargar proyección en CSV",
        data=tabla_mostrar.to_csv(index=False).encode("utf-8"),
        file_name=f"proyeccion_concepcion_{fecha_hoy.strftime('%Y%m%d')}.csv",
        mime="text/csv",
    )

with tab_tecnico:
    col_m1, col_m2 = st.columns(2)
    with col_m1:
        st.markdown("##### Calibración del Ensamble (Objetivo L1 / MAE)")
        if hp_cfg:
            filas_hp = [{
                "Tramo": grupo,
                "MAE Ridge (cm)": datos.get("cv_mae_ridge_cm"),
                "MAE XGBoost (cm)": datos.get("cv_mae_gb_cm"),
                "MAE Ensamble (cm)": datos.get("cv_mae_ensamble_cm"),
                "Balance Ridge/XGB": f"{datos.get('peso_ridge', 0):.0%} / {datos.get('peso_gb', 0):.0%}",
            } for grupo, datos in hp_cfg.items()]
            st.dataframe(pd.DataFrame(filas_hp), use_container_width=True, hide_index=True)
        else:
            st.info("Podés recalibrar los hiperparámetros desde el menú lateral izquierdo.")

    with col_m2:
        st.markdown("##### Auditoría en Vivo (Pronósticos vs Realidad)")
        if not df_aud.empty:
            resumen_aud = (
                df_aud.groupby("horizonte_dias")["error_abs_cm"]
                .agg(["count", "mean"])
                .reset_index()
                .rename(columns={"horizonte_dias": "Horizonte (días)", "count": "Evaluaciones", "mean": "MAE Real (cm)"})
            )
            resumen_aud["MAE Real (cm)"] = resumen_aud["MAE Real (cm)"].round(1)
            st.dataframe(resumen_aud, use_container_width=True, hide_index=True)
        else:
            st.info("A partir de mañana aparecerá aquí el error real verificado contra los nuevos partes de la DMH.")
