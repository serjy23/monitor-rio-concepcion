#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tablero Web Interactivo — Monitor Hidrológico de Concepción (v5.3)
Sin hexágonos aproximados, capa satelital Sentinel-1 SAR opcional,
selector Calles/Satélite (Esri), 15 puntos clave, lectura manual COE,
alerta de coronamiento de muro (~9,00 m), clima en vivo, sparklines y noticias.
"""

from datetime import datetime
import html
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.express as px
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
    page_title="Monitor Hidrológico · Concepción",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

ZONA_PY = ZoneInfo("America/Asuncion")
COORD_CONCEPCION = (-23.40, -57.43)
COTA_CORONAMIENTO_MURO = 9.00

TEMAS = {
    "Claro": {
        "es_oscuro": False, "bg_app": "#F8FAFC", "bg_card": "#FFFFFF", "bg_subtle": "#F1F5F9",
        "bg_input": "#FFFFFF", "border": "#E2E8F0", "text_main": "#0F172A", "text_muted": "#475569",
        "text_soft": "#64748B", "shadow": "0 1px 3px rgba(15,23,42,0.06),0 4px 12px rgba(15,23,42,0.03)",
        "accent": "#2563EB", "accent_soft": "rgba(37,99,235,0.10)", "proj_color": "#DC2626",
        "proj_fill": "rgba(220,38,38,0.13)", "success": "#16A34A", "success_soft": "rgba(22,163,74,0.12)",
        "warning": "#D97706", "warning_soft": "rgba(217,119,6,0.12)", "danger": "#DC2626",
        "danger_soft": "rgba(220,38,38,0.12)", "plotly_template": "plotly_white", "grid_color": "#E2E8F0",
        "hoy_box_bg": "#EFF6FF", "hoy_box_border": "#2563EB", "hoy_box_text": "#1E3A8A",
        "pico_box_bg": "#FEF2F2", "pico_box_border": "#DC2626", "pico_box_text": "#991B1B",
        "sidebar_bg": "#FFFFFF", "map_style": "open-street-map",
    },
    "Oscuro": {
        "es_oscuro": True, "bg_app": "#0B1120", "bg_card": "#131C31", "bg_subtle": "#1E293B",
        "bg_input": "#172036", "border": "#26334D", "text_main": "#F1F5F9", "text_muted": "#CBD5E1",
        "text_soft": "#94A3B8", "shadow": "0 4px 16px rgba(0,0,0,0.38)",
        "accent": "#38BDF8", "accent_soft": "rgba(56,189,248,0.14)", "proj_color": "#FB7185",
        "proj_fill": "rgba(251,113,133,0.18)", "success": "#22C55E", "success_soft": "rgba(34,197,94,0.15)",
        "warning": "#F59E0B", "warning_soft": "rgba(245,158,11,0.15)", "danger": "#FB7185",
        "danger_soft": "rgba(251,113,133,0.16)", "plotly_template": "plotly_dark", "grid_color": "#1E293B",
        "hoy_box_bg": "#0F2942", "hoy_box_border": "#38BDF8", "hoy_box_text": "#E0F2FE",
        "pico_box_bg": "#3B1219", "pico_box_border": "#FB7185", "pico_box_text": "#FFE4E6",
        "sidebar_bg": "#0F172A", "map_style": "carto-darkmatter",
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


def aplicar_estilos_tema(t: dict):
    btn_txt = "#082F49" if t["es_oscuro"] else "#FFFFFF"
    st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root {{
    --mh-bg:{t['bg_app']}; --mh-card:{t['bg_card']}; --mh-subtle:{t['bg_subtle']};
    --mh-border:{t['border']}; --mh-text:{t['text_main']}; --mh-muted:{t['text_muted']};
    --mh-soft:{t['text_soft']}; --mh-accent:{t['accent']}; --mh-accent-soft:{t['accent_soft']};
    --mh-danger:{t['danger']}; --mh-danger-soft:{t['danger_soft']};
    --mh-warning:{t['warning']}; --mh-warning-soft:{t['warning_soft']};
    --mh-success:{t['success']}; --mh-success-soft:{t['success_soft']};
}}
html, body, .stApp {{ font-family:'Inter',-apple-system,sans-serif; background:var(--mh-bg); color:var(--mh-text); }}
.stApp p,.stApp li,.stApp label,.stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp h5 {{ color:var(--mh-text); }}
section[data-testid="stSidebar"] {{ background:{t['sidebar_bg']}; border-right:1px solid var(--mh-border); }}
header[data-testid="stHeader"] {{ background:transparent; }}
.block-container {{ padding-top:1.4rem; padding-bottom:2.5rem; max-width:1280px; }}
.stSelectbox [data-baseweb="select"]>div,.stMultiSelect [data-baseweb="select"]>div {{ background:{t['bg_input']}; border-color:var(--mh-border); color:var(--mh-text); }}
.stButton>button {{ border-radius:10px; border:1px solid var(--mh-border); background:var(--mh-card); color:var(--mh-text); font-weight:600; }}
.stButton>button[kind="primary"] {{ background:var(--mh-accent); border-color:var(--mh-accent); color:{btn_txt}; }}
.stTabs [data-baseweb="tab-list"] {{ gap:6px; background:var(--mh-subtle); padding:5px; border-radius:12px; border:1px solid var(--mh-border); flex-wrap:wrap; }}
.stTabs [data-baseweb="tab"] {{ border-radius:8px; padding:8px 13px; font-weight:600; font-size:13px; color:var(--mh-muted); }}
.stTabs [aria-selected="true"] {{ background:var(--mh-card)!important; color:var(--mh-text)!important; box-shadow:0 1px 4px rgba(0,0,0,0.10); }}
.tabular {{ font-variant-numeric:tabular-nums; }}
.mh-telemetry-grid {{ display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:10px; margin:10px 0 14px 0; }}
@media (max-width:900px) {{ .mh-telemetry-grid {{ grid-template-columns:repeat(2,minmax(0,1fr)); }} }}
.mh-telemetry-chip {{ background:var(--mh-card); border:1px solid var(--mh-border); border-radius:10px; padding:8px 12px; font-size:12px; color:var(--mh-soft); box-shadow:{t['shadow']}; }}
.mh-telemetry-chip strong {{ color:var(--mh-text); font-weight:600; }}
.mh-card {{ background:var(--mh-card); border:1px solid var(--mh-border); border-radius:16px; padding:16px 18px; box-shadow:{t['shadow']}; }}
.mh-kpi-label {{ font-size:11px; font-weight:700; text-transform:uppercase; letter-spacing:0.05em; color:var(--mh-soft); }}
.mh-kpi-value {{ font-size:30px; font-weight:800; letter-spacing:-0.02em; line-height:1.15; margin-top:6px; color:var(--mh-text); }}
.mh-kpi-sub {{ font-size:12.5px; color:var(--mh-muted); margin-top:6px; }}
.mh-pill {{ display:inline-flex; align-items:center; gap:6px; padding:3px 10px; border-radius:999px; font-size:12px; font-weight:700; }}
.mh-pulse {{ width:8px; height:8px; border-radius:999px; display:inline-block; animation:mh-p 2s infinite; }}
@keyframes mh-p {{ 0%,100%{{opacity:1;transform:scale(1);}} 50%{{opacity:.45;transform:scale(1.3);}} }}
.mh-summary {{ background:var(--mh-card); border:1px solid var(--mh-border); border-left:4px solid var(--mh-accent); border-radius:14px; padding:16px 18px; font-size:13.8px; line-height:1.58; color:var(--mh-text); margin-bottom:14px; box-shadow:{t['shadow']}; }}
.mh-station-card {{ background:var(--mh-card); border:1px solid var(--mh-border); border-radius:14px; padding:14px 16px; box-shadow:{t['shadow']}; display:flex; align-items:center; justify-content:space-between; gap:12px; margin-bottom:10px; }}
.mh-news-card {{ background:var(--mh-card); border:1px solid var(--mh-border); border-radius:12px; padding:13px 15px; margin-bottom:10px; box-shadow:{t['shadow']}; }}
.mh-news-card a {{ color:var(--mh-text); font-size:14px; font-weight:700; text-decoration:none; line-height:1.35; }}
.mh-news-card a:hover {{ color:var(--mh-accent); text-decoration:underline; }}
.mh-action-card {{ border-radius:12px; padding:12px 14px; margin-bottom:10px; border:1px solid var(--mh-border); }}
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
def cargar_noticias_locales(dias_max: int = 4) -> dict:
    ruta_json = getattr(motor, "ARCHIVO_NOTICIAS", Path("datos_rio_concepcion/noticias_locales.json"))
    if TIENE_NOTICIAS:
        datos = mod_noticias.obtener_noticias_y_acciones(dias_max=dias_max, limite=12)
        if datos.get("noticias"):
            return datos
    if ruta_json.exists():
        try:
            return json.loads(ruta_json.read_text(encoding="utf-8"))
        except Exception:
            pass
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


def renderizar_gauge_hidrologico(nivel_hoy: float, nivel_pico: float, fecha_pico: str, t: dict):
    escala_max = max(9.50, float(np.ceil((max(nivel_hoy, nivel_pico) + 0.35) * 2.0) / 2.0))
    pct_hoy = min(97.0, max(3.0, (nivel_hoy / escala_max) * 100.0))
    pct_pico = min(97.0, max(3.0, (nivel_pico / escala_max) * 100.0))
    w1, w2, w3, w4 = (5.50 / escala_max) * 100, (1.00 / escala_max) * 100, (0.63 / escala_max) * 100, (0.87 / escala_max) * 100
    w5 = max(0.0, 100.0 - (w1 + w2 + w3 + w4))
    aviso = (f"Pico estimado: <b>{nivel_pico:.2f} m</b> ({fecha_pico})"
             if nivel_pico < motor.UMBRAL_BARRERA_8M
             else f"<span style='color:{t['danger']};font-weight:700;'>Supera barrera 8,00 m · Pico {nivel_pico:.2f} m ({fecha_pico})</span>")
    st.markdown(f"""
<div class="mh-card" style="margin-bottom:14px;">
  <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;margin-bottom:10px;">
    <span class="mh-kpi-label">Escala de Riesgo Hidrológico · Concepción (0,00 m – {escala_max:.2f} m)</span>
    <span style="font-size:12.5px;color:{t['text_muted']};">{aviso}</span>
  </div>
  <div style="position:relative;padding:26px 0 24px 0;">
    <div style="height:12px;width:100%;border-radius:999px;overflow:hidden;display:flex;background:{t['bg_subtle']};border:1px solid {t['border']};">
      <div style="width:{w1:.2f}%;background:rgba(22,163,74,.72);"></div>
      <div style="width:{w2:.2f}%;background:rgba(234,179,8,.78);"></div>
      <div style="width:{w3:.2f}%;background:rgba(245,158,11,.92);"></div>
      <div style="width:{w4:.2f}%;background:rgba(239,68,68,.85);"></div>
      <div style="width:{w5:.2f}%;background:#DC2626;"></div>
    </div>
    <div style="position:absolute;left:{pct_hoy:.2f}%;top:0;transform:translateX(-50%);display:flex;flex-direction:column;align-items:center;">
      <span class="tabular" style="background:{t['text_main']};color:{t['bg_card']};font-size:11px;font-weight:700;padding:2px 7px;border-radius:6px;white-space:nowrap;">HOY {nivel_hoy:.2f} m</span>
      <div style="width:2px;height:18px;background:{t['text_main']};"></div>
    </div>
    <div style="position:absolute;left:{pct_pico:.2f}%;top:24px;transform:translateX(-50%);display:flex;flex-direction:column;align-items:center;">
      <div style="width:12px;height:12px;border-radius:999px;background:{t['accent']};border:2px solid {t['bg_card']};box-shadow:0 1px 4px rgba(0,0,0,.3);"></div>
      <span class="tabular" style="margin-top:16px;background:{t['accent_soft']};color:{t['accent']};border:1px solid {t['accent']}55;font-size:11px;font-weight:700;padding:1px 6px;border-radius:6px;white-space:nowrap;">Pico {nivel_pico:.2f} m</span>
    </div>
    <div class="tabular" style="position:relative;height:16px;margin-top:6px;font-size:11px;color:{t['text_soft']};">
      <span style="position:absolute;left:{w1:.2f}%;transform:translateX(-50%);">5,50</span>
      <span style="position:absolute;left:{(6.50/escala_max)*100:.2f}%;transform:translateX(-50%);">6,50</span>
      <span style="position:absolute;left:{(7.13/escala_max)*100:.2f}%;transform:translateX(-50%);">7,13</span>
      <span style="position:absolute;left:{(8.00/escala_max)*100:.2f}%;transform:translateX(-50%);color:{t['danger']};font-weight:700;">8,00</span>
      <span style="position:absolute;left:{(8.66/escala_max)*100:.2f}%;transform:translateX(-50%);">8,66</span>
      <span style="position:absolute;left:{(COTA_CORONAMIENTO_MURO/escala_max)*100:.2f}%;transform:translateX(-50%);color:{t['danger']};">9,00</span>
    </div>
  </div>
</div>""", unsafe_allow_html=True)


def renderizar_informe_descriptivo(df_hist, df_proj, nivel_hoy, var_hoy_cm, fecha_hoy, meta, noticias_pkg, tema):
    l24, l48, m1, m3 = obtener_lluvia_efectiva(df_hist, meta)
    rp = calcular_riesgo_pluvial_seguro(l24, m1, m3, nivel_hoy)
    c_rp, bg_rp = tema[rp["color_key"]], tema[f"{rp['color_key']}_soft"]
    dif_rec = (nivel_hoy - motor.RECORD_HISTORICO_1992) * 100
    if dif_rec > 0:
        est_rec = f"<b>SUPERÓ el récord de mayo de 1992 ({motor.RECORD_HISTORICO_1992:.2f} m) por {dif_rec:.0f} cm</b>."
    elif dif_rec == 0:
        est_rec = f"<b>IGUALÓ el récord de mayo de 1992 ({motor.RECORD_HISTORICO_1992:.2f} m)</b>."
    else:
        est_rec = f"se ubica a <b>{abs(dif_rec):.0f} cm del récord de 1992 ({motor.RECORD_HISTORICO_1992:.2f} m)</b>."

    det_int = f" (picos de <b>{m1:.1f} mm/h</b> y <b>{m3:.1f} mm/3h</b>)" if (m1 > 0 or m3 > 0) else ""
    if l24 >= 100:
        diag_lluvia = (f"<b>Colapso pluvial urbano severo ({l24:.1f} mm/24h · {l48:.1f} mm/48h){det_int}:</b> "
                       "el río bloquea la salida de los arroyos <b>Calaverita</b> (norte), <b>Guasu</b> y <b>Zanja León</b> (sur), "
                       "causando anegamientos bruscos incluso lejos de la ribera.")
    elif l24 >= 40:
        diag_lluvia = (f"<b>Presión pluvial elevada ({l24:.1f} mm/24h · {l48:.1f} mm/48h){det_int}:</b> "
                       "los suelos saturados frenan el drenaje en zonas bajas y dependen del bombeo.")
    else:
        diag_lluvia = (f"<b>Lluvia local baja o moderada ({l24:.1f} mm/24h · {l48:.1f} mm/48h):</b> "
                       "la tendencia responde principalmente al tránsito fluvial desde el norte.")

    partes_c = []
    for col, nom in [("vallemi", "Vallemí"), ("isla_margarita", "Isla Margarita"), ("rosario", "Rosario"), ("asuncion", "Asunción")]:
        if col in df_hist.columns and df_hist[col].dropna().shape[0] >= 2:
            s = df_hist[col].dropna()
            va = float(s.iloc[-1])
            partes_c.append(f"<b>{nom}:</b> {va:.2f} m ({(va - float(s.iloc[-2]))*100:+.0f} cm)")
    txt_c = " · ".join(partes_c) if partes_c else "Sin datos recientes."

    idx_p = df_proj["nivel_estimado_m"].idxmax()
    n_pico = float(df_proj.loc[idx_p, "nivel_estimado_m"])
    f_pico = pd.to_datetime(df_proj.loc[idx_p, "fecha_objetivo"]).strftime("%d/%m/%Y")
    mae_3d = float(df_proj.loc[df_proj["horizonte_dias"] <= 3, "mae_cm"].mean())
    mae_7d = float(df_proj.loc[df_proj["horizonte_dias"].between(4, 7), "mae_cm"].mean())
    mc_txt = ""
    if "mae_crecida_cm" in df_proj.columns and df_proj["mae_crecida_cm"].notna().any():
        val_mc = float(df_proj.loc[df_proj["horizonte_dias"] <= 7, "mae_crecida_cm"].dropna().mean())
        mc_txt = f" (en crecidas ≥ 6,50 m: <b>±{val_mc:.1f} cm</b>)"

    aviso_muro = ""
    if nivel_hoy >= COTA_CORONAMIENTO_MURO:
        aviso_muro = (f"<div style='margin-top:8px;padding:9px 12px;border-radius:8px;background:{tema['danger_soft']};border:1px solid {tema['danger']}55;font-size:13px;'>"
                      f"<b>⚠️ Régimen de sobrepaso de muro (≥ {COTA_CORONAMIENTO_MURO:.2f} m):</b> el agua rebasa la defensa física; la expansión hacia barrios bajos es no lineal. Priorizar avisos del COE y la DMH.</div>")

    reg_ext = bool(df_proj["regimen_extremo"].iloc[0]) if "regimen_extremo" in df_proj.columns else (nivel_hoy >= 8.30)
    aviso_ext = (f"<div style='margin-top:8px;padding:8px 11px;border-radius:8px;background:{tema['warning_soft']};border:1px solid {tema['warning']}44;font-size:12.8px;'>"
                 "<b>Nota técnica (régimen récord):</b> se activa mezcla con el submodelo de deltas puros y banda superior P90 ampliada.</div>"
                 if (reg_ext or nivel_hoy >= 8.30) else "")

    acc_alta = [a for a in (noticias_pkg.get("acciones") or []) if a.get("prioridad") == "Alta"][:2]
    b_not = ""
    if acc_alta:
        li = "".join(f"<li><b>{html.escape(a['categoria'])}:</b> {html.escape(a['accion'])}</li>" for a in acc_alta)
        b_not = f"<div style='margin-top:8px;padding-top:8px;border-top:1px solid {tema['border']};font-size:13px;'><b>Prioridades en noticias locales:</b><ul style='margin:4px 0 0 18px;padding:0;'>{li}</ul></div>"

    st.markdown(f"""
<div class="mh-summary">
  <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;margin-bottom:8px;">
    <span style="font-size:15.5px;font-weight:800;">Informe Descriptivo de la Situación ({fecha_hoy.strftime('%d/%m/%Y')})</span>
    <span class="mh-pill tabular" style="background:{bg_rp};color:{c_rp};border:1px solid {c_rp}44;">Riesgo pluvial urbano: {rp['nivel']} ({rp['score']}/100)</span>
  </div>
  <p style="margin:0 0 6px 0;"><b>1. Río Paraguay en Concepción:</b> registra <b>{nivel_hoy:.2f} m</b> ({var_hoy_cm:+.0f} cm / 24h) y {est_rec}</p>
  <p style="margin:0 0 6px 0;"><b>2. Impacto pluvial en barrios:</b> {diag_lluvia}</p>
  <p style="margin:0 0 6px 0;"><b>3. Cuenca:</b> {txt_c}.</p>
  <p style="margin:0;"><b>4. Proyección y margen:</b> pico estimado de <b>{n_pico:.2f} m</b> hacia el <b>{f_pico}</b> · MAE <b>±{mae_3d:.1f} cm</b> (1–3d) y <b>±{mae_7d:.1f} cm</b> (4–7d){mc_txt}.</p>
  {aviso_muro}{aviso_ext}{b_not}
</div>""", unsafe_allow_html=True)


def construir_sparkline_svg(valores: list, color: str) -> str:
    if len(valores) < 2:
        return ""
    vmin, vmax = min(valores), max(valores)
    span = max(0.08, vmax - vmin)
    pts = " ".join(f"{(i/(len(valores)-1))*112:.1f},{30-((v-vmin)/span)*24:.1f}" for i, v in enumerate(valores))
    return f'<svg width="112" height="34" viewBox="0 0 112 34" style="flex-shrink:0;"><polyline fill="none" stroke="{color}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" points="{pts}"/></svg>'


def construir_grafico_adaptativo(df_hist: pd.DataFrame, df_proj: pd.DataFrame, t: dict, dias_historia: int = 45) -> go.Figure:
    s_real = df_hist["concepcion"].dropna().tail(dias_historia)
    f_hoy, n_hoy = s_real.index[-1], float(s_real.iloc[-1])
    v_hoy = (n_hoy - float(s_real.iloc[-2])) * 100 if len(s_real) >= 2 else 0.0
    f_proj = pd.to_datetime(df_proj["fecha_objetivo"])
    idx_p = df_proj["nivel_estimado_m"].idxmax()
    f_pico, n_pico = pd.to_datetime(df_proj.loc[idx_p, "fecha_objetivo"]), float(df_proj.loc[idx_p, "nivel_estimado_m"])

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=pd.concat([f_proj, f_proj[::-1]]),
        y=pd.concat([df_proj["escenario_critico_p90_m"], df_proj["escenario_conservador_p10_m"][::-1]]),
        fill="toself", fillcolor=t["proj_fill"], line=dict(color="rgba(0,0,0,0)"),
        hoverinfo="skip", name="Rango probable (P10 – P90)",
    ))
    fig.add_trace(go.Scatter(
        x=s_real.index, y=s_real.values, mode="lines+markers", name="Observado (DMH)",
        line=dict(color=t["accent"], width=3.2), marker=dict(size=5, color=t["accent"]),
        hovertemplate="<b>Fecha:</b> %{x|%d/%m/%Y}<br><b>Nivel real:</b> %{y:.2f} m<extra></extra>",
    ))
    cdata = np.vstack([
        np.array([[n_hoy, n_hoy, 0.0, 0]]),
        np.stack([df_proj["escenario_conservador_p10_m"], df_proj["escenario_critico_p90_m"], df_proj["mae_cm"], df_proj["horizonte_dias"]], axis=-1),
    ])
    fig.add_trace(go.Scatter(
        x=pd.concat([pd.Series([f_hoy]), f_proj]),
        y=pd.concat([pd.Series([n_hoy]), df_proj["nivel_estimado_m"]]),
        mode="lines+markers", name="Proyección (15 días)",
        line=dict(color=t["proj_color"], width=3, dash="dash"), marker=dict(size=7, color=t["proj_color"]),
        customdata=cdata,
        hovertemplate="<b>Fecha:</b> %{x|%d/%m/%Y} (+%{customdata[3]}d)<br><b>Estimado:</b> %{y:.2f} m<br><b>P10–P90:</b> %{customdata[0]:.2f}–%{customdata[1]:.2f} m<br><b>MAE:</b> ±%{customdata[2]:.1f} cm<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=[f_hoy], y=[n_hoy], mode="markers", name=f"HOY ({f_hoy.strftime('%d/%m')}): {n_hoy:.2f} m",
        marker=dict(size=13, color=t["accent"], line=dict(width=3, color=t["bg_card"])),
        hovertemplate=f"<b>HOY ({f_hoy.strftime('%d/%m/%Y')})</b><br>{n_hoy:.2f} m ({v_hoy:+.0f} cm)<extra></extra>",
    ))
    fig.add_vline(x=f_hoy, line_width=1.5, line_dash="dot", line_color=t["accent"])
    fig.add_hline(y=motor.UMBRAL_DESASTRE, line_dash="dashdot", line_color=t["warning"], line_width=1.3, annotation_text=f"Desastre ({motor.UMBRAL_DESASTRE:.2f} m)", annotation_position="top left", annotation_font_color=t["warning"])
    fig.add_hline(y=motor.UMBRAL_BARRERA_8M, line_dash="dot", line_color=t["proj_color"], line_width=1.4, annotation_text=f"Barrera ({motor.UMBRAL_BARRERA_8M:.2f} m)", annotation_position="top left", annotation_font_color=t["proj_color"])
    fig.add_hline(y=motor.RECORD_HISTORICO_1992, line_dash="dash", line_color=t["text_soft"], line_width=1.2, annotation_text=f"Récord 1992 ({motor.RECORD_HISTORICO_1992:.2f} m)", annotation_position="top left", annotation_font_color=t["text_soft"])
    fig.add_hline(y=COTA_CORONAMIENTO_MURO, line_dash="dash", line_color=t["danger"], line_width=1.6, annotation_text=f"Coronamiento Muro (~{COTA_CORONAMIENTO_MURO:.2f} m)", annotation_position="bottom left", annotation_font_color=t["danger"])
    fig.add_annotation(x=f_hoy, y=n_hoy, text=f"<b>HOY ({f_hoy.strftime('%d/%m')}): {n_hoy:.2f} m ({v_hoy:+.0f} cm)</b>", showarrow=True, arrowhead=2, ax=-95, ay=-42, bgcolor=t["hoy_box_bg"], bordercolor=t["hoy_box_border"], borderwidth=1.5, borderpad=6, font=dict(color=t["hoy_box_text"], size=12))
    fig.add_annotation(x=f_pico, y=n_pico, text=f"<b>Pico est. ({f_pico.strftime('%d/%m')}): {n_pico:.2f} m</b>", showarrow=True, arrowhead=2, ax=0, ay=-38, bgcolor=t["pico_box_bg"], bordercolor=t["pico_box_border"], borderwidth=1.4, borderpad=5, font=dict(color=t["pico_box_text"], size=11.5))
    fig.update_layout(
        template=t["plotly_template"], paper_bgcolor=t["bg_card"], plot_bgcolor=t["bg_card"],
        font=dict(color=t["text_main"], family="Inter, sans-serif"),
        xaxis=dict(title="Fecha", gridcolor=t["grid_color"], tickformat="%d/%m"),
        yaxis=dict(title="Altura del río (metros)", gridcolor=t["grid_color"]),
        hovermode="x unified", height=490,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=52, r=20, t=55, b=40),
    )
    return fig


def renderizar_mapa_concepcion(df_hist: pd.DataFrame, meta: dict, nivel_evaluado: float, etiqueta_fecha: str, tema: dict):
    _, lluvia_48h, _, _ = obtener_lluvia_efectiva(df_hist, meta)
    ajuste = min(0.85, max(0.0, (lluvia_48h - 40.0) / 140.0))

    geojson_sat = cargar_geojson_satelital()
    col_ctrl1, col_ctrl2 = st.columns([2.2, 1.3])
    with col_ctrl1:
        mostrar_sat = False
        if geojson_sat and geojson_sat.get("features"):
            periodo_ev = geojson_sat.get("metadata", {}).get("periodo_evento", "Reciente")
            mostrar_sat = st.toggle(f"🛰️ Mostrar mancha de agua satelital Sentinel-1 SAR ({periodo_ev})", value=True)
        else:
            st.caption("💡 Subí `datos_rio_concepcion/inundacion_satelital.geojson` para visualizar la mancha de agua real.")
    with col_ctrl2:
        vista_base = st.segmented_control("Fondo del mapa", ["Calles", "Satélite"], default="Calles", label_visibility="collapsed", key="ctrl_fondo_mapa") or "Calles"

    sectores = [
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
    filas = []
    for nom, zona, lat, lon, cota, interno, causa, desc in sectores:
        margen = (cota - (ajuste if interno else 0.0) - nivel_evaluado) * 100
        if margen <= 0:
            est, col, det = "Bajo agua / Impacto directo", "#DC2626", f"Superado por {abs(margen):.0f} cm"
        elif margen <= 45:
            est, col, det = "Alerta alta / Saturación", "#EA580C", f"A {margen:.0f} cm de cota crítica"
        else:
            est, col, det = "Zona alta / Sin desborde", "#16A34A", f"Resguardo de {margen:.0f} cm"
        filas.append({
            "Sector / Barrio": nom, "Ubicación": zona, "lat": lat, "lon": lon,
            "Estado": est, "Causa Principal": causa, "Color": col, "Detalle": det, "Situación Operativa": desc,
        })

    df_m = pd.DataFrame(filas)
    fig_m = go.Figure()
    nuevo = hasattr(go, "Scattermap") and hasattr(go, "Choroplethmap")
    choro = go.Choroplethmap if nuevo else go.Choroplethmapbox
    scat = go.Scattermap if nuevo else go.Scattermapbox

    if mostrar_sat and geojson_sat and geojson_sat.get("features"):
        ids_sat = [f["id"] for f in geojson_sat["features"]]
        fig_m.add_trace(choro(
            geojson=geojson_sat, locations=ids_sat, z=[1] * len(ids_sat), zmin=0, zmax=1, showscale=False,
            colorscale=[[0.0, "rgba(14,165,233,0.50)"], [1.0, "rgba(2,132,199,0.58)"]],
            marker_line_width=0.7, marker_line_color="rgba(125,211,252,0.90)", name="Agua real (Sentinel-1 SAR)", hoverinfo="skip",
        ))

    color_texto = "#FFFFFF" if (vista_base == "Satélite" or tema["es_oscuro"]) else tema["text_main"]
    for eg, grp in df_m.groupby("Estado"):
        fig_m.add_trace(scat(
            lat=grp["lat"], lon=grp["lon"], mode="markers+text", name=eg,
            marker=dict(size=11, color=grp["Color"], opacity=0.95), text=grp["Sector / Barrio"],
            textposition="top center", textfont=dict(size=11, color=color_texto),
            customdata=np.stack([grp["Ubicación"], grp["Causa Principal"], grp["Detalle"], grp["Situación Operativa"]], axis=-1),
            hovertemplate="<b>%{text}</b> (%{customdata[0]})<br><b>Causa:</b> %{customdata[1]}<br><b>Situación:</b> %{customdata[2]}<br><i>%{customdata[3]}</i><extra></extra>",
        ))

    geo_key = "map" if nuevo else "mapbox"
    if vista_base == "Satélite":
        geo_cfg = dict(
            style="white-bg",
            layers=[{
                "below": "traces", "sourcetype": "raster", "sourceattribution": "Esri World Imagery",
                "source": ["https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"],
            }],
            center=dict(lat=-23.402, lon=-57.441), zoom=12.8,
        )
    else:
        geo_cfg = dict(style=tema["map_style"], center=dict(lat=-23.402, lon=-57.441), zoom=12.8)

    fig_m.update_layout(**{
        geo_key: geo_cfg, "margin": dict(l=0, r=0, t=44, b=0), "height": 560,
        "title": f"Mapa Territorial — {etiqueta_fecha} ({nivel_evaluado:.2f} m | Lluvia 48h: {lluvia_48h:.0f} mm)",
        "legend": dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
        "paper_bgcolor": tema["bg_card"], "font": dict(color=tema["text_main"], family="Inter, sans-serif"),
    })
    st.plotly_chart(fig_m, use_container_width=True)
    st.dataframe(df_m[["Sector / Barrio", "Ubicación", "Estado", "Causa Principal", "Detalle", "Situación Operativa"]], use_container_width=True, hide_index=True)


def renderizar_modulo_clima(clima: dict, tema: dict, meta: dict, nivel_hoy: float):
    c_h1, c_h2 = st.columns([3.5, 1])
    with c_h1:
        st.markdown("##### Pronóstico Meteorológico · Concepción (-23.40°, -57.43°)")
        st.caption(f"Open-Meteo (Best Match) · Caché 15 min · Última consulta: {clima.get('_consultado_py', 'Reciente')}")
    with c_h2:
        if st.button("Actualizar clima", use_container_width=True):
            cargar_clima_concepcion_vivo.clear()
            st.rerun()
    if "_error" in clima:
        st.warning(f"Error Open-Meteo: {clima['_error']}")
        return
    cur, hrly, dly = clima.get("current", {}), clima.get("hourly", {}), clima.get("daily", {})
    df_h = pd.DataFrame({
        "hora": pd.to_datetime(hrly.get("time", [])), "lluvia_mm": hrly.get("precipitation", []),
        "prob_pct": hrly.get("precipitation_probability", []),
    })
    ahora = datetime.now(ZONA_PY).replace(tzinfo=None)
    df_hf = df_h[df_h["hora"] >= ahora - pd.Timedelta(hours=1)].head(48).copy()
    l24 = float(df_hf.head(24)["lluvia_mm"].sum()) if not df_hf.empty else 0.0
    m1 = float(df_hf.head(24)["lluvia_mm"].max()) if not df_hf.empty else 0.0
    m3 = float(df_hf.head(24)["lluvia_mm"].rolling(3, min_periods=1).sum().max()) if not df_hf.empty else 0.0
    pmax = float(df_hf.head(24)["prob_pct"].max()) if not df_hf.empty else 0.0
    rf = calcular_riesgo_pluvial_seguro(l24, m1, m3, nivel_hoy)
    dmh = meta.get("dmh_lluvia_auto_conc_mm")
    dmh_txt = f"DMH hoy: {dmh:.1f} mm" if dmh is not None else "DMH: sin dato hoy"

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(f'<div class="mh-card"><div class="mh-kpi-label">Clima Actual</div><div class="mh-kpi-value tabular">{cur.get("temperature_2m",0):.1f} °C</div><div class="mh-kpi-sub">{WMO_DESC.get(int(cur.get("weather_code",0)),"Variable")} · HR {cur.get("relative_humidity_2m",0):.0f}%</div></div>', unsafe_allow_html=True)
    col_l = tema["danger"] if l24 >= 30 else (tema["warning"] if l24 >= 10 else tema["accent"])
    c2.markdown(f'<div class="mh-card"><div class="mh-kpi-label">Lluvia Próx. 24h</div><div class="mh-kpi-value tabular" style="color:{col_l};">{l24:.1f} mm</div><div class="mh-kpi-sub">Pico {m1:.1f} mm/h · Prob. {pmax:.0f}% · {dmh_txt}</div></div>', unsafe_allow_html=True)
    c3.markdown(f'<div class="mh-card"><div class="mh-kpi-label">Viento & Presión</div><div class="mh-kpi-value tabular">{cur.get("wind_speed_10m",0):.0f} km/h {direccion_viento_txt(cur.get("wind_direction_10m",0))}</div><div class="mh-kpi-sub">Presión: {cur.get("surface_pressure",0):.0f} hPa</div></div>', unsafe_allow_html=True)
    c4.markdown(f'<div class="mh-card"><div class="mh-kpi-label">Índice Anegamiento (24h)</div><div class="mh-kpi-value tabular" style="color:{tema[rf["color_key"]]};">{rf["score"]}/100</div><div class="mh-kpi-sub">{rf["nivel"]} · Río {nivel_hoy:.2f} m</div></div>', unsafe_allow_html=True)
    st.write("")
    if not df_hf.empty:
        fig_c = make_subplots(specs=[[{"secondary_y": True}]])
        fig_c.add_trace(go.Bar(x=df_hf["hora"], y=df_hf["lluvia_mm"], name="Lluvia (mm/h)", marker_color=tema["accent"], opacity=0.82), secondary_y=False)
        fig_c.add_trace(go.Scatter(x=df_hf["hora"], y=df_hf["prob_pct"], name="Probabilidad (%)", mode="lines", line=dict(color=tema["warning"], width=2.2, dash="dot")), secondary_y=True)
        fig_c.update_layout(template=tema["plotly_template"], paper_bgcolor=tema["bg_card"], plot_bgcolor=tema["bg_card"], font=dict(color=tema["text_main"]), title="Precipitación Horaria y Probabilidad (48h)", height=340, hovermode="x unified", legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0), margin=dict(l=45, r=45, t=55, b=35))
        fig_c.update_xaxes(gridcolor=tema["grid_color"], tickformat="%d/%m %Hh")
        fig_c.update_yaxes(title_text="Lluvia (mm)", gridcolor=tema["grid_color"], secondary_y=False)
        fig_c.update_yaxes(title_text="Probabilidad (%)", range=[0, 105], showgrid=False, secondary_y=True)
        st.plotly_chart(fig_c, use_container_width=True)
    if dly.get("time"):
        df_d = pd.DataFrame({
            "Fecha": pd.to_datetime(dly["time"]).strftime("%d/%m/%Y"),
            "Condición": [WMO_DESC.get(int(c), "Variable") for c in dly.get("weather_code", [])],
            "Mín (°C)": dly.get("temperature_2m_min", []), "Máx (°C)": dly.get("temperature_2m_max", []),
            "Lluvia (mm)": dly.get("precipitation_sum", []), "Prob. (%)": dly.get("precipitation_probability_max", []),
            "Viento máx (km/h)": dly.get("wind_speed_10m_max", []),
        })
        st.dataframe(df_d, use_container_width=True, hide_index=True, column_config={
            "Mín (°C)": st.column_config.NumberColumn(format="%.1f °C"),
            "Máx (°C)": st.column_config.NumberColumn(format="%.1f °C"),
            "Lluvia (mm)": st.column_config.ProgressColumn(min_value=0, max_value=max(50.0, float(df_d["Lluvia (mm)"].max() or 50.0)), format="%.1f mm"),
        })


def renderizar_tab_noticias(tema: dict):
    c_n1, c_n2 = st.columns([3.5, 1])
    with c_n1:
        dias = st.radio("Ventana:", [2, 4, 7], index=1, format_func=lambda d: f"Últimos {d} días", horizontal=True)
    with c_n2:
        if st.button("Actualizar noticias", use_container_width=True):
            cargar_noticias_locales.clear()
            st.rerun()
    paq = cargar_noticias_locales(dias_max=dias)
    nots, accs = paq.get("noticias", []), paq.get("acciones", [])
    st.caption(f"Sincronizado: {paq.get('actualizado_py', 'N/D')} · Verificá siempre el enlace original antes de reenviar.")
    ca, cn = st.columns([1.05, 1.35])
    with ca:
        st.markdown("##### Acciones sugeridas")
        if not accs:
            st.info("Sin alertas críticas nuevas en titulares.")
        for a in accs:
            b, f = (tema["danger"], tema["danger_soft"]) if a["prioridad"] == "Alta" else ((tema["warning"], tema["warning_soft"]) if a["prioridad"] == "Media" else (tema["accent"], tema["accent_soft"]))
            st.markdown(f'<div class="mh-action-card" style="background:{f};border-left:4px solid {b};"><div style="font-size:13px;font-weight:700;margin-bottom:4px;">{html.escape(a["categoria"])} · Prioridad {html.escape(a["prioridad"])}</div><div style="font-size:13.5px;line-height:1.45;">{html.escape(a["accion"])}</div><div style="font-size:11.5px;opacity:.8;margin-top:6px;"><i>{html.escape(a["fuente"])}: {html.escape(a["disparado_por"])}</i></div></div>', unsafe_allow_html=True)
    with cn:
        st.markdown("##### Titulares recientes · Concepción y cuenca")
        if not nots:
            st.warning("No se pudieron cargar titulares ahora. Verificá `noticias_concepcion.py` o reintentá luego.")
        for n in nots:
            tags = " · ".join(html.escape(t) for t in (n.get("etiquetas") or []))
            t_html = f"<div style='font-size:11px;color:{tema['accent']};font-weight:600;margin-top:5px;'>{tags}</div>" if tags else ""
            st.markdown(f'<div class="mh-news-card"><a href="{html.escape(n.get("link",""),quote=True)}" target="_blank" rel="noopener noreferrer">{html.escape(n.get("titulo","Sin título"))}</a><div style="font-size:12px;color:{tema["text_soft"]};margin-top:4px;">{html.escape(n.get("fuente",""))} · {html.escape(n.get("fecha_txt",""))}</div>{t_html}</div>', unsafe_allow_html=True)


# ==============================================================================
# INICIO DE LA APLICACIÓN
# ==============================================================================
if "tema_nombre" not in st.session_state:
    st.session_state["tema_nombre"] = "Claro"

with st.sidebar:
    st.subheader("Administración del Modelo")
    if st.button("Actualizar datos DMH ahora", use_container_width=True, type="primary"):
        with st.spinner("Actualizando DMH, clima y modelo..."):
            motor.main(forzar_tuning=False)
            st.cache_data.clear()
            st.rerun()
    if st.button("Recalibrar hiperparámetros (MAE)", use_container_width=True):
        with st.spinner("Optimizando ensamble L1..."):
            motor.main(forzar_tuning=True)
            st.cache_data.clear()
            st.rerun()
    st.divider()
    st.markdown("**Lectura rápida de emergencia (COE / Puerto)**")
    usar_override = st.toggle("Usar lectura manual en tiempo real", value=False, key="toggle_coe")
    nivel_coe = st.number_input("Altura actual reportada (m)", min_value=0.0, max_value=12.0, value=9.05, step=0.01, format="%.2f", disabled=not usar_override, key="input_coe_m")
    st.divider()
    st.markdown("**Variables activas (v5.3):**\n- 10 estaciones DMH + Ypané\n- Subcuencas Aquidabán y Apa\n- Lluvia horaria 1h / 3h / 6h\n- Humedad del suelo (0–28 cm) y ET0\n- Laminación (> 6,80 m) + deltas puros\n- Sobrepaso de muro (~9,00 m)\n- Capa satelital Sentinel-1 SAR (GeoJSON)")

col_tit, col_top = st.columns([3.0, 1.5])
with col_top:
    sel_t = st.segmented_control("Apariencia", ["Claro", "Oscuro"], default=st.session_state["tema_nombre"], label_visibility="collapsed", key="ctrl_tema")
    if sel_t in TEMAS:
        st.session_state["tema_nombre"] = sel_t
tema = TEMAS[st.session_state["tema_nombre"]]
aplicar_estilos_tema(tema)

df_hist, df_proj, df_aud, hp_cfg, meta = cargar_datos_tablero()
clima_vivo = cargar_clima_concepcion_vivo()
noticias_pkg = cargar_noticias_locales(dias_max=4)

s_conc = df_hist["concepcion"].dropna()
f_hoy, n_hoy = s_conc.index[-1], float(s_conc.iloc[-1])
v_hoy = (n_hoy - float(s_conc.iloc[-2])) * 100 if len(s_conc) >= 2 else 0.0

if st.session_state.get("toggle_coe", False):
    n_prev = n_hoy
    n_hoy = float(st.session_state.get("input_coe_m", n_hoy))
    v_hoy = (n_hoy - n_prev) * 100

if n_hoy >= COTA_CORONAMIENTO_MURO:
    b_txt, b_bg, b_fg = "SOBREPASO DE MURO (≥ 9,00 m)", tema["danger_soft"], tema["danger"]
elif n_hoy >= motor.UMBRAL_DESASTRE:
    b_txt, b_bg, b_fg = "NIVEL DE DESASTRE (≥ 7,13 m)", tema["danger_soft"], tema["danger"]
elif n_hoy >= motor.UMBRAL_CRITICO:
    b_txt, b_bg, b_fg = "NIVEL CRÍTICO (≥ 6,50 m)", tema["warning_soft"], tema["warning"]
elif n_hoy >= motor.UMBRAL_ALERTA:
    b_txt, b_bg, b_fg = "NIVEL DE ALERTA (≥ 5,50 m)", tema["warning_soft"], tema["warning"]
else:
    b_txt, b_bg, b_fg = "NIVEL NORMAL", tema["success_soft"], tema["success"]

with col_tit:
    st.markdown(f"""
<div style="display:flex;flex-wrap:wrap;align-items:center;gap:12px;margin-bottom:4px;">
  <span style="font-size:26px;font-weight:800;letter-spacing:-0.02em;">🌊 Monitor Hidrológico · Concepción</span>
  <span class="mh-pill" style="background:{b_bg};color:{b_fg};border:1px solid {b_fg}44;"><span class="mh-pulse" style="background:{b_fg};"></span>{b_txt}</span>
</div>
<div style="font-size:13px;color:{tema['text_soft']};">Cuenca del Río Paraguay · <b>{len(df_hist):,} días</b> reales · Ensamble L1 (Huber + XGBoost + HistGB)</div>
    """, unsafe_allow_html=True)

_, l48_bar, _, _ = obtener_lluvia_efectiva(df_hist, meta)
temp_bar = f"{clima_vivo['current']['temperature_2m']:.1f} °C" if "current" in clima_vivo and "temperature_2m" in clima_vivo["current"] else "N/D"
st.markdown(f"""
<div class="mh-telemetry-grid">
  <div class="mh-telemetry-chip">DMH Concepción: <strong>{meta.get('dmh_fecha_parte_concepcion', f_hoy.strftime('%d/%m/%Y'))} · 07:00 PY</strong></div>
  <div class="mh-telemetry-chip">Clima: <strong>{temp_bar} · Lluvia 48h: {l48_bar:.0f} mm</strong></div>
  <div class="mh-telemetry-chip">ENSO (ONI / 3.4): <strong>{meta.get('noaa_oni_ultimo_valor', 0):+.2f} / {meta.get('noaa_nino34_semanal', 0):+.2f}</strong></div>
  <div class="mh-telemetry-chip">Último sync: <strong>{meta.get('ultima_ejecucion_bot', 'Hoy')}</strong></div>
</div>""", unsafe_allow_html=True)

ctrl1, ctrl2 = st.columns([2.4, 1.2])
with ctrl1:
    esc_sel = st.segmented_control("Escenario", ["Base (Probable)", "Conservador P10", "Crítico P90"], default="Base (Probable)") or "Base (Probable)"
with ctrl2:
    dias_ver = st.select_slider("Historial visible", [20, 30, 45, 60, 90, 120], value=45, format_func=lambda d: f"{d} días")

df_pv = df_proj.copy()
if "Conservador" in esc_sel:
    df_pv["nivel_estimado_m"] = df_pv["escenario_conservador_p10_m"]
elif "Crítico" in esc_sel:
    df_pv["nivel_estimado_m"] = df_pv["escenario_critico_p90_m"]

idx_p = df_pv["nivel_estimado_m"].idxmax()
n_pico, f_pico = float(df_pv.loc[idx_p, "nivel_estimado_m"]), pd.to_datetime(df_pv.loc[idx_p, "fecha_objetivo"]).strftime("%d/%m/%Y")
mae_7d = float(df_pv.loc[df_pv["horizonte_dias"] <= 7, "mae_cm"].mean())
skill_7d = float(df_pv.loc[df_pv["horizonte_dias"] <= 7, "skill_score_pct"].mean())

renderizar_gauge_hidrologico(n_hoy, n_pico, f_pico, tema)
renderizar_informe_descriptivo(df_hist, df_pv, n_hoy, v_hoy, f_hoy, meta, noticias_pkg, tema)

k1, k2, k3, k4 = st.columns(4)
cv_h, bg_h = (tema["danger"], tema["danger_soft"]) if v_hoy > 0 else ((tema["success"], tema["success_soft"]) if v_hoy < 0 else (tema["text_soft"], tema["bg_subtle"]))
d8 = (8.00 - n_hoy) * 100
dr = (motor.RECORD_HISTORICO_1992 - n_hoy) * 100
rec_txt = f"A {dr:.0f} cm del récord 92" if dr > 0 else (f"Superó récord 92 (+{abs(dr):.0f} cm)" if dr < 0 else "Igualó récord 92")

k1.markdown(f'<div class="mh-card"><div style="display:flex;justify-content:space-between;align-items:center;"><span class="mh-kpi-label">Altura Actual</span><span class="mh-pill tabular" style="background:{bg_h};color:{cv_h};">{v_hoy:+.0f} cm / 24h</span></div><div class="mh-kpi-value tabular">{n_hoy:.2f} m</div><div class="mh-kpi-sub">Parte oficial {f_hoy.strftime("%d/%m/%Y")}</div></div>', unsafe_allow_html=True)
k2.markdown(f'<div class="mh-card"><div class="mh-kpi-label">Cota 8,00 m · Récord 92</div><div class="mh-kpi-value tabular">{abs(d8):.0f} cm</div><div class="mh-kpi-sub">{"Bajo 8,00 m" if d8 > 0 else "Sobre 8,00 m"} · {rec_txt}</div></div>', unsafe_allow_html=True)
k3.markdown(f'<div class="mh-card"><div class="mh-kpi-label">Pico Estimado (15d)</div><div class="mh-kpi-value tabular">{n_pico:.2f} m</div><div class="mh-kpi-sub">Fecha probable: <b>{f_pico}</b></div></div>', unsafe_allow_html=True)
k4.markdown(f'<div class="mh-card"><div style="display:flex;justify-content:space-between;align-items:center;"><span class="mh-kpi-label">Precisión (1–7d)</span><span class="mh-pill tabular" style="background:{tema["success_soft"]};color:{tema["success"]};">+{skill_7d:.0f}% skill</span></div><div class="mh-kpi-value tabular">±{mae_7d:.1f} cm</div><div class="mh-kpi-sub">MAE frente a persistencia</div></div>', unsafe_allow_html=True)

st.write("")
st.plotly_chart(construir_grafico_adaptativo(df_hist, df_pv, tema, dias_historia=dias_ver), use_container_width=True)

t_clima, t_mapa, t_cuenca, t_tabla, t_tec, t_not = st.tabs([
    "Clima en Concepción (En Vivo)", "Mapa Territorial", "Cuenca & Sparklines",
    "Proyección Día por Día", "Precisión y Calibración", "Noticias y Acciones",
])

with t_clima:
    renderizar_modulo_clima(clima_vivo, tema, meta, n_hoy)

with t_mapa:
    @st.fragment
    def fragmento_mapa():
        ops = [f"Hoy ({f_hoy.strftime('%d/%m/%Y')} · {n_hoy:.2f} m real)"] + [f"{r['fecha_objetivo']} (+{r['horizonte_dias']}d · {r['nivel_estimado_m']:.2f} m est.)" for _, r in df_pv.iterrows()]
        sel = st.select_slider("Deslizá para simular el avance:", ops, value=ops[0])
        if sel == ops[0]:
            renderizar_mapa_concepcion(df_hist, meta, n_hoy, f"Hoy {f_hoy.strftime('%d/%m/%Y')}", tema)
        else:
            r = df_pv.iloc[ops.index(sel) - 1]
            renderizar_mapa_concepcion(df_hist, meta, float(r["nivel_estimado_m"]), f"Proyección {r['fecha_objetivo']} (+{r['horizonte_dias']}d)", tema)
    fragmento_mapa()

with t_cuenca:
    st.markdown("##### Cuenca de Norte a Sur (Últimos 14 días)")
    cols_c = st.columns(3)
    i_c = 0
    for col in ["ladario", "bahia_negra", "fuerte_olimpo", "puerto_murtinho", "isla_margarita", "vallemi", "rio_ypane", "rosario", "asuncion", "paso_de_patria"]:
        if col in df_hist.columns and not df_hist[col].dropna().empty:
            s = df_hist[col].dropna()
            ve = float(s.iloc[-1])
            de = (ve - float(s.iloc[-2])) * 100 if len(s) >= 2 else 0.0
            nom, sub = motor.INFO_ESTACIONES.get(col, (col, ""))
            fe = meta.get("dmh_fechas_por_estacion", {}).get(col, "")
            cv, bgv = (tema["danger"], tema["danger_soft"]) if de > 0 else ((tema["success"], tema["success_soft"]) if de < 0 else (tema["text_soft"], tema["bg_subtle"]))
            sp = construir_sparkline_svg(s.tail(14).tolist(), tema["danger"] if de > 15 else tema["accent"])
            cols_c[i_c % 3].markdown(f'<div class="mh-station-card"><div style="min-width:0;"><div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;"><span style="font-size:14px;font-weight:700;">{nom}</span><span class="mh-pill tabular" style="background:{bgv};color:{cv};">{de:+.0f} cm</span></div><div class="tabular" style="font-size:24px;font-weight:800;margin:5px 0 2px 0;">{ve:.2f} m</div><div style="font-size:11.5px;color:{tema["text_soft"]};">{sub}{f" · {fe}" if fe else ""}</div></div>{sp}</div>', unsafe_allow_html=True)
            i_c += 1
    cg = [c for c in ["concepcion", "vallemi", "isla_margarita", "fuerte_olimpo", "rosario", "asuncion"] if c in df_hist.columns]
    fig_cu = px.line(df_hist[cg].tail(90).reset_index(), x="fecha", y=cg, labels={"fecha": "Fecha", "value": "Altura (m)", "variable": "Estación"}, template=tema["plotly_template"])
    fig_cu.update_layout(paper_bgcolor=tema["bg_card"], plot_bgcolor=tema["bg_card"], font=dict(color=tema["text_main"]), xaxis=dict(gridcolor=tema["grid_color"]), yaxis=dict(gridcolor=tema["grid_color"]), height=400, hovermode="x unified", title="Comparativa de Cuenca (90 días)")
    st.plotly_chart(fig_cu, use_container_width=True)

with t_tabla:
    tv = df_pv[["fecha_objetivo", "horizonte_dias", "nivel_estimado_m", "escenario_conservador_p10_m", "escenario_critico_p90_m", "mae_cm", "skill_score_pct"]].copy()
    tv.columns = ["Fecha", "Días", "Estimado (m)", "Conservador P10 (m)", "Crítico P90 (m)", "Margen MAE (cm)", "Mejora vs Base (%)"]
    st.dataframe(tv, use_container_width=True, hide_index=True, column_config={
        "Estimado (m)": st.column_config.NumberColumn(format="%.2f m"),
        "Conservador P10 (m)": st.column_config.NumberColumn(format="%.2f m"),
        "Crítico P90 (m)": st.column_config.NumberColumn(format="%.2f m"),
        "Margen MAE (cm)": st.column_config.NumberColumn(format="±%.1f cm"),
        "Mejora vs Base (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f %%"),
    })
    st.download_button("Descargar proyección en CSV", tv.to_csv(index=False).encode("utf-8"), f"proyeccion_concepcion_{f_hoy.strftime('%Y%m%d')}.csv", "text/csv")

with t_tec:
    st.markdown("##### Calibración del Ensamble (Objetivo L1 / MAE)")
    if hp_cfg:
        filas_hp = []
        for grp, d in hp_cfg.items():
            if d.get("esquema") == "v5_l1_tri":
                filas_hp.append({
                    "Tramo": grp, "MAE Huber (cm)": d.get("cv_mae_huber_cm"), "MAE XGBoost (cm)": d.get("cv_mae_xgb_cm"),
                    "MAE HistGB (cm)": d.get("cv_mae_hgb_cm"), "MAE Ensamble (cm)": d.get("cv_mae_ensamble_cm"),
                    "MAE Crecida ≥6,50m (cm)": d.get("cv_mae_crecida_cm"),
                    "Balance H / X / G": f"{d.get('peso_huber',0):.0%} / {d.get('peso_xgb',0):.0%} / {d.get('peso_hgb',0):.0%}",
                })
            else:
                filas_hp.append({
                    "Tramo": grp, "MAE Ridge (cm)": d.get("cv_mae_ridge_cm"), "MAE XGBoost (cm)": d.get("cv_mae_gb_cm"),
                    "MAE Ensamble (cm)": d.get("cv_mae_ensamble_cm"),
                    "Balance Ridge / XGB": f"{d.get('peso_ridge',0):.0%} / {d.get('peso_gb',0):.0%}",
                })
        st.dataframe(pd.DataFrame(filas_hp), use_container_width=True, hide_index=True)
    else:
        st.info("Ejecutá 'Recalibrar hiperparámetros' en el menú lateral.")

    st.markdown("##### Auditoría en Vivo (Pronósticos vs Realidad)")
    if not df_aud.empty:
        ra = df_aud.groupby("horizonte_dias")["error_abs_cm"].agg(["count", "mean"]).reset_index().rename(columns={"horizonte_dias": "Horizonte (días)", "count": "Evaluaciones", "mean": "MAE Real (cm)"})
        ra["MAE Real (cm)"] = ra["MAE Real (cm)"].round(1)
        st.dataframe(ra, use_container_width=True, hide_index=True)
    else:
        st.info("A partir de mañana aparecerá aquí el error real verificado contra los nuevos partes de la DMH.")
        
    if not df_aud.empty and "error_cm" in df_aud.columns:
        st.markdown("##### Diagnóstico de Sesgo en Vivo (Estimado − Real)")
        sesgo_h = (
            df_aud.groupby("horizonte_dias")["error_cm"]
            .agg(["count", "mean"])
            .reset_index()
            .rename(columns={"horizonte_dias": "Horizonte (d)", "count": "Eval.", "mean": "Sesgo (cm)"})
        )
        sesgo_h["Sesgo (cm)"] = sesgo_h["Sesgo (cm)"].round(1)
        fig_ses = px.bar(
            sesgo_h, x="Horizonte (d)", y="Sesgo (cm)", text="Sesgo (cm)",
            title="Sesgo promedio por horizonte (< 0 subestima crecida | > 0 sobreestima)",
            template=tema["plotly_template"],
            color=sesgo_h["Sesgo (cm)"].apply(lambda v: "Sobreestima" if v > 0 else "Subestima"),
            color_discrete_map={"Sobreestima": tema["accent"], "Subestima": tema["danger"]},
        )
        fig_ses.add_hline(y=0, line_dash="dot", line_color=tema["text_soft"])
        fig_ses.update_layout(paper_bgcolor=tema["bg_card"], plot_bgcolor=tema["bg_card"], height=280, margin=dict(l=20, r=20, t=42, b=20))
        st.plotly_chart(fig_ses, use_container_width=True)

    st.markdown("##### Explicabilidad del Modelo (Qué impulsa la proyección)")
    ruta_imp = motor.BASE_DIR / "importancia_variables.json"
    if ruta_imp.exists():
        imp_data = json.loads(ruta_imp.read_text(encoding="utf-8"))
        tramo_sel = st.segmented_control(
            "Horizonte a explicar",
            list(imp_data.keys()),
            default=list(imp_data.keys())[0],
            key="ctrl_imp_tramo",
        ) or list(imp_data.keys())[0]
        info_t = imp_data[tramo_sel]

        c_i1, c_i2 = st.columns([1.0, 1.35])
        with c_i1:
            df_cat = pd.DataFrame(
                [{"Factor Físico": k, "Peso (%)": v} for k, v in info_t["por_categoria"].items()]
            ).sort_values("Peso (%)", ascending=True)
            fig_cat = px.bar(
                df_cat, x="Peso (%)", y="Factor Físico", orientation="h",
                title=f"Peso por Factor Físico (+{info_t['horizonte_rep']}d)",
                template=tema["plotly_template"], color_discrete_sequence=[tema["accent"]],
            )
            fig_cat.update_layout(paper_bgcolor=tema["bg_card"], plot_bgcolor=tema["bg_card"], height=300, margin=dict(l=10, r=15, t=42, b=20))
            st.plotly_chart(fig_cat, use_container_width=True)

        with c_i2:
            df_top = pd.DataFrame(info_t["top_variables"]).sort_values("peso_pct", ascending=True)
            fig_top = px.bar(
                df_top, x="peso_pct", y="variable", color="categoria", orientation="h",
                labels={"peso_pct": "Importancia (%)", "variable": "Variable", "categoria": "Grupo"},
                title=f"Top 10 Variables Influyentes (+{info_t['horizonte_rep']}d)",
                template=tema["plotly_template"],
            )
            fig_top.update_layout(
                paper_bgcolor=tema["bg_card"], plot_bgcolor=tema["bg_card"], height=300,
                margin=dict(l=10, r=15, t=42, b=20),
                legend=dict(orientation="h", yanchor="top", y=-0.22),
            )
            st.plotly_chart(fig_top, use_container_width=True)
    else:
        st.info("Ejecutá `python rio_concepcion_ml.py` para generar `importancia_variables.json`.")

with t_not:
    renderizar_tab_noticias(tema)