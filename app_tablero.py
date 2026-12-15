#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tablero Web Interactivo — Monitor Hidrológico de Concepción
Ejecutar con: streamlit run app_tablero.py
"""

import json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import rio_concepcion_ml as motor

st.set_page_config(
    page_title="Monitor Hidrológico · Concepción",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

TEMAS = {
    "☀️ Modo Claro": {
        "es_oscuro": False,
        "bg_app": "#F8FAFC",
        "bg_card": "#FFFFFF",
        "bg_subtle": "#F1F5F9",
        "border": "#E2E8F0",
        "text_main": "#0F172A",
        "text_muted": "#475569",
        "text_soft": "#64748B",
        "shadow": "0 2px 10px rgba(15, 23, 42, 0.05)",
        "accent": "#2563EB",
        "accent_soft": "#EFF6FF",
        "proj_color": "#DC2626",
        "proj_fill": "rgba(220, 38, 38, 0.13)",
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
    "🌙 Modo Oscuro": {
        "es_oscuro": True,
        "bg_app": "#0B1120",
        "bg_card": "#131C31",
        "bg_subtle": "#1E293B",
        "border": "#26334D",
        "text_main": "#F1F5F9",
        "text_muted": "#CBD5E1",
        "text_soft": "#94A3B8",
        "shadow": "0 4px 14px rgba(0, 0, 0, 0.35)",
        "accent": "#38BDF8",
        "accent_soft": "#0F2942",
        "proj_color": "#FB7185",
        "proj_fill": "rgba(251, 113, 133, 0.18)",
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


def aplicar_estilos_tema(t: dict):
    st.markdown(f"""
<style>
    .stApp {{ background-color: {t['bg_app']}; color: {t['text_main']}; }}
    section[data-testid="stSidebar"] {{ background-color: {t['sidebar_bg']}; border-right: 1px solid {t['border']}; }}
    header[data-testid="stHeader"] {{ background-color: transparent; }}
    .block-container {{ padding-top: 1.3rem; padding-bottom: 2.5rem; max-width: 1260px; }}
    h1, h2, h3, h4, p, span, label, div {{ color: {t['text_main']}; }}
    .hero-card {{ background: {t['bg_card']}; border: 1px solid {t['border']}; border-radius: 16px; padding: 18px 22px; box-shadow: {t['shadow']}; margin-bottom: 16px; }}
    .source-bar {{ background: {t['bg_subtle']}; border: 1px solid {t['border']}; border-radius: 10px; padding: 9px 15px; margin-bottom: 14px; font-size: 12px; color: {t['text_muted']}; display: flex; flex-wrap: wrap; justify-content: space-between; gap: 10px; }}
    .summary-banner {{ background: {t['accent_soft']}; border-left: 4px solid {t['accent']}; border: 1px solid {t['border']}; border-radius: 12px; padding: 14px 18px; margin-bottom: 18px; font-size: 14.5px; line-height: 1.55; }}
    .kpi-card {{ background: {t['bg_card']}; border: 1px solid {t['border']}; border-radius: 14px; padding: 16px 18px; box-shadow: {t['shadow']}; height: 100%; }}
    .kpi-label {{ font-size: 11.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.4px; color: {t['text_soft']}; margin-bottom: 6px; }}
    .kpi-value {{ font-size: 30px; font-weight: 800; letter-spacing: -0.5px; line-height: 1.15; }}
    .kpi-sub {{ font-size: 12.5px; color: {t['text_muted']}; margin-top: 8px; }}
    .basin-card {{ background: {t['bg_card']}; border: 1px solid {t['border']}; border-radius: 12px; padding: 13px 15px; box-shadow: {t['shadow']}; margin-bottom: 8px; }}
    .pill {{ display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 12px; font-weight: 700; }}
    .stTabs [data-baseweb="tab-list"] {{ gap: 8px; background-color: {t['bg_subtle']}; padding: 5px; border-radius: 12px; }}
    .stTabs [data-baseweb="tab"] {{ border-radius: 8px; padding: 8px 16px; font-weight: 600; color: {t['text_muted']}; }}
    .stTabs [aria-selected="true"] {{ background-color: {t['bg_card']} !important; color: {t['text_main']} !important; box-shadow: 0 1px 4px rgba(0,0,0,0.08); }}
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
        fill="toself", fillcolor=t["proj_fill"], line=dict(color="rgba(0,0,0,0)"),
        hoverinfo="skip", name="Rango probable (P10 – P90)",
    ))
    fig.add_trace(go.Scatter(
        x=serie_real.index, y=serie_real.values, mode="lines+markers",
        name="Observado (DMH)", line=dict(color=t["accent"], width=3.2), marker=dict(size=5, color=t["accent"]),
        hovertemplate="<b>Fecha:</b> %{x|%d/%m/%Y}<br><b>Nivel real:</b> %{y:.2f} m<extra></extra>",
    ))

    custom_data = np.stack([
        df_proj["escenario_conservador_p10_m"], df_proj["escenario_critico_p90_m"],
        df_proj["mae_cm"], df_proj["horizonte_dias"],
    ], axis=-1)
    custom_total = np.vstack([np.array([[nivel_hoy, nivel_hoy, 0.0, 0]]), custom_data])

    fig.add_trace(go.Scatter(
        x=fechas_linea, y=valores_linea, mode="lines+markers",
        name="Proyección (15 días)", line=dict(color=t["proj_color"], width=3, dash="dash"),
        marker=dict(size=7, color=t["proj_color"]), customdata=custom_total,
        hovertemplate=(
            "<b>Fecha:</b> %{x|%d/%m/%Y} (+%{customdata[3]}d)<br><b>Estimado:</b> %{y:.2f} m<br>"
            "<b>Rango P10–P90:</b> %{customdata[0]:.2f} m – %{customdata[1]:.2f} m<br>"
            "<b>Margen típico (MAE):</b> ±%{customdata[2]:.1f} cm<extra></extra>"
        ),
    ))
    fig.add_trace(go.Scatter(
        x=[fecha_hoy], y=[nivel_hoy], mode="markers",
        name=f"HOY ({fecha_hoy.strftime('%d/%m')}): {nivel_hoy:.2f} m",
        marker=dict(size=14, color=t["accent"], line=dict(width=3, color=t["bg_card"])),
        hovertemplate=f"<b>NIVEL ACTUAL ({fecha_hoy.strftime('%d/%m/%Y')})</b><br><b>Altura:</b> {nivel_hoy:.2f} m ({var_hoy_cm:+.0f} cm)<extra></extra>",
    ))

    fig.add_vline(x=fecha_hoy, line_width=1.5, line_dash="dot", line_color=t["accent"])
    fig.add_hline(y=motor.UMBRAL_DESASTRE, line_dash="dashdot", line_color="#F59E0B", line_width=1.4, annotation_text=f"Desastre ({motor.UMBRAL_DESASTRE:.2f} m)", annotation_position="top left", annotation_font_color="#F59E0B")
    fig.add_hline(y=motor.UMBRAL_BARRERA_8M, line_dash="dot", line_color=t["proj_color"], line_width=1.5, annotation_text=f"Barrera Crítica ({motor.UMBRAL_BARRERA_8M:.2f} m)", annotation_position="top left", annotation_font_color=t["proj_color"])
    fig.add_hline(y=motor.RECORD_HISTORICO_1992, line_dash="dash", line_color=t["text_soft"], line_width=1.3, annotation_text=f"Récord 1992 ({motor.RECORD_HISTORICO_1992:.2f} m)", annotation_position="top left", annotation_font_color=t["text_soft"])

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
        template=t["plotly_template"], paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=t["text_main"], family="sans-serif"),
        xaxis=dict(title="Fecha", gridcolor=t["grid_color"], zerolinecolor=t["grid_color"], tickformat="%d/%m"),
        yaxis=dict(title="Altura del río (metros)", gridcolor=t["grid_color"], zerolinecolor=t["grid_color"]),
        hovermode="x unified", height=510,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=50, r=20, t=55, b=40),
    )
    return fig


def renderizar_mapa_concepcion(nivel_evaluado: float, etiqueta_fecha: str, tema: dict):
    """
    Mapa territorial de Concepción con ubicación geográfica real por cuadrantes,
    polígonos sombreados y causa específica de afectación (río, arroyo o lluvia).
    """
    lluvia_48h = 0.0
    if "lluvia_conc" in df_hist.columns:
        lluvia_48h = float(df_hist["lluvia_conc"].dropna().tail(2).sum())

    # Penalización en metros para arroyos/drenajes internos cuando hubo lluvias fuertes (> 40 mm en 48h)
    ajuste_lluvia_interna = min(0.85, max(0.0, (lluvia_48h - 40.0) / 140.0))

    # (Nombre, Zona, Lat, Lon, Cota río m, Es drenaje interno, Radio polígono, Causa principal, Descripción)
    sectores_base = [
        # --- NORTE (AL NORTE DEL CENTRO / AV. PINEDO) ---
        (
            "San José Olero", "Norte (Detrás del muro)", -23.3949, -57.4561, 7.45, True, 0.0028,
            "🌊 Crecida Río Paraguay + Filtración muro",
            "Extremo noroeste; zona de olerías afectada por el avance del río detrás del muro norte y lluvias."
        ),
        (
            "Barrio Inmaculada", "Norte", -23.3952, -57.4494, 7.60, True, 0.0028,
            "🏞️ Arroyo Calaverita + Crecida Río",
            "Sector norte afectado por el repunte del río Paraguay y el desborde del Arroyo Calaverita."
        ),
        (
            "Sector Calaverita (San Roque)", "Norte", -23.3918, -57.4435, 7.55, True, 0.0026,
            "🏞️ Desborde Arroyo Calaverita + Lluvia",
            "Cauce del Arroyo Calaverita represado por el nivel alto del río y escurrimiento pluvial."
        ),
        (
            "Barrio Redención", "Extremo Norte", -23.3885, -57.4410, 7.70, True, 0.0028,
            "🏞️ Arroyo Calaverita + Lluvia intensa",
            "Comunidad norte afectada por desborde del Arroyo Calaverita y saturación de drenajes."
        ),
        (
            "Barrio Itacurubí", "Noreste", -23.3955, -57.4310, 8.15, True, 0.0032,
            "🌧️ Lluvias + Cañadas locales",
            "Sectores bajos cercanos a cañadas internas con acumulación pluvial."
        ),
        (
            "Campus FCEA - UNC", "Noreste Alto", -23.3895, -57.4195, 10.20, False, 0.0036,
            "⛰️ Cota alta (Sin afectación fluvial)",
            "Zona elevada fuera del alcance de crecidas históricas; punto seguro de referencia."
        ),

        # --- OESTE Y CENTRO ---
        (
            "Isla Chaco'i / Isla Bonita", "Oeste (Insular)", -23.4045, -57.4585, 6.20, False, 0.0038,
            "🌊 Crecida directa Río Paraguay",
            "Zona insular frente al puerto; anegamiento directo por altura del río y evacuación fluvial."
        ),
        (
            "Puerto Antiguo / Muelle", "Centro-Oeste (Ribera)", -23.4055, -57.4470, 7.20, False, 0.0022,
            "🌊 Crecida Río + Socavación estructural",
            "Muelle histórico con hundimientos y peligro de derrumbe por socavación del río."
        ),
        (
            "Centro Urbano / Catedral", "Centro Alto", -23.4035, -57.4355, 9.60, False, 0.0034,
            "⛰️ Cota alta (Sin afectación fluvial)",
            "Casco urbano elevado; resguardo frente a crecidas del río."
        ),

        # --- SUR (AL SUR DEL CENTRO / AV. PINEDO) ---
        (
            "Barrio San Antonio / A. Guasu", "Sur-Oeste", -23.4135, -57.4445, 6.90, True, 0.0034,
            "🏞️ Arroyo Guasu + Río (Efecto tapón)",
            "El río alto bloquea la salida del Arroyo Guasu; depende de estación de bombeo."
        ),
        (
            "Zanja León / Barrio Fátima", "Sur-Centro", -23.4150, -57.4350, 7.80, True, 0.0032,
            "🌧️ Canal Zanja León + Lluvia urbana",
            "Corredor de drenaje pluvial crítico; desborda con lluvias intensas al estar frenado el desagüe."
        ),
        (
            "Puente Nanawa / Ruta PY05", "Extremo Sur", -23.4557, -57.4458, 8.50, False, 0.0038,
            "🌊 Crecida Río en valle de inundación",
            "Terraplén vial de acceso al puente; monitoreo crítico si se acerca al récord de 8,66 m."
        ),
    ]

    filas = []
    features_geojson = []

    for idx, (nombre, zona, lat, lon, cota, es_interno, radio_deg, causa, desc) in enumerate(sectores_base):
        cota_efectiva = cota - (ajuste_lluvia_interna if es_interno else 0.0)
        margen_cm = (cota_efectiva - nivel_evaluado) * 100

        if margen_cm <= 0:
            estado = "🔴 Bajo agua / Impacto directo"
            color = "#DC2626"
            detalle = f"Afectado (superado por {abs(margen_cm):.0f} cm)"
        elif margen_cm <= 45:
            estado = "🟠 Alerta alta / Saturación"
            color = "#EA580C"
            detalle = f"Riesgo inminente (a {margen_cm:.0f} cm de cota crítica)"
        else:
            estado = "🟢 Zona alta / Sin desborde"
            color = "#16A34A"
            detalle = f"Resguardo de {margen_cm:.0f} cm sobre el nivel evaluado"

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
        coords_poli = [
            [
                round(lon + radio_deg * 1.15 * np.cos(a), 6),
                round(lat + radio_deg * np.sin(a), 6),
            ]
            for a in angulos
        ]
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
    mapa_colores = {
        "🔴 Bajo agua / Impacto directo": 0,
        "🟠 Alerta alta / Saturación": 1,
        "🟢 Zona alta / Sin desborde": 2,
    }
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

    layout_geo = dict(
        style=tema["map_style"],
        center=dict(lat=-23.402, lon=-57.441),
        zoom=12.6,
    )
    geo_key = "map" if usar_map_nuevo else "mapbox"
    fig_map.update_layout(**{
        geo_key: layout_geo,
        "margin": dict(l=0, r=0, t=44, b=0),
        "height": 550,
        "title": f"Mapa Territorial de Concepción — {etiqueta_fecha} ({nivel_evaluado:.2f} m | Lluvia 48h: {lluvia_48h:.0f} mm)",
        "legend": dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
        "paper_bgcolor": "rgba(0,0,0,0)",
        "font": dict(color=tema["text_main"]),
    })

    st.plotly_chart(fig_map, use_container_width=True)
    st.dataframe(
        df_mapa[["Sector / Barrio", "Ubicación", "Estado", "Causa Principal", "Detalle", "Situación Operativa"]],
        use_container_width=True,
        hide_index=True,
    )
    """
    Mapa territorial de Concepción con polígonos por sector, etiquetas fijas
    y ajuste por lluvia acumulada reciente (desborde de arroyos internos Calaverita y Guasu).
    """
    # Calcular lluvia acumulada reciente (últimas 48h en Concepción) para ajustar arroyos internos
    lluvia_48h = 0.0
    if "lluvia_conc" in df_hist.columns:
        lluvia_48h = float(df_hist["lluvia_conc"].dropna().tail(2).sum())

    # Penalización en metros para zonas de arroyo/drenaje interno si llovió fuerte (> 50 mm en 48h)
    ajuste_lluvia_interna = min(0.85, max(0.0, (lluvia_48h - 40.0) / 140.0))

    # (Nombre, Lat, Lon, Cota río m, Es arroyo/drenaje interno, Semiancho polígono, Descripción)
    sectores_base = [
        # --- OESTE (ISLA) ---
        ("Isla Chaco'i / Isla Bonita", -23.4040, -57.4565, 6.20, False, 0.0042, "Oeste · Zona insular frente al puerto; evacuación por vía fluvial."),
        # --- NORTE (AL NORTE DE AV. PINEDO) ---
        ("Barrio Calaverita (Norte)", -23.3930, -57.4415, 7.65, True, 0.0032, "Norte (San Roque) · Desborde del Arroyo Calaverita y saturación pluvial."),
        ("Barrio Redención (Norte)", -23.3880, -57.4390, 7.75, True, 0.0032, "Norte · Comunidad afectada por el desborde del Arroyo Calaverita."),
        ("Punta Pinedo Norte", -23.3990, -57.4470, 7.60, False, 0.0025, "Norte · Extremo norte de la franja costera."),
        ("Barrio Itacurubí (Noreste)", -23.3955, -57.4295, 8.15, True, 0.0035, "Noreste · Sectores bajos cercanos a cañadas y drenajes."),
        ("Campus FCEA - UNC (Noreste)", -23.3895, -57.4195, 10.20, False, 0.0038, "Noreste · Cota alta segura fuera del alcance de crecidas."),
        # --- CENTRO / RIBERA ---
        ("Puerto Antiguo / Muelle", -23.4055, -57.4470, 7.20, False, 0.0022, "Centro-Oeste · Socavación activa y peligro de derrumbe en el muelle."),
        ("Centro Urbano / Catedral", -23.4035, -57.4355, 9.60, False, 0.0036, "Centro · Casco urbano elevado; zona segura de referencia."),
        # --- SUR (AL SUR DE AV. PINEDO) ---
        ("Barrio San Antonio / A. Guasu", -23.4135, -57.4445, 6.90, True, 0.0036, "Sur · Desembocadura del Arroyo Guasu y estación de bombeo."),
        ("Zanja León / Barrio Fátima", -23.4150, -57.4350, 7.80, True, 0.0034, "Sur-Centro · Corredor de drenaje pluvial crítico ante lluvias intensas."),
        ("San José Obrero / Inmaculada", -23.4215, -57.4380, 8.05, True, 0.0036, "Sur · Zona residencial baja con riesgo por repunte y lluvias."),
        ("Puente Nanawa / Ruta PY05", -23.4557, -57.4458, 8.50, False, 0.0038, "Extremo Sur · Terraplén de acceso al puente sobre el río Paraguay."),
    ]

    filas = []
    features_geojson = []

    for idx, (nombre, lat, lon, cota, es_interno, radio_deg, desc) in enumerate(sectores_base):
        cota_efectiva = cota - (ajuste_lluvia_interna if es_interno else 0.0)
        margen_cm = (cota_efectiva - nivel_evaluado) * 100

        if margen_cm <= 0:
            estado = "🔴 Bajo agua / Impacto directo"
            color = "#DC2626"
            detalle = f"Afectado (superado por {abs(margen_cm):.0f} cm)"
        elif margen_cm <= 45:
            estado = "🟠 Alerta alta / Saturación"
            color = "#EA580C"
            detalle = f"Riesgo inminente (a {margen_cm:.0f} cm de cota crítica)"
        else:
            estado = "🟢 Zona alta / Sin desborde"
            color = "#16A34A"
            detalle = f"Resguardo de {margen_cm:.0f} cm sobre el nivel evaluado"

        filas.append({
            "id": str(idx),
            "Sector": nombre,
            "lat": lat,
            "lon": lon,
            "Cota Río (m)": cota,
            "Estado": estado,
            "Color": color,
            "Detalle": detalle,
            "Descripción": desc,
        })

        # Construir polígono octogonal alrededor del centro del barrio para sombreado real
        angulos = np.linspace(0, 2 * np.pi, 9)
        coords_poli = [
            [
                round(lon + radio_deg * 1.15 * np.cos(a), 6),
                round(lat + radio_deg * np.sin(a), 6),
            ]
            for a in angulos
        ]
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

    # 1. Capa de polígonos sombreados por estado
    choro_cls = go.Choroplethmap if usar_map_nuevo else go.Choroplethmapbox
    mapa_colores = {"🔴 Bajo agua / Impacto directo": 0, "🟠 Alerta alta / Saturación": 1, "🟢 Zona alta / Sin desborde": 2}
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

    # 2. Capa de marcadores + etiquetas de texto visibles directamente en el mapa
    scatter_cls = go.Scattermap if usar_map_nuevo else go.Scattermapbox
    for estado_grp, grp in df_mapa.groupby("Estado"):
        fig_map.add_trace(scatter_cls(
            lat=grp["lat"],
            lon=grp["lon"],
            mode="markers+text",
            name=estado_grp,
            marker=dict(size=12, color=grp["Color"], opacity=0.95),
            text=grp["Sector"],
            textposition="top center",
            textfont=dict(size=11, color=tema["text_main"]),
            customdata=np.stack([grp["Detalle"], grp["Descripción"]], axis=-1),
            hovertemplate=(
                "<b>%{text}</b><br>"
                "<b>Situación:</b> %{customdata[0]}<br>"
                "<i>%{customdata[1]}</i><extra></extra>"
            ),
        ))

    layout_geo = dict(
        style=tema["map_style"],
        center=dict(lat=-23.405, lon=-57.439),
        zoom=12.4,
    )
    geo_key = "map" if usar_map_nuevo else "mapbox"
    fig_map.update_layout(**{
        geo_key: layout_geo,
        "margin": dict(l=0, r=0, t=44, b=0),
        "height": 540,
        "title": f"Mapa Territorial de Concepción — {etiqueta_fecha} ({nivel_evaluado:.2f} m | Lluvia 48h: {lluvia_48h:.0f} mm)",
        "legend": dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
        "paper_bgcolor": "rgba(0,0,0,0)",
        "font": dict(color=tema["text_main"]),
    })

    st.plotly_chart(fig_map, use_container_width=True)
    st.dataframe(
        df_mapa[["Sector", "Estado", "Detalle", "Descripción"]],
        use_container_width=True,
        hide_index=True,
    )

with st.sidebar:
    st.subheader("⚙️ Administración del Modelo")
    st.caption("Sincronización con DMH, Open-Meteo y NOAA.")
    if st.button("🔄 Actualizar datos DMH ahora", use_container_width=True, type="primary"):
        with st.spinner("Descargando últimos partes de DMH y recalculando..."):
            motor.main(forzar_tuning=False)
            st.cache_data.clear()
            st.rerun()
    if st.button("🎯 Recalibrar hiperparámetros (MAE)", use_container_width=True):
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

col_titulo, col_tema = st.columns([3.2, 1.3])
with col_tema:
    tema_elegido = st.radio("Apariencia", options=["☀️ Modo Claro", "🌙 Modo Oscuro"], index=0, horizontal=True, label_visibility="collapsed")

tema = TEMAS[tema_elegido]
aplicar_estilos_tema(tema)

df_hist, df_proj, df_aud, hp_cfg, meta = cargar_datos_tablero()
serie_conc = df_hist["concepcion"].dropna()
fecha_hoy = serie_conc.index[-1]
nivel_hoy = float(serie_conc.iloc[-1])
var_hoy_cm = (nivel_hoy - float(serie_conc.iloc[-2])) * 100 if len(serie_conc) >= 2 else 0.0

if nivel_hoy >= motor.UMBRAL_DESASTRE:
    badge_txt, badge_bg, badge_fg = "NIVEL DE DESASTRE (≥ 7,13 m)", "#FEE2E2", "#B91C1C"
elif nivel_hoy >= motor.UMBRAL_CRITICO:
    badge_txt, badge_bg, badge_fg = "NIVEL CRÍTICO (≥ 6,50 m)", "#FEF3C7", "#B45309"
elif nivel_hoy >= motor.UMBRAL_ALERTA:
    badge_txt, badge_bg, badge_fg = "NIVEL DE ALERTA (≥ 5,50 m)", "#FEF9C3", "#A16207"
else:
    badge_txt, badge_bg, badge_fg = "NIVEL NORMAL", "#DCFCE7", "#15803D"

with col_titulo:
    st.markdown(f"""
<div style="display:flex; flex-wrap:wrap; align-items:center; gap:12px; margin-bottom:4px;">
    <span style="font-size:28px; font-weight:800; letter-spacing:-0.5px;">🌊 Monitor Hidrológico · Concepción</span>
    <span class="pill" style="background:{badge_bg}; color:{badge_fg}; border:1px solid {badge_fg}33;">{badge_txt}</span>
</div>
<div style="font-size:13.5px; color:{tema['text_soft']};">
    Cuenca del Río Paraguay &nbsp;·&nbsp; Entrenado con <b>{len(df_hist):,} días</b> reales &nbsp;·&nbsp; Modelo optimizado para mínimo MAE
</div>
    """, unsafe_allow_html=True)

if meta:
    st.markdown(f"""
<div class="source-bar">
    <span>📡 <b>Parte DMH Concepción:</b> {meta.get('dmh_fecha_parte_concepcion', fecha_hoy.strftime('%d/%m/%Y'))} · {meta.get('dmh_hora_lectura_oficial', '07:00 AM PY')}</span>
    <span>🌦️ <b>Clima Open-Meteo:</b> {meta.get('open_meteo_actualizacion', 'Actualizado')}</span>
    <span>🌐 <b>ENSO (ONI / Semanal 3.4):</b> {meta.get('noaa_oni_ultimo_valor', 0):+.2f} / {meta.get('noaa_nino34_semanal', 0):+.2f}</span>
    <span>⏱️ <b>Sincronizado:</b> {meta.get('ultima_ejecucion_bot', 'Hoy')}</span>
</div>
    """, unsafe_allow_html=True)

ctrl1, ctrl2 = st.columns([2.2, 1.3])
with ctrl1:
    escenario_sel = st.radio(
        "Escenario de proyección:",
        options=["📊 Base (Más probable)", "🌤️ Conservador (Tregua seca)", "⛈️ Crítico (Tormentas persistentes)"],
        horizontal=True,
    )
with ctrl2:
    dias_ver = st.select_slider("Historial visible en gráfico:", options=[20, 30, 45, 60, 90, 120], value=45, format_func=lambda d: f"{d} días")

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

tendencia_txt = f"subió <b>{var_hoy_cm:+.0f} cm</b> en las últimas 24 horas" if var_hoy_cm > 0 else (f"bajó <b>{abs(var_hoy_cm):.0f} cm</b> en las últimas 24 horas" if var_hoy_cm < 0 else "se mantuvo estable")
cruce_8m_rows = df_proj_vista[df_proj_vista["nivel_estimado_m"] >= 8.00]
if nivel_hoy >= 8.00:
    aviso_8m = f"El cauce ya superó la cota crítica de 8,00 m por <b>{(nivel_hoy - 8.00)*100:.0f} cm</b>."
elif not cruce_8m_rows.empty:
    f_8m = pd.to_datetime(cruce_8m_rows.iloc[0]["fecha_objetivo"]).strftime("%d/%m/%Y")
    aviso_8m = f"Bajo el escenario seleccionado, cruzaría la barrera de <b>8,00 m</b> alrededor del <b>{f_8m}</b>."
else:
    aviso_8m = "Bajo el escenario seleccionado, se mantendría por debajo de los 8,00 m en los próximos 15 días."

st.markdown(f"""
<div class="summary-banner">
    <b>Lectura rápida del día:</b> El río Paraguay en Concepción registra <b>{nivel_hoy:.2f} m</b> ({tendencia_txt}).
    {aviso_8m} El techo proyectado dentro de los próximos 15 días se ubica en <b>{nivel_pico:.2f} m</b> hacia el <b>{fecha_pico}</b>.
</div>
""", unsafe_allow_html=True)

k1, k2, k3, k4 = st.columns(4)
color_var_hoy = "#DC2626" if var_hoy_cm > 0 else ("#16A34A" if var_hoy_cm < 0 else tema["text_soft"])
bg_var_hoy = "#FEE2E2" if var_hoy_cm > 0 else ("#DCFCE7" if var_hoy_cm < 0 else tema["bg_subtle"])

with k1:
    st.markdown(f"""
<div class="kpi-card">
    <div class="kpi-label">Altura Actual · Concepción</div>
    <div style="display:flex; align-items:baseline; gap:10px;">
        <span class="kpi-value">{nivel_hoy:.2f} m</span>
        <span class="pill" style="background:{bg_var_hoy}; color:{color_var_hoy};">{var_hoy_cm:+.0f} cm hoy</span>
    </div>
    <div class="kpi-sub">Parte oficial del {fecha_hoy.strftime('%d/%m/%Y')}</div>
</div>
    """, unsafe_allow_html=True)

dist_8m_cm = (8.00 - nivel_hoy) * 100
dist_rec_cm = (8.66 - nivel_hoy) * 100
with k2:
    st.markdown(f"""
<div class="kpi-card">
    <div class="kpi-label">Distancia a Cota 8,00 m</div>
    <div class="kpi-value">{abs(dist_8m_cm):.0f} cm</div>
    <div class="kpi-sub">{"Por debajo de 8,00 m" if dist_8m_cm > 0 else "Por encima de 8,00 m"} · A {max(0, dist_rec_cm):.0f} cm del récord 1992</div>
</div>
    """, unsafe_allow_html=True)

with k3:
    st.markdown(f"""
<div class="kpi-card">
    <div class="kpi-label">Pico Estimado (15 días)</div>
    <div class="kpi-value">{nivel_pico:.2f} m</div>
    <div class="kpi-sub">Fecha probable: <b>{fecha_pico}</b></div>
</div>
    """, unsafe_allow_html=True)

with k4:
    st.markdown(f"""
<div class="kpi-card">
    <div class="kpi-label">Precisión Modelo (1–7 días)</div>
    <div class="kpi-value">±{mae_7d:.1f} cm</div>
    <div class="kpi-sub">Mejora del <b>{skill_7d:.0f}%</b> frente a estimación sin modelo</div>
</div>
    """, unsafe_allow_html=True)

st.write("")
st.markdown('<div class="hero-card">', unsafe_allow_html=True)
st.plotly_chart(construir_grafico_adaptativo(df_hist, df_proj_vista, tema, dias_historia=dias_ver), use_container_width=True)
st.markdown("</div>", unsafe_allow_html=True)

st.markdown("#### 🧭 Comportamiento en la Cuenca (Aguas Arriba y Aguas Abajo)")
estaciones_cuenca = [
    "vallemi", "isla_margarita", "puerto_murtinho",
    "fuerte_olimpo", "bahia_negra", "ladario",
    "rosario", "asuncion", "paso_de_patria", "rio_ypane"
]
cols_cuenca = st.columns(3)

idx_card = 0
for col in estaciones_cuenca:
    if col in df_hist.columns and not df_hist[col].dropna().empty:
        s_est = df_hist[col].dropna()
        val_e = float(s_est.iloc[-1])
        var_e = (val_e - float(s_est.iloc[-2])) * 100 if len(s_est) >= 2 else 0.0
        nombre_est, sub_est = motor.INFO_ESTACIONES.get(col, (col, ""))
        fecha_parte_est = meta.get("dmh_fechas_por_estacion", {}).get(col, "")
        c_var = "#DC2626" if var_e > 0 else ("#16A34A" if var_e < 0 else tema["text_soft"])
        bg_var = "#FEE2E2" if var_e > 0 else ("#DCFCE7" if var_e < 0 else tema["bg_subtle"])
        with cols_cuenca[idx_card % 3]:
            st.markdown(f"""
<div class="basin-card">
    <div style="display:flex; justify-content:space-between; align-items:center;">
        <span style="font-size:14px; font-weight:700;">{nombre_est}</span>
        <span class="pill" style="background:{bg_var}; color:{c_var};">{var_e:+.0f} cm</span>
    </div>
    <div style="font-size:24px; font-weight:800; margin:6px 0 2px 0;">{val_e:.2f} m</div>
    <div style="font-size:12px; color:{tema['text_soft']};">{sub_est} {f'· Parte {fecha_parte_est}' if fecha_parte_est else ''}</div>
</div>
            """, unsafe_allow_html=True)
        idx_card += 1

st.write("")
tab_mapa, tab_tabla, tab_cuenca, tab_tecnico = st.tabs([
    "🗺️ Mapa de Avance en Concepción",
    "📅 Proyección Día por Día",
    "📈 Comparativa de Cuenca (90 días)",
    "🎯 Precisión y Calibración Técnica",
])

with tab_mapa:
    opciones_dia = [f"📍 Hoy ({fecha_hoy.strftime('%d/%m/%Y')} · {nivel_hoy:.2f} m real)"] + [
        f"📅 {row['fecha_objetivo']} (+{row['horizonte_dias']}d · {row['nivel_estimado_m']:.2f} m est.)"
        for _, row in df_proj_vista.iterrows()
    ]
    dia_mapa = st.selectbox("Seleccioná el momento a visualizar sobre Concepción:", opciones_dia)
    if dia_mapa.startswith("📍"):
        renderizar_mapa_concepcion(nivel_hoy, f"Hoy {fecha_hoy.strftime('%d/%m/%Y')}", tema)
    else:
        idx_sel = opciones_dia.index(dia_mapa) - 1
        fila_sel = df_proj_vista.iloc[idx_sel]
        renderizar_mapa_concepcion(float(fila_sel["nivel_estimado_m"]), f"Proyección {fila_sel['fecha_objetivo']} (+{fila_sel['horizonte_dias']}d)", tema)

with tab_tabla:
    tabla_mostrar = df_proj_vista[[
        "fecha_objetivo", "horizonte_dias", "nivel_estimado_m",
        "escenario_conservador_p10_m", "escenario_critico_p90_m", "mae_cm", "skill_score_pct",
    ]].copy()
    tabla_mostrar.columns = ["Fecha", "Días", "Estimado (m)", "Conservador P10 (m)", "Crítico P90 (m)", "Margen MAE (cm)", "Mejora vs Base (%)"]
    st.dataframe(tabla_mostrar, use_container_width=True, hide_index=True)
    st.download_button(
        label="⬇️ Descargar proyección en CSV",
        data=tabla_mostrar.to_csv(index=False).encode("utf-8"),
        file_name=f"proyeccion_concepcion_{fecha_hoy.strftime('%Y%m%d')}.csv",
        mime="text/csv",
    )

with tab_cuenca:
    cols_graf = [
        c for c in ["concepcion", "vallemi", "isla_margarita", "fuerte_olimpo", "rosario", "asuncion"]
        if c in df_hist.columns
    ]
    df_cuenca_90 = df_hist[cols_graf].tail(90).reset_index()
    fig_cuenca = px.line(df_cuenca_90, x="fecha", y=cols_graf, labels={"fecha": "Fecha", "value": "Altura (m)", "variable": "Estación"}, template=tema["plotly_template"])
    fig_cuenca.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color=tema["text_main"]), xaxis=dict(gridcolor=tema["grid_color"]), yaxis=dict(gridcolor=tema["grid_color"]), height=420, hovermode="x unified")
    st.plotly_chart(fig_cuenca, use_container_width=True)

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