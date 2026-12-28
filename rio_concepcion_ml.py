#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Motor Predictivo Integral del Nivel del Río Paraguay en Concepción (v8.0)
Fuentes oficiales:
  - DMH Paraguay: 10 estaciones convencionales + automática Río Ypané + pluviómetros
  - Open-Meteo: precipitación diaria (5 puntos), intensidad horaria (1h/3h/6h), ET0 y humedad del suelo (0-28 cm)
  - NOAA CPC: Índice ONI mensual y anomalía semanal Niño 3.4
  - RSS local: caché diario de noticias y acciones (noticias_concepcion.py)
"""

import argparse
import datetime
import json
import logging
import os
import re
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

try:
    from zoneinfo import ZoneInfo
except ImportError:
    ZoneInfo = None

# ==============================================================================
# CONFIGURACIÓN GLOBAL Y RUTAS
# ==============================================================================
BASE_DIR = Path("./datos_rio_concepcion")
ARCHIVO_HISTORICO = BASE_DIR / "historico_diario.csv"
ARCHIVO_PROYECCION = BASE_DIR / "proyeccion_actual.csv"
ARCHIVO_HIST_PROJ = BASE_DIR / "historial_proyecciones.csv"
ARCHIVO_AUDITORIA = BASE_DIR / "auditoria_precision.csv"
ARCHIVO_VALIDACION = BASE_DIR / "validacion_modelo.json"
ARCHIVO_RIESGO = BASE_DIR / "riesgo_repunte.json"
ARCHIVO_LLUVIA_PREVISTA = BASE_DIR / "lluvia_prevista.csv"  # Lo que se preveía en cada emisión
ARCHIVO_BASE_LARGA = BASE_DIR / "historico_largo.csv.gz"  # Base fija 1954-2025: no se vuelve a descargar
ARCHIVO_METADATOS = BASE_DIR / "metadatos_fuentes.json"
ARCHIVO_NOTICIAS = BASE_DIR / "noticias_locales.json"
ARCHIVO_IMPORTANCIA = BASE_DIR / "importancia_variables.json"

URL_DMH_PAGINADO = "https://www.meteorologia.gov.py/nivel-rio/vermas_convencional.php"
URL_DMH_RECIENTE = "https://www.meteorologia.gov.py/nivel-rio/vermas.php"
URL_DMH_AUTOMATICA = "https://www.meteorologia.gov.py/nivel-rio/indexautomatica.php"
URL_DMH_PRECIP_AUTO = "https://www.meteorologia.gov.py/precipitacion-automatica/"
URL_OPEN_METEO_FORECAST = "https://api.open-meteo.com/v1/forecast"
URL_OPEN_METEO_ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
URL_OPEN_METEO_ENSAMBLE = "https://ensemble-api.open-meteo.com/v1/ensemble"
URL_NOAA_ONI = "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt"
URL_NOAA_WEEKLY_SST = "https://www.cpc.ncep.noaa.gov/data/indices/wksst9120.for"

CODIGOS_ESTACIONES_DMH = {
    "concepcion": "2000086134",
    "vallemi": "2000086088",
    "isla_margarita": "2000086009",
    "puerto_murtinho": "2000082002",
    "fuerte_olimpo": "2000086010",
    "bahia_negra": "2000086033",
    "ladario": "2000082001",
    "rosario": "2000086183",
    "asuncion": "2000086218",
    "paso_de_patria": "2000086258",
}

INFO_ESTACIONES = {
    "concepcion": ("Concepción (Puerto Principal)", "Estación objetivo"),
    "vallemi": ("Vallemí", "Aguas arriba · Tránsito 2-4 días"),
    "isla_margarita": ("Isla Margarita", "Aguas arriba · Tránsito 5-7 días"),
    "puerto_murtinho": ("Puerto Murtinho (BR)", "Aguas arriba · Tránsito 5-7 días"),
    "fuerte_olimpo": ("Fuerte Olimpo", "Aguas arriba · Tránsito 7-10 días"),
    "bahia_negra": ("Bahía Negra", "Cuenca alta · Tránsito 12-15 días"),
    "ladario": ("Puerto Ladário (BR)", "Pantanal · Onda lenta 30-45 días"),
    "rosario": ("Puerto Rosario", "Aguas abajo (165 km) · Remanso cercano"),
    "asuncion": ("Asunción", "Aguas abajo (310 km) · Pendiente media"),
    "paso_de_patria": ("Paso de Patria (Río Paraná)", "Desembocadura · Efecto tapón"),
    "rio_ypane": ("Río Ypané (Azotey)", "Afluente local · Repunte rápido"),
}

PAGINAS_BACKFILL_INICIAL = 120
MINIMO_DIAS_HISTORICO_LARGO = 1200

LIMITES_FISICOS = {
    "concepcion": (-1.0, 12.0),
    "vallemi": (-1.0, 12.0),
    "isla_margarita": (-1.5, 11.0),
    "puerto_murtinho": (-1.5, 11.0),
    "fuerte_olimpo": (-2.5, 12.0),
    "bahia_negra": (-2.0, 10.0),
    "ladario": (-1.5, 8.0),
    "rosario": (-1.0, 12.0),
    "asuncion": (-1.5, 11.0),
    "paso_de_patria": (-1.0, 13.0),
    "rio_ypane": (-0.5, 10.0),
}

PUNTOS_CLIMA = {
    "conc": (-23.40, -57.43),
    "vallemi": (-22.16, -57.95),
    "fuerte_olimpo": (-21.04, -57.87),
    "paso_barreto": (-23.06, -57.10),
    "san_carlos_apa": (-22.26, -57.28),
}

UMBRAL_ALERTA = 5.50
UMBRAL_CRITICO = 6.50
UMBRAL_DESASTRE = 7.13
UMBRAL_BARRERA_8M = 8.00
RECORD_HISTORICO_1992 = 8.66
COTA_CORONAMIENTO_MURO = 9.00

# Modelo
NOMBRE_MODELO = "Mezcla v7 (lineal + HistGB + XGB, historial largo)"  # Mismo nombre en v8: solo cambió la lluvia desde el día 10
ESQUEMA_VALIDACION = "v8_mezcla"
ESTACIONES_MODELO = ["concepcion", "vallemi", "fuerte_olimpo", "bahia_negra", "rosario", "asuncion", "isla_margarita"]
PESOS_LLUVIA_CUENCA = {"lluvia_conc": 0.50, "lluvia_vallemi": 0.35, "lluvia_fuerte_olimpo": 0.15}
DIAS_CONFIABLES = 7       # Desde aquí el pronóstico se muestra como tendencia incierta
INICIO_ENTRENAMIENTO = pd.Timestamp("1966-01-01")
OBJETIVOS_REPUNTE = {"20cm_7d": (0.20, 7), "20cm_15d": (0.20, 15), "50cm_15d": (0.50, 15)}
RIESGO_MEDIO, RIESGO_ALTO = 0.15, 0.35  # Probabilidad desde la que se avisa
HORIZONTES_IMPORTANCIA = {2: "corto_1_3d", 6: "medio_4_8d", 12: "largo_9_15d"}
CRECIDAS_VALIDACION = [
    ("1979-01-01", "1980-12-31"), ("1982-01-01", "1983-12-31"), ("1988-01-01", "1988-12-31"), ("1992-01-01", "1992-12-31"),
    ("1995-01-01", "1995-12-31"), ("2014-01-01", "2014-12-31"), ("2018-01-01", "2019-12-31"), ("2023-01-01", "2023-12-31"),
    ("2026-11-01", "2027-12-31"),
]

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")
ARCHIVO_AVISOS = BASE_DIR / "estado_avisos.json"
HORAS_ENTRE_CORRIDAS = 6  # Sin parte nuevo, el pronóstico se rehace como mucho cada tantas horas
HORA_LIMITE_PARTE = 18  # Desde esta hora se avisa si falta el parte del día

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    force=True,
)
log = logging.getLogger("RioConcepcionML")


def obtener_hora_paraguay() -> datetime.datetime:
    try:
        if ZoneInfo is not None:
            return datetime.datetime.now(ZoneInfo("America/Asuncion"))
    except Exception:
        pass
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=-3)))


def crear_sesion_http() -> requests.Session:
    sesion = requests.Session()
    reintentos = Retry(
        total=3,
        backoff_factor=1.2,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET", "POST", "HEAD"],
    )
    adaptador = HTTPAdapter(max_retries=reintentos, pool_connections=12, pool_maxsize=12)
    sesion.mount("https://", adaptador)
    sesion.mount("http://", adaptador)
    sesion.headers.update({
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    })
    return sesion


def normalizar_texto(texto: str) -> str:
    texto = unicodedata.normalize("NFKD", str(texto))
    texto = "".join(c for c in texto if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", texto).strip().lower()


# ==============================================================================
# 1. EXTRACCIÓN CONCURRENTE DE DATOS DMH
# ==============================================================================
def parsear_html_dmh(html: str) -> dict:
    registros = {}
    soup = BeautifulSoup(html, "html.parser")
    for tr in soup.find_all("tr"):
        tds = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
        if len(tds) >= 2:
            m_fecha = re.search(r"(\d{2}-\d{2}-\d{4})", tds[0])
            m_val = re.search(r"(-?\d+[.,]\d+)", tds[1])
            if m_fecha and m_val:
                try:
                    fecha = pd.to_datetime(m_fecha.group(1), format="%d-%m-%Y")
                    registros[fecha] = float(m_val.group(1).replace(",", "."))
                except ValueError:
                    continue

    if not registros:
        match_cats = re.search(r"categories\s*:\s*\[([^\]]+)\]", html)
        match_data = re.search(r"data\s*:\s*\[([0-9.,\s-]+)\]", html)
        if match_cats and match_data:
            fechas_raw = re.findall(r"['\"](\d{2}-\d{2}-\d{4})['\"]", match_cats.group(1))
            valores_raw = [v.strip() for v in match_data.group(1).split(",") if v.strip()]
            if len(fechas_raw) == len(valores_raw):
                for f_str, v_str in zip(fechas_raw, valores_raw):
                    try:
                        fecha = pd.to_datetime(f_str, format="%d-%m-%Y")
                        registros[fecha] = float(v_str)
                    except ValueError:
                        continue
    return registros


def descargar_estacion_dmh(nombre_col: str, codigo: str, max_paginas: int = 1) -> pd.Series:
    sesion = crear_sesion_http()
    acumulado = {}
    for pagina in range(1, max_paginas + 1):
        try:
            resp = sesion.get(URL_DMH_PAGINADO, params={"code": codigo, "page": pagina}, timeout=25)
            resp.raise_for_status()
            nuevos = parsear_html_dmh(resp.text)
            if not nuevos:
                break
            antes = len(acumulado)
            acumulado.update(nuevos)
            if len(acumulado) == antes and pagina > 1:
                break
            if max_paginas > 1:
                time.sleep(0.06)
        except Exception as e:
            if pagina == 1:
                log.warning(f"[{nombre_col}] Error en página 1 ({e}). Probando respaldo...")
                try:
                    resp_alt = sesion.get(URL_DMH_RECIENTE, params={"id": codigo}, timeout=25)
                    resp_alt.raise_for_status()
                    acumulado.update(parsear_html_dmh(resp_alt.text))
                except Exception:
                    pass
            break

    if not acumulado:
        return pd.Series(dtype=float, name=nombre_col)
    return pd.Series(acumulado, name=nombre_col).sort_index()


def obtener_automaticas_dmh() -> tuple[pd.Series, dict]:
    sesion = crear_sesion_http()
    s_ypane = pd.Series(dtype=float, name="rio_ypane")
    info_auto = {"hora_sensor": "No disponible", "lluvia_auto_conc_mm": None}
    try:
        resp = sesion.get(URL_DMH_AUTOMATICA, timeout=18)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        registros = {}
        for tr in soup.find_all("tr"):
            fila_txt = normalizar_texto(tr.get_text(" ", strip=True))
            if "ypane" in fila_txt or "azotey" in fila_txt:
                texto_completo = " ".join(td.get_text(" ", strip=True) for td in tr.find_all("td"))
                m_fecha = re.search(r"(\d{2}-\d{2}-\d{4})", texto_completo)
                m_hora = re.search(r"(\d{2}:\d{2})", texto_completo)
                m_nivel = re.search(r"(-?\d+[.,]\d+)\s*m", texto_completo)
                if m_fecha and m_nivel:
                    fecha = pd.to_datetime(m_fecha.group(1), format="%d-%m-%Y")
                    registros[fecha] = float(m_nivel.group(1).replace(",", "."))
                    if m_hora:
                        info_auto["hora_sensor"] = f"{m_fecha.group(1)} {m_hora.group(1)}"
        if registros:
            s_ypane = pd.Series(registros, name="rio_ypane").sort_index()
    except Exception:
        pass

    try:
        resp_p = sesion.get(URL_DMH_PRECIP_AUTO, timeout=18)
        if resp_p.status_code == 200:
            soup_p = BeautifulSoup(resp_p.text, "html.parser")
            for tr in soup_p.find_all("tr"):
                fila_txt = normalizar_texto(tr.get_text(" ", strip=True))
                if "concepcion" in fila_txt:
                    nums = re.findall(r"(\d+[.,]\d+)", fila_txt)
                    if nums:
                        info_auto["lluvia_auto_conc_mm"] = float(nums[-1].replace(",", "."))
                        break
    except Exception:
        pass

    return s_ypane, info_auto


def obtener_datos_dmh(paginas_por_estacion: int = 1) -> tuple[pd.DataFrame, dict]:
    log.info(f"Descargando 10 estaciones DMH en paralelo ({paginas_por_estacion} pág./estación)...")
    series = {}
    with ThreadPoolExecutor(max_workers=10) as executor:
        futuros = {
            executor.submit(descargar_estacion_dmh, col, cod, paginas_por_estacion): col
            for col, cod in CODIGOS_ESTACIONES_DMH.items()
        }
        for fut in as_completed(futuros):
            col = futuros[fut]
            s = fut.result()
            series[col] = s
            log.info(f"  -> {col}: {len(s)} registros obtenidos.")

    s_ypane, info_auto = obtener_automaticas_dmh()
    if not s_ypane.empty:
        series["rio_ypane"] = s_ypane

    df = pd.DataFrame({c: series[c] for c in [*CODIGOS_ESTACIONES_DMH, "rio_ypane"] if c in series})
    if df.empty:
        return df, info_auto
    df.index = pd.to_datetime(df.index)
    df.index.name = "fecha"
    return df.sort_index(), info_auto


# ==============================================================================
# 2. SANEAMIENTO, CLIMA (DIARIO + INTENSIDAD HORARIA) E ÍNDICES NOAA
# ==============================================================================
def sanear_datos_hidrometricos(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if df.empty:
        return df
    df = df[~df.index.duplicated(keep="last")].sort_index().asfreq("D")
    for col, (vmin, vmax) in LIMITES_FISICOS.items():
        if col not in df.columns:
            df[col] = np.nan
            continue
        fuera_rango = (df[col] < vmin) | (df[col] > vmax)
        if fuera_rango.any():
            df.loc[fuera_rango, col] = np.nan
        umbral_salto = 1.35 if col in ("paso_de_patria", "rio_ypane") else 0.85
        atipicos = df[col].diff().abs() > umbral_salto
        if atipicos.any():
            df.loc[atipicos, col] = np.nan
    cols_rio = [c for c in LIMITES_FISICOS.keys() if c in df.columns]
    ultima_lectura = df["concepcion"].last_valid_index()
    df[cols_rio] = df[cols_rio].interpolate(method="time", limit=5)
    # Otra estación puede traer una fecha más nueva: Concepción nunca se estira más allá de su última lectura real.
    return df if ultima_lectura is None else df.loc[:ultima_lectura]


def _descargar_serie_horaria_lluvia(sesion, lat, lon, fecha_inicio, hoy) -> pd.Series:
    dias_atras = max(14, (hoy - fecha_inicio).days + 2)
    partes = []
    if dias_atras > 85:
        r_arch = sesion.get(
            URL_OPEN_METEO_ARCHIVE,
            params={
                "latitude": lat, "longitude": lon,
                "start_date": fecha_inicio.strftime("%Y-%m-%d"),
                "end_date": (hoy - pd.Timedelta(days=6)).strftime("%Y-%m-%d"),
                "hourly": "precipitation", "timezone": "America/Asuncion",
            },
            timeout=40,
        )
        if r_arch.status_code == 200:
            h_a = r_arch.json()["hourly"]
            partes.append(pd.Series(h_a["precipitation"], index=pd.to_datetime(h_a["time"])))

    r_fc = sesion.get(
        URL_OPEN_METEO_FORECAST,
        params={
            "latitude": lat, "longitude": lon, "hourly": "precipitation",
            "past_days": min(90, dias_atras), "forecast_days": 16, "timezone": "America/Asuncion",
        },
        timeout=25,
    )
    if r_fc.status_code == 200:
        h_f = r_fc.json()["hourly"]
        partes.append(pd.Series(h_f["precipitation"], index=pd.to_datetime(h_f["time"])))

    if not partes:
        return pd.Series(dtype=float)
    s_h = pd.concat(partes)
    return s_h[~s_h.index.duplicated(keep="last")].sort_index().fillna(0.0)


def obtener_clima_open_meteo(fecha_inicio: pd.Timestamp) -> pd.DataFrame:
    sesion = crear_sesion_http()
    hoy = pd.Timestamp(obtener_hora_paraguay().date())
    dias_atras = max(14, (hoy - fecha_inicio).days + 2)
    columnas_clima = {}

    for nombre, (lat, lon) in PUNTOS_CLIMA.items():
        partes_lluvia, partes_et0 = [], []
        if dias_atras > 85:
            try:
                r_arch = sesion.get(
                    URL_OPEN_METEO_ARCHIVE,
                    params={
                        "latitude": lat, "longitude": lon,
                        "start_date": fecha_inicio.strftime("%Y-%m-%d"),
                        "end_date": (hoy - pd.Timedelta(days=6)).strftime("%Y-%m-%d"),
                        "daily": "precipitation_sum,et0_fao_evapotranspiration",
                        "timezone": "America/Asuncion",
                    },
                    timeout=35,
                )
                r_arch.raise_for_status()
                d_arch = r_arch.json()["daily"]
                idx_arch = pd.to_datetime(d_arch["time"])
                partes_lluvia.append(pd.Series(d_arch["precipitation_sum"], index=idx_arch))
                partes_et0.append(pd.Series(d_arch["et0_fao_evapotranspiration"], index=idx_arch))
            except Exception as e:
                log.warning(f"No se pudo descargar archivo climático ({nombre}): {e}")

        r_fc = sesion.get(
            URL_OPEN_METEO_FORECAST,
            params={
                "latitude": lat, "longitude": lon,
                "daily": "precipitation_sum,et0_fao_evapotranspiration",
                "past_days": min(90, dias_atras), "forecast_days": 16,
                "timezone": "America/Asuncion",
            },
            timeout=25,
        )
        r_fc.raise_for_status()
        d_fc = r_fc.json()["daily"]
        idx_fc = pd.to_datetime(d_fc["time"])
        partes_lluvia.append(pd.Series(d_fc["precipitation_sum"], index=idx_fc))
        partes_et0.append(pd.Series(d_fc["et0_fao_evapotranspiration"], index=idx_fc))

        s_lluvia = pd.concat(partes_lluvia)
        columnas_clima[f"lluvia_{nombre}"] = s_lluvia[~s_lluvia.index.duplicated(keep="last")].sort_index().fillna(0.0)
        if nombre == "conc":
            s_et0 = pd.concat(partes_et0)
            columnas_clima["et0_conc"] = s_et0[~s_et0.index.duplicated(keep="last")].sort_index().ffill().bfill().fillna(3.5)

    try:
        s_hc = _descargar_serie_horaria_lluvia(sesion, *PUNTOS_CLIMA["conc"], fecha_inicio, hoy)
        if not s_hc.empty:
            columnas_clima["lluvia_max_1h"] = s_hc.resample("D").max()
            columnas_clima["lluvia_max_3h"] = s_hc.rolling(3, min_periods=1).sum().resample("D").max()
            columnas_clima["lluvia_max_6h"] = s_hc.rolling(6, min_periods=1).sum().resample("D").max()
    except Exception as e:
        log.info(f"Intensidad horaria de Concepción omitida ({e}).")

    try:
        s_ha = _descargar_serie_horaria_lluvia(sesion, *PUNTOS_CLIMA["paso_barreto"], fecha_inicio, hoy)
        if not s_ha.empty:
            columnas_clima["lluvia_max_6h_afluentes"] = s_ha.rolling(6, min_periods=1).sum().resample("D").max()
    except Exception as e:
        log.info(f"Intensidad horaria de Paso Barreto omitida ({e}).")

    try:
        lat_c, lon_c = PUNTOS_CLIMA["conc"]
        partes_sm0, partes_sm1 = [], []
        if dias_atras > 85:
            r_sm_arch = sesion.get(
                URL_OPEN_METEO_ARCHIVE,
                params={
                    "latitude": lat_c, "longitude": lon_c,
                    "start_date": fecha_inicio.strftime("%Y-%m-%d"),
                    "end_date": (hoy - pd.Timedelta(days=6)).strftime("%Y-%m-%d"),
                    "hourly": "soil_moisture_0_to_7cm,soil_moisture_7_to_28cm",
                    "timezone": "America/Asuncion",
                },
                timeout=40,
            )
            if r_sm_arch.status_code == 200:
                h_a = r_sm_arch.json()["hourly"]
                idx_h = pd.to_datetime(h_a["time"])
                partes_sm0.append(pd.Series(h_a["soil_moisture_0_to_7cm"], index=idx_h).resample("D").mean())
                partes_sm1.append(pd.Series(h_a["soil_moisture_7_to_28cm"], index=idx_h).resample("D").mean())

        r_sm_fc = sesion.get(
            URL_OPEN_METEO_FORECAST,
            params={
                "latitude": lat_c, "longitude": lon_c,
                "hourly": "soil_moisture_0_to_7cm,soil_moisture_7_to_28cm",
                "past_days": min(90, dias_atras), "forecast_days": 16,
                "timezone": "America/Asuncion",
            },
            timeout=25,
        )
        if r_sm_fc.status_code == 200:
            h_f = r_sm_fc.json()["hourly"]
            idx_hf = pd.to_datetime(h_f["time"])
            partes_sm0.append(pd.Series(h_f["soil_moisture_0_to_7cm"], index=idx_hf).resample("D").mean())
            partes_sm1.append(pd.Series(h_f["soil_moisture_7_to_28cm"], index=idx_hf).resample("D").mean())

        if partes_sm0:
            sm0 = pd.concat(partes_sm0)
            columnas_clima["humedad_suelo_0_7cm"] = sm0[~sm0.index.duplicated(keep="last")].sort_index().ffill().bfill()
        if partes_sm1:
            sm1 = pd.concat(partes_sm1)
            columnas_clima["humedad_suelo_7_28cm"] = sm1[~sm1.index.duplicated(keep="last")].sort_index().ffill().bfill()
    except Exception as e:
        log.info(f"Humedad volumétrica directa omitida ({e}); se usará índice API.")

    df_clima = pd.DataFrame(columnas_clima)
    df_clima.index.name = "fecha"
    return df_clima


def obtener_ensamble_lluvia() -> pd.DataFrame:
    """Lluvia diaria de la cuenca según los 31 escenarios del ensamble GFS (una columna por escenario). Vacío si falla."""
    try:
        sesion, total = crear_sesion_http(), 0.0
        for col, peso in PESOS_LLUVIA_CUENCA.items():
            lat, lon = PUNTOS_CLIMA[col.removeprefix("lluvia_")]
            r = sesion.get(URL_OPEN_METEO_ENSAMBLE, timeout=30, params={
                "latitude": lat, "longitude": lon, "hourly": "precipitation", "models": "gfs_seamless", "forecast_days": 16, "timezone": "America/Asuncion"})
            r.raise_for_status()
            d = pd.DataFrame(r.json()["hourly"])
            total = total + peso * d.drop(columns="time").set_index(pd.to_datetime(d["time"])).resample("D").sum(min_count=20)
        return total.dropna(axis=1, how="all")
    except Exception as e:
        log.warning(f"Escenarios de lluvia no disponibles ({e}).")
        return pd.DataFrame()


def guardar_lluvia_prevista(clima: pd.DataFrame, ensamble: pd.DataFrame, emision: pd.Timestamp):
    """Archiva lo que se preveía en cada emisión, para medir después el error real del pronóstico."""
    lluvia = sum(p * clima[c] for c, p in PESOS_LLUVIA_CUENCA.items())
    df = pd.DataFrame({"lluvia_mm": lluvia[lluvia.index > emision]})
    if not ensamble.empty:
        df = df.join(ensamble.quantile([0.1, 0.5, 0.9], axis=1).T.set_axis(["p10_mm", "p50_mm", "p90_mm"], axis=1))
    df = df.round(1).rename_axis("fecha_objetivo").reset_index()
    df.insert(0, "fecha_emision", str(emision.date()))
    df["fecha_objetivo"] = df["fecha_objetivo"].dt.strftime("%Y-%m-%d")
    previo = [pd.read_csv(ARCHIVO_LLUVIA_PREVISTA)] if ARCHIVO_LLUVIA_PREVISTA.exists() else []
    pd.concat([*previo, df], ignore_index=True).drop_duplicates(["fecha_emision", "fecha_objetivo"], keep="last").to_csv(ARCHIVO_LLUVIA_PREVISTA, index=False)


def obtener_indices_noaa() -> tuple[pd.Series, float]:
    sesion = crear_sesion_http()
    mapa_trim = {
        "DJF": 1, "JFM": 2, "FMA": 3, "MAM": 4, "AMJ": 5, "MJJ": 6,
        "JJA": 7, "JAS": 8, "ASO": 9, "SON": 10, "OND": 11, "NDJ": 12,
    }
    serie_oni_diaria = pd.Series(dtype=float)
    nino34_semanal = 0.0
    try:
        resp = sesion.get(URL_NOAA_ONI, timeout=20)
        resp.raise_for_status()
        registros = {}
        for linea in resp.text.splitlines():
            partes = linea.split()
            if len(partes) >= 4 and partes[0] in mapa_trim and partes[1].isdigit():
                registros[pd.Timestamp(year=int(partes[1]), month=mapa_trim[partes[0]], day=15)] = float(partes[-1])
        serie_mensual = pd.Series(registros).sort_index()
        rango = pd.date_range(
            serie_mensual.index.min(),
            pd.Timestamp(obtener_hora_paraguay().date()) + pd.Timedelta(days=30),
            freq="D",
        )
        serie_oni_diaria = serie_mensual.reindex(rango).ffill().bfill()
    except Exception:
        pass

    try:
        resp_w = sesion.get(URL_NOAA_WEEKLY_SST, timeout=20)
        if resp_w.status_code == 200:
            lineas_w = [l for l in resp_w.text.splitlines() if re.match(r"^\s*\d{2}[A-Z]{3}\d{4}", l)]
            if lineas_w:
                nums = re.findall(r"-?\d+\.\d+", lineas_w[-1])
                if len(nums) >= 6:
                    nino34_semanal = float(nums[5])
    except Exception:
        pass

    return serie_oni_diaria, nino34_semanal


def calcular_riesgo_pluvial(lluvia_24h: float, lluvia_max_1h: float, lluvia_max_3h: float, nivel_rio: float) -> dict:
    factor_bloqueo = float(np.clip((nivel_rio - 6.00) / 2.50, 0.0, 1.0))
    pts_acum = min(40.0, (max(0.0, lluvia_24h) / 120.0) * 40.0)
    pts_1h = min(20.0, (max(0.0, lluvia_max_1h) / 35.0) * 20.0)
    pts_3h = min(20.0, (max(0.0, lluvia_max_3h) / 60.0) * 20.0)
    pts_bloqueo = factor_bloqueo * 20.0
    score = int(round(min(100.0, pts_acum + pts_1h + pts_3h + pts_bloqueo)))

    if score >= 75:
        nivel, color_key = "Extremo", "danger"
        resumen = "Alta probabilidad de anegamiento brusco en barrios bajos y desborde de arroyos internos."
    elif score >= 50:
        nivel, color_key = "Alto", "warning"
        resumen = "Riesgo elevado en Calaverita, San Antonio y Zanja León."
    elif score >= 25:
        nivel, color_key = "Moderado", "accent"
        resumen = "Presión pluvial manejable, aunque el río alto frena el escurrimiento."
    else:
        nivel, color_key = "Bajo", "success"
        resumen = "Sin tormentas bruscas inmediatas; el comportamiento responde principalmente a la onda fluvial."

    return {"score": score, "nivel": nivel, "color_key": color_key, "resumen": resumen}


def guardar_metadatos_fuentes(df_rio, ultimas_fechas_reales, info_auto, nino34_semanal):
    ahora_py = obtener_hora_paraguay()
    sesion = crear_sesion_http()
    last_mod_dmh = "No informado"
    try:
        head_dmh = sesion.head(URL_DMH_PAGINADO, params={"code": "2000086134", "page": 1}, timeout=10)
        if "Last-Modified" in head_dmh.headers:
            last_mod_dmh = head_dmh.headers["Last-Modified"]
    except Exception:
        pass

    fecha_conc = ultimas_fechas_reales.get("concepcion", df_rio.index.max())
    p98_hist = float(df_rio["concepcion"].dropna().quantile(0.98)) if "concepcion" in df_rio.columns else 8.30
    ultima_1h = float(df_rio["lluvia_max_1h"].dropna().iloc[-1]) if "lluvia_max_1h" in df_rio.columns and df_rio["lluvia_max_1h"].notna().any() else None
    ultima_3h = float(df_rio["lluvia_max_3h"].dropna().iloc[-1]) if "lluvia_max_3h" in df_rio.columns and df_rio["lluvia_max_3h"].notna().any() else None

    metadatos = {
        "ultima_ejecucion_bot": ahora_py.strftime("%d/%m/%Y %H:%M:%S (PY)"),
        "dmh_fecha_parte_concepcion": fecha_conc.strftime("%d/%m/%Y"),
        "dmh_hora_lectura_oficial": "07:00 AM (Hora oficial regla DMH)",
        "dmh_cabecera_servidor": last_mod_dmh,
        "dmh_automatica_sensor": info_auto.get("hora_sensor", "No disponible"),
        "dmh_lluvia_auto_conc_mm": info_auto.get("lluvia_auto_conc_mm"),
        "dmh_fechas_por_estacion": {est: f_est.strftime("%d/%m/%Y") for est, f_est in ultimas_fechas_reales.items()},
        "open_meteo_actualizacion": f"Sincronizado {ahora_py.strftime('%d/%m/%Y %H:%M')} PY (ciclo 6h)",
        "lluvia_max_1h_conc_mm": round(ultima_1h, 1) if ultima_1h is not None else None,
        "lluvia_max_3h_conc_mm": round(ultima_3h, 1) if ultima_3h is not None else None,
        "umbral_p98_historico_m": round(p98_hist, 2),
        "cota_coronamiento_muro_m": COTA_CORONAMIENTO_MURO,
        "noaa_oni_ultimo_valor": round(float(df_rio["oni"].dropna().iloc[-1]), 2) if "oni" in df_rio.columns and df_rio["oni"].notna().any() else 0.0,
        "noaa_nino34_semanal": round(float(nino34_semanal), 2),
    }
    ARCHIVO_METADATOS.write_text(json.dumps(metadatos, indent=2, ensure_ascii=False), encoding="utf-8")
    return metadatos


def sincronizar_base_datos(paginas_backfill: int = PAGINAS_BACKFILL_INICIAL):
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    df_previo = pd.read_csv(ARCHIVO_HISTORICO, parse_dates=["fecha"]).set_index("fecha") if ARCHIVO_HISTORICO.exists() else pd.DataFrame()
    paginas_a_bajar = paginas_backfill if len(df_previo) < MINIMO_DIAS_HISTORICO_LARGO else 2
    df_dmh_nuevo, info_auto = obtener_datos_dmh(paginas_por_estacion=paginas_a_bajar)
    df_rio = df_dmh_nuevo.combine_first(df_previo) if not df_previo.empty else df_dmh_nuevo
    ultimas_fechas_reales = {col: df_rio[col].dropna().index.max() for col in LIMITES_FISICOS.keys() if col in df_rio.columns and df_rio[col].notna().any()}
    df_rio = sanear_datos_hidrometricos(df_rio)
    df_rio = df_rio[df_rio["concepcion"].notna()]
    if df_rio.empty:
        raise RuntimeError("No se obtuvieron mediciones válidas de Concepción desde la DMH.")
    cols_est = [c for c in LIMITES_FISICOS.keys() if c in df_rio.columns]
    df_rio[cols_est] = df_rio[cols_est].ffill(limit=2)
    df_clima = obtener_clima_open_meteo(df_rio.index.min())
    # Si el archivo climático falla, se conserva lo ya guardado en vez de reemplazarlo por ceros.
    df_clima = df_clima.combine_first(df_previo[[c for c in df_clima.columns if c in df_previo.columns]])
    serie_oni, nino34_semanal = obtener_indices_noaa()
    for col in df_clima.columns:
        df_rio[col] = df_clima[col].reindex(df_rio.index).fillna(0.0) if col.startswith("lluvia_") else df_clima[col].reindex(df_rio.index).ffill().bfill()
    df_rio["oni"] = serie_oni.reindex(df_rio.index).ffill().bfill() if not serie_oni.empty else 0.0
    lluvia_auto_hoy = info_auto.get("lluvia_auto_conc_mm")
    if lluvia_auto_hoy is not None and "lluvia_conc" in df_clima.columns:
        hoy_idx = df_rio.index.max()
        if hoy_idx in df_clima.index and lluvia_auto_hoy > df_clima.loc[hoy_idx, "lluvia_conc"]:
            df_clima.loc[hoy_idx, "lluvia_conc"] = float(lluvia_auto_hoy)
            df_rio.loc[hoy_idx, "lluvia_conc"] = float(lluvia_auto_hoy)
    df_rio.reset_index().to_csv(ARCHIVO_HISTORICO, index=False)
    guardar_metadatos_fuentes(df_rio, ultimas_fechas_reales, info_auto, nino34_semanal)
    log.info(f"Histórico consolidado: {len(df_rio)} días reales ({df_rio.index.min().date()} a {df_rio.index.max().date()}).")
    return df_rio, df_clima, ultimas_fechas_reales


# ==============================================================================
# 3. MODELO: MEZCLA ENTRENADA CON EL HISTORIAL LARGO (DESDE 1966)
# ==============================================================================
def calcular_api_saturacion(serie_lluvia: pd.Series, k: float = 0.90) -> pd.Series:
    valores = serie_lluvia.fillna(0.0).values
    api = np.zeros_like(valores, dtype=float)
    for i in range(len(valores)):
        api[i] = valores[i] if i == 0 else k * api[i - 1] + valores[i]
    return pd.Series(api, index=serie_lluvia.index)


def unir_historial_largo(df: pd.DataFrame, df_clima: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Suma la base histórica fija a los datos diarios. Donde se superponen, manda el dato diario."""
    niveles = df[[c for c in ESTACIONES_MODELO if c in df.columns]]
    lluvia_guardada = df[[c for c in PESOS_LLUVIA_CUENCA if c in df.columns]]
    clima = df_clima[[c for c in PESOS_LLUVIA_CUENCA if c in df_clima.columns]].combine_first(lluvia_guardada)
    if ARCHIVO_BASE_LARGA.exists():
        base = pd.read_csv(ARCHIVO_BASE_LARGA, parse_dates=["fecha"]).set_index("fecha")
        niveles = niveles.combine_first(base[[c for c in ESTACIONES_MODELO if c in base.columns]])
        clima = clima.combine_first(base[list(PESOS_LLUVIA_CUENCA)])
    else:
        log.warning("Falta %s: el modelo se entrena solo con los datos recientes.", ARCHIVO_BASE_LARGA.name)
    return niveles.sort_index().asfreq("D"), clima.sort_index().asfreq("D")


def dias_lluvia_prevista(h: int) -> int:
    """Días de lluvia prevista que usa cada plazo. Probado con pronósticos reales archivados de 2024 a 2026."""
    return min(h, 5) if h < 10 else 7


def construir_variables(niveles: pd.DataFrame, clima: pd.DataFrame, h: int) -> tuple[pd.DataFrame, pd.Series]:
    """Variables conocidas al emitir (más la lluvia prevista) y cambio de nivel a h días."""
    conc = niveles["concepcion"]
    corto = lambda e: "conc" if e == "concepcion" else e
    X = {f"{corto(e)}_diff_{k}d": niveles[e].diff(k) for e in ESTACIONES_MODELO for k in (1, 2, 3, 5, 7, 14)}
    for e in ESTACIONES_MODELO[1:]:
        X[f"gradiente_{e}_conc"] = niveles[e] - conc
    X["nivel_conc"] = conc

    # El índice se extiende hasta el último día previsto: si no, el día de emisión se queda sin lluvia futura.
    dias = pd.date_range(min(niveles.index[0], clima.index[0]), max(niveles.index[-1], clima.index[-1]))
    lluvia = sum(peso * clima[col] for col, peso in PESOS_LLUVIA_CUENCA.items()).reindex(dias)
    tope = dias_lluvia_prevista(h)
    X["lluvia_cuenca_futura_h"] = lluvia.rolling(tope, min_periods=1).sum().shift(-tope)
    X["lluvia_cuenca_pasada_7d"] = lluvia.rolling(7, min_periods=1).sum()
    X["lluvia_cuenca_pasada_30d"] = lluvia.rolling(30, min_periods=1).sum()
    X["api_saturacion_suelo"] = calcular_api_saturacion(lluvia)
    angulo = 2 * np.pi * niveles.index.day_of_year / 365.25
    X["sin_anio"], X["cos_anio"] = pd.Series(np.sin(angulo), niveles.index), pd.Series(np.cos(angulo), niveles.index)
    X = pd.DataFrame({k: v.reindex(niveles.index) for k, v in X.items()})
    return X, conc.shift(-h) - conc


def filas_entrenables(X: pd.DataFrame, y: pd.Series) -> pd.DatetimeIndex:
    return X.index[y.notna() & (X.index >= INICIO_ENTRENAMIENTO)]


def calcular_pesos_muestra(fechas: pd.DatetimeIndex, conc: pd.Series) -> np.ndarray:
    """Pesan más los años recientes y los días con el río alto."""
    antiguedad = np.asarray((fechas.max() - fechas).days, dtype=float) / 365.25
    n = conc.reindex(fechas).values
    w = np.exp(-antiguedad / 25.0) * (1.0 + 0.65 * (n >= UMBRAL_ALERTA) + 0.60 * (n >= 7.00))
    return w / w.mean()


class MezclaRio:
    """Promedio simple de un modelo lineal robusto, HistGradientBoosting y XGBoost."""

    def __init__(self, hilos: int = 2):
        # Se importan recién al entrenar: el tablero usa este módulo sin entrenar y así abre más rápido.
        from sklearn.ensemble import HistGradientBoostingRegressor
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import HuberRegressor
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from xgboost import XGBRegressor

        self.lineal = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), HuberRegressor(alpha=20.0, epsilon=1.35, max_iter=800))
        self.hgb = HistGradientBoostingRegressor(loss="absolute_error", max_iter=350, learning_rate=0.04, max_leaf_nodes=15,
                                                 min_samples_leaf=40, l2_regularization=2.0, random_state=1)
        self.xgb = XGBRegressor(objective="reg:absoluteerror", n_estimators=400, learning_rate=0.04, max_depth=5, min_child_weight=20,
                                subsample=0.8, colsample_bytree=0.6, reg_lambda=3, n_jobs=hilos, random_state=1)

    def ajustar(self, X: pd.DataFrame, y: pd.Series, w: np.ndarray) -> "MezclaRio":
        # El lineal no usa nivel, época ni Isla Margarita (solo tiene datos desde 2015).
        self.cols_lineal = [c for c in X if c not in ("nivel_conc", "sin_anio", "cos_anio") and "isla_margarita" not in c and X[c].notna().any()]
        self.lineal.fit(X[self.cols_lineal], y, huberregressor__sample_weight=w)
        self.hgb.fit(X, y, sample_weight=w)
        self.xgb.fit(X, y, sample_weight=w)
        return self

    def predecir(self, X: pd.DataFrame) -> pd.DataFrame:
        P = pd.DataFrame({"lineal": self.lineal.predict(X[self.cols_lineal]), "hgb": self.hgb.predict(X), "xgb": self.xgb.predict(X)}, index=X.index)
        return P.assign(mezcla=P.mean(axis=1))


# ==============================================================================
# 4. VALIDACIÓN: CADA CRECIDA SE PRONOSTICA SIN HABERLA VISTO
# ==============================================================================
def clasificar_regimen(nivel, cambio_3d):
    """Situación del río al emitir: el error típico es muy distinto si sube, baja o está en niveles normales."""
    return np.select(
        [np.asarray(nivel) < UMBRAL_ALERTA, np.asarray(cambio_3d) < -0.03, np.asarray(cambio_3d) > 0.03],
        ["normal", "alto_baja", "alto_sube"], default="alto_estable",
    )


def validar_horizonte(niveles: pd.DataFrame, clima: pd.DataFrame, h: int) -> pd.DataFrame:
    X, y = construir_variables(niveles, clima, h)
    conc, idx, partes = niveles["concepcion"], filas_entrenables(X, y), []
    margen = pd.Timedelta(days=h + 15)
    for desde, hasta in CRECIDAS_VALIDACION:
        prueba = idx[(idx >= desde) & (idx <= hasta)]
        if len(prueba) < 20:
            continue
        entrena = idx[(idx < prueba[0] - margen) | (idx > prueba[-1] + margen)]
        P = MezclaRio(hilos=1).ajustar(X.loc[entrena], y[entrena], calcular_pesos_muestra(entrena, conc)).predecir(X.loc[prueba])
        partes.append(P.assign(real=y[prueba], nivel=conc[prueba], cambio_3d=conc.diff(3)[prueba], crecida=desde[:4]))
    V = pd.concat(partes)
    return V.assign(h=h, regimen=clasificar_regimen(V["nivel"], V["cambio_3d"]))


def resumir_validacion(V: pd.DataFrame) -> dict:
    """Errores en cm por plazo y régimen. p10/p90 son los desvíos reales (medido - pronosticado) que arman el rango probable."""
    def medir(g):
        e = (g["real"] - g["mezcla"]) * 100
        cm = lambda v: round(float(v), 1)
        return {
            "casos": int(len(g)), "mae": cm(e.abs().mean()), "rmse": cm(np.sqrt((e ** 2).mean())), "sesgo": cm(-e.mean()),
            "p10": cm(e.quantile(0.10)), "p90": cm(e.quantile(0.90)), "mae_sin_cambio": cm(g["real"].abs().mean() * 100),
            **{f"mae_{m}": cm((g["real"] - g[m]).abs().mean() * 100) for m in ("lineal", "hgb", "xgb")},
        }
    plazos = {}
    for h, g in V.groupby("h"):
        plazos[str(h)] = {"todos": medir(g), "alto": medir(g[g["regimen"] != "normal"]), **{r: medir(x) for r, x in g.groupby("regimen")}}
    return {"esquema": ESQUEMA_VALIDACION, "generado": obtener_hora_paraguay().strftime("%d/%m/%Y"),
            "crecidas": sorted(V["crecida"].unique().tolist()), "plazos": plazos}


def subida_maxima(conc: pd.Series, dias: int) -> pd.Series:
    """Cuánto sube el río, como máximo, en los días siguientes a cada fecha."""
    return pd.concat([conc.shift(-k) for k in range(1, dias + 1)], axis=1).max(axis=1, skipna=False) - conc


def ajustar_clasificadores(X: pd.DataFrame, y: pd.Series, w: np.ndarray):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    logit = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.02, max_iter=2000)).fit(X, y, logisticregression__sample_weight=w)
    arbol = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.04, max_leaf_nodes=12, min_samples_leaf=40, l2_regularization=3, random_state=1).fit(X, y, sample_weight=w)
    return lambda Z: (logit.predict_proba(Z)[:, 1] + arbol.predict_proba(Z)[:, 1]) / 2


def ajustar_curva(subida_prevista: pd.Series, y: pd.Series) -> tuple[float, float]:
    """Convierte la subida que prevé la mezcla en una probabilidad."""
    from sklearn.linear_model import LogisticRegression

    r = LogisticRegression(C=1e3).fit(subida_prevista.to_frame("m") * 10, y)
    return float(r.intercept_[0]), float(r.coef_[0, 0])


def combinar_riesgo(p_clasificadores, subida_prevista, curva) -> np.ndarray:
    """Promedio de los tres modelos: logístico, árboles y la curva sobre la mezcla."""
    p_mezcla = 1 / (1 + np.exp(-(curva[0] + curva[1] * 10 * np.asarray(subida_prevista))))
    return (2 * np.asarray(p_clasificadores) + p_mezcla) / 3


def validar_repunte(niveles: pd.DataFrame, clima: pd.DataFrame, V: pd.DataFrame) -> dict:
    """Mide el riesgo de repunte en cada crecida sin haberla visto, con el río a 5,50 m o más."""
    conc = niveles["concepcion"]
    X, _ = construir_variables(niveles, clima, 5)
    mezcla = V.pivot_table(index=V.index, columns="h", values="mezcla")
    salida = {}
    for clave, (metros, dias) in OBJETIVOS_REPUNTE.items():
        real, previsto = subida_maxima(conc, dias), mezcla.loc[:, :dias].max(axis=1)
        y = (real >= metros).astype(int)
        idx = X.index[real.notna() & (X.index >= INICIO_ENTRENAMIENTO)]
        altos = previsto.index[(conc.reindex(previsto.index) >= UMBRAL_ALERTA) & real.reindex(previsto.index).notna()]
        margen, partes = pd.Timedelta(days=dias + 15), []
        for desde, hasta in CRECIDAS_VALIDACION:
            rango = idx[(idx >= desde) & (idx <= hasta)]
            prueba = rango[rango.isin(altos)]
            if len(prueba) < 5:
                continue
            fuera = lambda i: i[(i < rango[0] - margen) | (i > rango[-1] + margen)]
            tr, cu = fuera(idx), fuera(altos)
            p = ajustar_clasificadores(X.loc[tr], y[tr], calcular_pesos_muestra(tr, conc))(X.loc[prueba])
            partes.append(pd.DataFrame({"p": combinar_riesgo(p, previsto[prueba], ajustar_curva(previsto[cu], y[cu])), "y": y[prueba], "sube": conc.diff(3)[prueba] > 0.03}))
        P = pd.concat(partes)
        P = P[~P["sube"]]  # Lo que importa es avisar cuando el río no está subiendo
        aviso = P["p"] >= RIESGO_MEDIO
        salida[clave] = {
            "curva": ajustar_curva(previsto[altos], y[altos]), "dias_probados": len(P), "repuntes": int(P["y"].sum()),
            "detectados": int((aviso & (P["y"] == 1)).sum()), "avisos": int(aviso.sum()),
        }
    return salida


def cargar_o_validar(niveles, clima, forzar=False, max_dias: int = 15) -> dict:
    if ARCHIVO_VALIDACION.exists() and not forzar:
        val = json.loads(ARCHIVO_VALIDACION.read_text(encoding="utf-8"))
        if val.get("esquema") == ESQUEMA_VALIDACION:
            return val
    log.info("Validando el modelo sobre las crecidas históricas (tarda varios minutos)...")
    from joblib import Parallel, delayed
    partes = Parallel(n_jobs=-1)(delayed(validar_horizonte)(niveles, clima, h) for h in range(1, max_dias + 1))
    V = pd.concat(partes)
    val = {**resumir_validacion(V), "repunte": validar_repunte(niveles, clima, V)}
    ARCHIVO_VALIDACION.write_text(json.dumps(val, indent=1, ensure_ascii=False), encoding="utf-8")
    return val


# ==============================================================================
# 5. PRONÓSTICO
# ==============================================================================
def entrenar_y_predecir(niveles: pd.DataFrame, clima: pd.DataFrame, validacion: dict, ensamble: pd.DataFrame, max_dias: int = 15) -> pd.DataFrame:
    conc = niveles["concepcion"]
    hoy = conc.last_valid_index()
    nivel_actual = float(conc[hoy])
    regimen = str(clasificar_regimen(nivel_actual, nivel_actual - conc.get(hoy - pd.Timedelta(days=3), np.nan)))
    filas, importancia, por_escenario = [], {}, {}

    for h in range(1, max_dias + 1):
        X, y = construir_variables(niveles, clima, h)
        idx = filas_entrenables(X, y)
        if len(idx) < 220:
            raise RuntimeError(f"Solo hay {len(idx)} días para entrenar; se requieren al menos 220.")
        modelo = MezclaRio().ajustar(X.loc[idx], y[idx], calcular_pesos_muestra(idx, conc))
        p = modelo.predecir(X.loc[[hoy]]).iloc[0]
        delta = float(p["mezcla"])
        por_escenario[h] = modelo.predecir(variables_por_escenario(X.loc[[hoy]], ensamble, hoy, h))["mezcla"].values
        v = validacion["plazos"][str(h)]
        e = v.get(regimen, v["alto"])
        # Rango probable: error histórico en esta misma situación, ampliado si los tres modelos no coinciden.
        bajo = min(delta + e["p10"] / 100, p.min())
        alto = max(delta + e["p90"] / 100, p.max())
        filas.append({
            "fecha_emision": hoy.date(), "fecha_objetivo": (hoy + pd.Timedelta(days=h)).date(), "horizonte_dias": h,
            "nivel_actual_m": round(nivel_actual, 2), "delta_estimado_m": round(delta, 3), "nivel_estimado_m": round(nivel_actual + delta, 2),
            "escenario_conservador_p10_m": round(nivel_actual + bajo, 2), "escenario_critico_p90_m": round(nivel_actual + alto, 2),
            "rmse_cm": e["rmse"], "mae_cm": e["mae"], "mae_crecida_cm": v["alto"]["mae"], "sesgo_cm": e["sesgo"],
            "mae_persistencia_cm": e["mae_sin_cambio"], "skill_score_pct": round((1 - e["mae"] / max(e["mae_sin_cambio"], 0.1)) * 100, 1),
            "regimen_extremo": nivel_actual >= 8.30, "modelo_usado": NOMBRE_MODELO, "dias_entrenamiento": len(idx),
        })
        if h in HORIZONTES_IMPORTANCIA:
            try:
                importancia[HORIZONTES_IMPORTANCIA[h]] = medir_importancia(modelo, X.loc[idx], conc, h)
            except Exception:
                # Es informativo: un fallo aquí no debe impedir publicar datos y proyecciones.
                log.exception("No se pudo calcular la importancia de variables a %d días.", h)

    try:
        guardar_riesgo_repunte(niveles, clima, validacion, ensamble, hoy, pd.DataFrame(por_escenario), pd.DataFrame(filas))
    except Exception:
        # Un riesgo viejo confunde más que no mostrar ninguno.
        ARCHIVO_RIESGO.unlink(missing_ok=True)
        log.exception("No se pudo calcular el riesgo de repunte; se continúa sin él.")

    df_proj = pd.DataFrame(filas)
    df_proj.to_csv(ARCHIVO_PROYECCION, index=False)
    previo = [pd.read_csv(ARCHIVO_HIST_PROJ)] if ARCHIVO_HIST_PROJ.exists() else []
    hist_p = pd.concat([*previo, df_proj.astype({"fecha_emision": str, "fecha_objetivo": str})], ignore_index=True)
    # Se incluye el modelo en la clave para conservar lo que pronosticó cada versión el mismo día.
    hist_p.drop_duplicates(subset=["fecha_emision", "fecha_objetivo", "modelo_usado"], keep="last").to_csv(ARCHIVO_HIST_PROJ, index=False)
    if importancia:
        ARCHIVO_IMPORTANCIA.write_text(json.dumps(importancia, indent=2, ensure_ascii=False), encoding="utf-8")
    return df_proj


def texto_probabilidad(p: float) -> str:
    """Los extremos se redondean: con tan pocas crecidas no se puede afirmar un 1 % ni un 99 %."""
    return "Menos de 5 %" if p < 0.05 else "Más de 95 %" if p > 0.95 else f"{p * 100:.0f} %"


def variables_por_escenario(x_hoy: pd.DataFrame, ensamble: pd.DataFrame, hoy: pd.Timestamp, h: int) -> pd.DataFrame:
    """Repite las variables de hoy cambiando solo la lluvia futura por la de cada escenario."""
    if ensamble.empty:
        return x_hoy
    futura = ensamble[ensamble.index > hoy].head(dias_lluvia_prevista(h)).sum()
    return pd.concat([x_hoy] * len(futura), ignore_index=True).assign(lluvia_cuenca_futura_h=futura.values)


def guardar_riesgo_repunte(niveles, clima, validacion, ensamble, hoy, por_escenario: pd.DataFrame, proyeccion: pd.DataFrame):
    """Probabilidad de repunte, escenarios de lluvia y señales de alerta para el tablero."""
    conc = niveles["concepcion"]
    nivel = float(conc[hoy])
    res = {"fecha": str(hoy.date()), "nivel_m": round(nivel, 2), "aplica": nivel >= UMBRAL_ALERTA, "escenarios": len(ensamble.columns), "riesgos": {}}

    if res["aplica"]:
        X, _ = construir_variables(niveles, clima, 5)
        x_esc = variables_por_escenario(X.loc[[hoy]], ensamble, hoy, 5)
        for clave, (metros, dias) in OBJETIVOS_REPUNTE.items():
            real = subida_maxima(conc, dias)
            idx = X.index[real.notna() & (X.index >= INICIO_ENTRENAMIENTO)]
            p = ajustar_clasificadores(X.loc[idx], (real[idx] >= metros).astype(int), calcular_pesos_muestra(idx, conc))(x_esc)
            val = validacion["repunte"][clave]
            prob = float(combinar_riesgo(p, por_escenario.loc[:, :dias].max(axis=1), val["curva"]).mean())
            res["riesgos"][clave] = {
                "cm": round(metros * 100), "dias": dias, "probabilidad": round(prob, 3),
                "nivel": "Alto" if prob >= RIESGO_ALTO else "Medio" if prob >= RIESGO_MEDIO else "Bajo",
                **{k: val[k] for k in ("repuntes", "detectados", "avisos", "dias_probados")},
            }

    if not ensamble.empty:
        futura = ensamble[ensamble.index > hoy]
        cuantiles = (nivel + por_escenario).quantile([0.1, 0.9])
        res["segun_lluvia"] = [{"dias": h, "poca_m": round(float(cuantiles.loc[0.1, h]), 2), "mucha_m": round(float(cuantiles.loc[0.9, h]), 2)} for h in (3, 7, 15)]
        q = futura.head(10).sum().quantile([0.1, 0.5, 0.9]).round(0)
        res["lluvia_10d_mm"] = {"p10": q[0.1], "p50": q[0.5], "p90": q[0.9], "prob_100": round(float((futura.head(10).sum() >= 100).mean()), 3)}

    dv = niveles["vallemi"].loc[:hoy].diff().tail(2) * 100
    lluvia_3d = float(sum(p * clima[c] for c, p in PESOS_LLUVIA_CUENCA.items()).loc[:hoy].tail(3).sum())
    dc = float(conc.loc[:hoy].diff().iloc[-1] * 100)
    venia_bajando = float(conc.loc[:hoy].tail(30).max()) - nivel >= 0.05
    lluvia_10d = res.get("lluvia_10d_mm")
    res["senales"] = [
        {"nombre": "Lluvia fuerte en la cuenca", "activa": bool(lluvia_10d and lluvia_10d["prob_100"] >= 0.25),
         "detalle": f"{round(lluvia_10d['prob_100'] * len(ensamble.columns))} de {len(ensamble.columns)} escenarios superan 100 mm en 10 días" if lluvia_10d else "Sin escenarios de lluvia hoy"},
        {"nombre": "Vallemí vuelve a subir", "activa": bool((dv > 0.5).all()), "detalle": f"Cambió {dv.iloc[0]:+.0f} y {dv.iloc[1]:+.0f} cm en los últimos dos días"},
        {"nombre": "Concepción deja de bajar sin lluvia", "activa": bool(venia_bajando and dc > -0.5 and lluvia_3d < 10),
         "detalle": f"Cambió {dc:+.0f} cm desde el parte anterior, con {lluvia_3d:.0f} mm en 3 días"},
    ]
    ARCHIVO_RIESGO.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")


def _agrupar_categoria_variable(nombre: str) -> str:
    n = nombre.lower()
    if any(k in n for k in ("vallemi", "isla_margarita", "fuerte_olimpo", "bahia_negra")):
        return "Onda del Norte (Cuenca Alta)"
    if any(k in n for k in ("lluvia", "api_saturacion")):
        return "Lluvia y saturación"
    if any(k in n for k in ("rosario", "asuncion")):
        return "Remanso / Aguas Abajo"
    if n in ("sin_anio", "cos_anio"):
        return "Época del año"
    return "Río en Concepción"


def medir_importancia(modelo: MezclaRio, X: pd.DataFrame, conc: pd.Series, h: int) -> dict:
    """Cuánto cambia el pronóstico de la mezcla al desordenar cada variable, en días con el río alto."""
    M = X[conc.reindex(X.index) >= UMBRAL_ALERTA]
    M = M.sample(min(600, len(M)), random_state=1)
    base, orden = modelo.predecir(M)["mezcla"], np.random.default_rng(1).permutation(len(M))
    efecto = pd.Series({c: (modelo.predecir(M.assign(**{c: M[c].values[orden]}))["mezcla"] - base).abs().mean() for c in M})
    pct = efecto / efecto.sum() * 100
    top = pct.sort_values(ascending=False).head(10)
    return {
        "horizonte_rep": h,
        "top_variables": [{"variable": c, "categoria": _agrupar_categoria_variable(c), "peso_pct": round(float(v), 1)} for c, v in top.items()],
        "por_categoria": {k: round(float(v), 1) for k, v in pct.groupby(pct.index.map(_agrupar_categoria_variable)).sum().sort_values(ascending=False).items()},
    }


def clasificar_estado_visual(nivel: float):
    if nivel >= UMBRAL_DESASTRE:
        return "NIVEL DE DESASTRE", "#dc2626", "#fef2f2", "#fecaca"
    if nivel >= UMBRAL_CRITICO:
        return "NIVEL CRÍTICO", "#d97706", "#fffbeb", "#fde68a"
    if nivel >= UMBRAL_ALERTA:
        return "NIVEL DE ALERTA", "#ca8a04", "#fefce8", "#fef08a"
    return "NIVEL NORMAL", "#059669", "#ecfdf5", "#a7f3d0"


def ejecutar_auditoria(df_hist: pd.DataFrame):
    if not ARCHIVO_HIST_PROJ.exists():
        return
    hist_p = pd.read_csv(ARCHIVO_HIST_PROJ)
    hist_p["fecha_objetivo"] = pd.to_datetime(hist_p["fecha_objetivo"])
    reales = df_hist[["concepcion"]].dropna().reset_index()
    reales.columns = ["fecha_objetivo", "nivel_real_m"]
    cruce = pd.merge(hist_p, reales, on="fecha_objetivo", how="inner")
    if not cruce.empty:
        cruce["error_cm"] = ((cruce["nivel_estimado_m"] - cruce["nivel_real_m"]) * 100).round(1)
        cruce["error_abs_cm"] = cruce["error_cm"].abs()
        cruce["fecha_objetivo"] = cruce["fecha_objetivo"].dt.date
        cruce.to_csv(ARCHIVO_AUDITORIA, index=False)


def leer_avisos() -> dict:
    try:
        return json.loads(ARCHIVO_AVISOS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def enviar_telegram(msg: str) -> bool:
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return False
    try:
        r = requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage",
            data={"chat_id": TELEGRAM_CHAT_ID, "text": msg, "parse_mode": "Markdown"},
            timeout=20,
        )
    except requests.RequestException as e:
        # El texto del error incluye la dirección con la clave del bot: solo se registra el tipo.
        log.warning(f"No se pudo enviar el mensaje por Telegram ({type(e).__name__}).")
        return False
    if r.status_code != 200:
        log.warning(f"Telegram rechazó el mensaje (código {r.status_code}).")
    return r.status_code == 200


def avisar_una_vez(clave: str, fecha: str, msg: str):
    """Manda el mensaje solo si todavía no se mandó para esa fecha."""
    avisos = leer_avisos()
    if avisos.get(clave) != fecha and enviar_telegram(msg):
        ARCHIVO_AVISOS.write_text(json.dumps({**avisos, clave: fecha}, indent=1), encoding="utf-8")


def ultimo_parte_guardado():
    if not ARCHIVO_HISTORICO.exists():
        return None
    return pd.read_csv(ARCHIVO_HISTORICO, usecols=["fecha", "concepcion"], parse_dates=["fecha"]).dropna()["fecha"].max()


def avisar_si_falta_parte(ultimo, ahora: datetime.datetime):
    if ultimo is None or ahora.hour < HORA_LIMITE_PARTE or ultimo.date() >= ahora.date():
        return
    avisar_una_vez("falta_parte", ahora.strftime("%Y-%m-%d"),
                   f"⚠️ *Monitor Río Concepción*\nTodavía no se pudo leer el parte de hoy de la DMH. El último es del {ultimo.strftime('%d/%m/%Y')}. Consultá la página de la DMH o al COE.")


def hay_novedades(ahora: datetime.datetime) -> bool:
    """Decide si vale la pena correr todo: parte nuevo, mensaje pendiente o pronóstico viejo."""
    guardado = ultimo_parte_guardado()
    publicado = descargar_estacion_dmh("concepcion", CODIGOS_ESTACIONES_DMH["concepcion"], 1).last_valid_index()
    if guardado is None or (publicado is not None and publicado > guardado):
        return True
    if TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID and leer_avisos().get("parte") != guardado.strftime("%Y-%m-%d"):
        return True
    try:
        texto = json.loads(ARCHIVO_METADATOS.read_text(encoding="utf-8"))["ultima_ejecucion_bot"]
        ultima = datetime.datetime.strptime(texto, "%d/%m/%Y %H:%M:%S (PY)")
    except (OSError, ValueError, KeyError):
        return True
    return ahora.replace(tzinfo=None) - ultima >= datetime.timedelta(hours=HORAS_ENTRE_CORRIDAS)


def enviar_alerta_telegram(df_hist: pd.DataFrame, df_proj: pd.DataFrame):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return
    s = df_hist["concepcion"].dropna()
    n_hoy, v_hoy = float(s.iloc[-1]), (float(s.iloc[-1]) - float(s.iloc[-2])) * 100 if len(s) >= 2 else 0.0
    p3, p7, p15 = (df_proj.loc[df_proj["horizonte_dias"] == d, "nivel_estimado_m"].iloc[0] for d in (3, 7, 15))
    msg = (
        f"🌊 *Río Paraguay — Concepción ({s.index[-1].strftime('%d/%m/%Y')})*\n"
        f"• *Nivel hoy:* {n_hoy:.2f} m ({v_hoy:+.0f} cm)\n"
        f"• *En 3 días:* {p3:.2f} m | *7 días:* {p7:.2f} m | *15 días:* {p15:.2f} m (tendencia incierta)"
    )
    if ARCHIVO_RIESGO.exists():
        riesgo = json.loads(ARCHIVO_RIESGO.read_text(encoding="utf-8")).get("riesgos", {}).get("20cm_15d")
        if riesgo:
            msg += f"\n• *Riesgo de repunte* (20 cm o más en 15 días): {riesgo['nivel'].lower()}, {texto_probabilidad(riesgo['probabilidad']).lower()}"
    avisar_una_vez("parte", s.index[-1].strftime("%Y-%m-%d"), msg)


def actualizar_cache_noticias_seguro():
    try:
        import noticias_concepcion as mod_noticias
        datos_n = mod_noticias.guardar_cache_noticias(ARCHIVO_NOTICIAS)
        log.info(f"Noticias locales actualizadas: {len(datos_n.get('noticias', []))} titulares.")
    except Exception as e:
        log.info(f"Caché de noticias omitido ({e}).")


def main(paginas_iniciales: int = PAGINAS_BACKFILL_INICIAL, revalidar: bool = False):
    parser = argparse.ArgumentParser(description="Motor Predictivo Río Concepción")
    parser.add_argument("--paginas", type=int, default=paginas_iniciales)
    parser.add_argument("--validar", action="store_true", help="Vuelve a medir el error del modelo sobre las crecidas históricas (varios minutos)")
    parser.add_argument("--si-hay-novedades", action="store_true", help="Corre solo si hay parte nuevo o el pronóstico tiene varias horas")
    args, _ = parser.parse_known_args()

    if args.si_hay_novedades and not hay_novedades(obtener_hora_paraguay()):
        avisar_si_falta_parte(ultimo_parte_guardado(), obtener_hora_paraguay())
        log.info("Sin parte nuevo y con pronóstico reciente: no hace falta correr de nuevo.")
        return None

    df_hist, df_clima, _ = sincronizar_base_datos(paginas_backfill=args.paginas)
    niveles, clima = unir_historial_largo(df_hist, df_clima)
    validacion = cargar_o_validar(niveles, clima, forzar=(revalidar or args.validar))
    ensamble = obtener_ensamble_lluvia()
    guardar_lluvia_prevista(clima, ensamble, niveles["concepcion"].last_valid_index())
    df_proj = entrenar_y_predecir(niveles, clima, validacion, ensamble, max_dias=15)
    log.info(f"Pronóstico emitido con {df_proj['dias_entrenamiento'].iloc[0]} días de entrenamiento.")
    ejecutar_auditoria(df_hist)
    actualizar_cache_noticias_seguro()
    enviar_alerta_telegram(df_hist, df_proj)
    avisar_si_falta_parte(ultimo_parte_guardado(), obtener_hora_paraguay())
    log.info("Ejecución finalizada correctamente.")
    return df_hist, df_proj


if __name__ == "__main__":
    main()