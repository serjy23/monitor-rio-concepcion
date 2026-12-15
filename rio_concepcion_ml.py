#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Motor Predictivo Integral del Nivel del Río Paraguay en Concepción
Fuentes oficiales:
  - DMH Paraguay: 10 estaciones convencionales + automática Río Ypané + pluviómetros
  - Open-Meteo: precipitación en 5 puntos de cuenca, ET0 y humedad del suelo (0-28 cm)
  - NOAA CPC: Índice ONI mensual y anomalía semanal Niño 3.4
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
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import QuantileRegressor, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from urllib3.util.retry import Retry

try:
    from zoneinfo import ZoneInfo
except ImportError:
    ZoneInfo = None

try:
    from xgboost import XGBRegressor
    TIENE_XGBOOST = True
except ImportError:
    TIENE_XGBOOST = False

# ==============================================================================
# CONFIGURACIÓN GLOBAL Y RUTAS
# ==============================================================================
BASE_DIR = Path("./datos_rio_concepcion")
ARCHIVO_HISTORICO = BASE_DIR / "historico_diario.csv"
ARCHIVO_PROYECCION = BASE_DIR / "proyeccion_actual.csv"
ARCHIVO_HIST_PROJ = BASE_DIR / "historial_proyecciones.csv"
ARCHIVO_AUDITORIA = BASE_DIR / "auditoria_precision.csv"
ARCHIVO_HIPERPARAMS = BASE_DIR / "mejores_hiperparametros.json"
ARCHIVO_METADATOS = BASE_DIR / "metadatos_fuentes.json"

# Endpoints oficiales
URL_DMH_PAGINADO = "https://www.meteorologia.gov.py/nivel-rio/vermas_convencional.php"
URL_DMH_RECIENTE = "https://www.meteorologia.gov.py/nivel-rio/vermas.php"
URL_DMH_AUTOMATICA = "https://www.meteorologia.gov.py/nivel-rio/indexautomatica.php"
URL_DMH_PRECIP_AUTO = "https://www.meteorologia.gov.py/precipitacion-automatica/"
URL_OPEN_METEO_FORECAST = "https://api.open-meteo.com/v1/forecast"
URL_OPEN_METEO_ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
URL_NOAA_ONI = "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt"
URL_NOAA_WEEKLY_SST = "https://www.cpc.ncep.noaa.gov/data/indices/wksst9120.for"

# 10 Estaciones activas en la DMH (15 registros por página en vermas_convencional.php)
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

# 120 páginas * 15 días = ~1.800 días (~5 años reales de historia DMH)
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

# Coordenadas climáticas: eje principal + subcuencas Aquidabán (Paso Barreto) y Apa (San Carlos)
PUNTOS_CLIMA = {
    "conc": (-23.40, -57.43),
    "vallemi": (-22.16, -57.95),
    "fuerte_olimpo": (-21.04, -57.87),
    "paso_barreto": (-23.06, -57.10),
    "san_carlos_apa": (-22.26, -57.28),
}

# Umbrales oficiales de referencia en Concepción (metros)
UMBRAL_ALERTA = 5.50
UMBRAL_CRITICO = 6.50
UMBRAL_DESASTRE = 7.13
UMBRAL_BARRERA_8M = 8.00
RECORD_HISTORICO_1992 = 8.66

# Alertas opcionales por Telegram (mediante variables de entorno o GitHub Secrets)
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    force=True,
)
log = logging.getLogger("RioConcepcionML")


# ==============================================================================
# UTILIDADES DE ZONA HORARIA, RED Y TEXTO
# ==============================================================================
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
            resp = sesion.get(
                URL_DMH_PAGINADO,
                params={"code": codigo, "page": pagina},
                timeout=25,
            )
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

    df = pd.DataFrame(series)
    if df.empty:
        return df, info_auto
    df.index = pd.to_datetime(df.index)
    df.index.name = "fecha"
    return df.sort_index(), info_auto


# ==============================================================================
# 2. SANEAMIENTO, CLIMA (OPEN-METEO) E ÍNDICES OCEÁNICOS (NOAA)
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
    df[cols_rio] = df[cols_rio].interpolate(method="time", limit=5)
    return df


def obtener_clima_open_meteo(fecha_inicio: pd.Timestamp) -> pd.DataFrame:
    sesion = crear_sesion_http()
    hoy = pd.Timestamp.today().normalize()
    dias_atras = max(14, (hoy - fecha_inicio).days + 2)
    columnas_clima = {}

    for nombre, (lat, lon) in PUNTOS_CLIMA.items():
        partes_lluvia, partes_et0 = [], []
        if dias_atras > 85:
            fin_arch = (hoy - pd.Timedelta(days=6)).strftime("%Y-%m-%d")
            ini_arch = fecha_inicio.strftime("%Y-%m-%d")
            try:
                r_arch = sesion.get(
                    URL_OPEN_METEO_ARCHIVE,
                    params={
                        "latitude": lat,
                        "longitude": lon,
                        "start_date": ini_arch,
                        "end_date": fin_arch,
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
                log.warning(f"No se pudo descargar archivo climático histórico ({nombre}): {e}")

        r_fc = sesion.get(
            URL_OPEN_METEO_FORECAST,
            params={
                "latitude": lat,
                "longitude": lon,
                "daily": "precipitation_sum,et0_fao_evapotranspiration",
                "past_days": min(90, dias_atras),
                "forecast_days": 16,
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
        s_lluvia = s_lluvia[~s_lluvia.index.duplicated(keep="last")].sort_index().fillna(0.0)
        columnas_clima[f"lluvia_{nombre}"] = s_lluvia

        if nombre == "conc":
            s_et0 = pd.concat(partes_et0)
            s_et0 = s_et0[~s_et0.index.duplicated(keep="last")].sort_index().ffill().bfill().fillna(3.5)
            columnas_clima["et0_conc"] = s_et0

    # Humedad volumétrica real del suelo en Concepción (0-7 cm y 7-28 cm)
    try:
        lat_c, lon_c = PUNTOS_CLIMA["conc"]
        partes_sm_sup, partes_sm_prof = [], []
        if dias_atras > 85:
            r_sm_arch = sesion.get(
                URL_OPEN_METEO_ARCHIVE,
                params={
                    "latitude": lat_c,
                    "longitude": lon_c,
                    "start_date": fecha_inicio.strftime("%Y-%m-%d"),
                    "end_date": (hoy - pd.Timedelta(days=6)).strftime("%Y-%m-%d"),
                    "hourly": "soil_moisture_0_to_7cm,soil_moisture_7_to_28cm",
                    "timezone": "America/Asuncion",
                },
                timeout=40,
            )
            if r_sm_arch.status_code == 200:
                h_arch = r_sm_arch.json()["hourly"]
                idx_h = pd.to_datetime(h_arch["time"])
                partes_sm_sup.append(pd.Series(h_arch["soil_moisture_0_to_7cm"], index=idx_h).resample("D").mean())
                partes_sm_prof.append(pd.Series(h_arch["soil_moisture_7_to_28cm"], index=idx_h).resample("D").mean())

        r_sm_fc = sesion.get(
            URL_OPEN_METEO_FORECAST,
            params={
                "latitude": lat_c,
                "longitude": lon_c,
                "hourly": "soil_moisture_0_to_7cm,soil_moisture_7_to_28cm",
                "past_days": min(90, dias_atras),
                "forecast_days": 16,
                "timezone": "America/Asuncion",
            },
            timeout=25,
        )
        if r_sm_fc.status_code == 200:
            h_fc = r_sm_fc.json()["hourly"]
            idx_hf = pd.to_datetime(h_fc["time"])
            partes_sm_sup.append(pd.Series(h_fc["soil_moisture_0_to_7cm"], index=idx_hf).resample("D").mean())
            partes_sm_prof.append(pd.Series(h_fc["soil_moisture_7_to_28cm"], index=idx_hf).resample("D").mean())

        if partes_sm_sup:
            sm0 = pd.concat(partes_sm_sup)
            sm0 = sm0[~sm0.index.duplicated(keep="last")].sort_index().ffill().bfill()
            columnas_clima["humedad_suelo_0_7cm"] = sm0
        if partes_sm_prof:
            sm1 = pd.concat(partes_sm_prof)
            sm1 = sm1[~sm1.index.duplicated(keep="last")].sort_index().ffill().bfill()
            columnas_clima["humedad_suelo_7_28cm"] = sm1
    except Exception as e:
        log.info(f"Humedad volumétrica directa omitida ({e}); se usará índice API.")

    df_clima = pd.DataFrame(columnas_clima)
    df_clima.index.name = "fecha"
    return df_clima


def obtener_indices_noaa() -> tuple[pd.Series, float]:
    sesion = crear_sesion_http()
    mapa_trimestres = {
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
            if len(partes) >= 4 and partes[0] in mapa_trimestres and partes[1].isdigit():
                mes = mapa_trimestres[partes[0]]
                anio = int(partes[1])
                anom = float(partes[-1])
                registros[pd.Timestamp(year=anio, month=mes, day=15)] = anom

        serie_mensual = pd.Series(registros).sort_index()
        rango_diario = pd.date_range(
            serie_mensual.index.min(),
            pd.Timestamp.today().normalize() + pd.Timedelta(days=30),
            freq="D",
        )
        serie_oni_diaria = serie_mensual.reindex(rango_diario).ffill().bfill()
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


def guardar_metadatos_fuentes(
    df_rio: pd.DataFrame,
    ultimas_fechas_reales: dict,
    info_auto: dict,
    nino34_semanal: float,
):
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
    detalle_estaciones = {
        est: f_est.strftime("%d/%m/%Y") for est, f_est in ultimas_fechas_reales.items()
    }

    metadatos = {
        "ultima_ejecucion_bot": ahora_py.strftime("%d/%m/%Y %H:%M:%S (PY)"),
        "dmh_fecha_parte_concepcion": fecha_conc.strftime("%d/%m/%Y"),
        "dmh_hora_lectura_oficial": "07:00 AM (Hora oficial regla DMH)",
        "dmh_cabecera_servidor": last_mod_dmh,
        "dmh_automatica_sensor": info_auto.get("hora_sensor", "No disponible"),
        "dmh_lluvia_auto_conc_mm": info_auto.get("lluvia_auto_conc_mm"),
        "dmh_fechas_por_estacion": detalle_estaciones,
        "open_meteo_actualizacion": f"Sincronizado {ahora_py.strftime('%d/%m/%Y %H:%M')} PY (ciclo 6h)",
        "noaa_oni_ultimo_valor": round(float(df_rio["oni"].dropna().iloc[-1]), 2) if "oni" in df_rio.columns else 0.0,
        "noaa_nino34_semanal": round(float(nino34_semanal), 2),
    }

    with open(ARCHIVO_METADATOS, "w", encoding="utf-8") as f:
        json.dump(metadatos, f, indent=2, ensure_ascii=False)
    return metadatos


def sincronizar_base_datos(paginas_backfill: int = PAGINAS_BACKFILL_INICIAL):
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    df_previo = pd.DataFrame()
    if ARCHIVO_HISTORICO.exists():
        df_previo = pd.read_csv(ARCHIVO_HISTORICO, parse_dates=["fecha"]).set_index("fecha")

    paginas_a_bajar = paginas_backfill if len(df_previo) < MINIMO_DIAS_HISTORICO_LARGO else 2
    df_dmh_nuevo, info_auto = obtener_datos_dmh(paginas_por_estacion=paginas_a_bajar)

    if not df_previo.empty:
        df_rio = df_dmh_nuevo.combine_first(df_previo)
    else:
        df_rio = df_dmh_nuevo

    ultimas_fechas_reales = {}
    for col in LIMITES_FISICOS.keys():
        if col in df_rio.columns and df_rio[col].notna().any():
            ultimas_fechas_reales[col] = df_rio[col].dropna().index.max()

    df_rio = sanear_datos_hidrometricos(df_rio)
    df_rio = df_rio[df_rio["concepcion"].notna()]

    if df_rio.empty:
        raise RuntimeError("No se obtuvieron mediciones válidas de Concepción desde la DMH.")

    cols_est = [c for c in LIMITES_FISICOS.keys() if c in df_rio.columns]
    df_rio[cols_est] = df_rio[cols_est].ffill(limit=2)

    df_clima = obtener_clima_open_meteo(df_rio.index.min())
    serie_oni, nino34_semanal = obtener_indices_noaa()

    for col in df_clima.columns:
        df_rio[col] = df_clima[col].reindex(df_rio.index).ffill().fillna(0.0)

    if not serie_oni.empty:
        df_rio["oni"] = serie_oni.reindex(df_rio.index).ffill().bfill()
    elif "oni" not in df_rio.columns:
        df_rio["oni"] = 0.0

    lluvia_auto_hoy = info_auto.get("lluvia_auto_conc_mm")
    if lluvia_auto_hoy is not None and "lluvia_conc" in df_clima.columns:
        hoy_idx = df_rio.index.max()
        if hoy_idx in df_clima.index and lluvia_auto_hoy > df_clima.loc[hoy_idx, "lluvia_conc"]:
            df_clima.loc[hoy_idx, "lluvia_conc"] = float(lluvia_auto_hoy)
            df_rio.loc[hoy_idx, "lluvia_conc"] = float(lluvia_auto_hoy)

    df_rio.reset_index().to_csv(ARCHIVO_HISTORICO, index=False)
    guardar_metadatos_fuentes(df_rio, ultimas_fechas_reales, info_auto, nino34_semanal)

    log.info(
        f"Histórico consolidado: {len(df_rio)} días reales "
        f"({df_rio.index.min().date()} a {df_rio.index.max().date()})."
    )
    return df_rio, df_clima, ultimas_fechas_reales


# ==============================================================================
# 3. INGENIERÍA DE VARIABLES FÍSICAS (10 ESTACIONES + SUBCUENCAS + LAMINACIÓN)
# ==============================================================================
def calcular_api_saturacion(serie_lluvia: pd.Series, k: float = 0.90) -> pd.Series:
    valores = serie_lluvia.fillna(0.0).values
    api = np.zeros_like(valores, dtype=float)
    for i in range(len(valores)):
        api[i] = valores[i] if i == 0 else k * api[i - 1] + valores[i]
    return pd.Series(api, index=serie_lluvia.index)


def construir_matriz_features(df: pd.DataFrame, df_clima: pd.DataFrame, horizonte: int):
    X = pd.DataFrame(index=df.index)
    modo_largo = len(df) >= 220

    # 1. Dinámica local de Concepción
    lags_conc = [0, 1, 2, 3, 5, 7, 14] if modo_largo else [0, 1, 2, 3]
    for lag in lags_conc:
        X[f"conc_lag_{lag}"] = df["concepcion"].shift(lag)

    diff_1d = df["concepcion"].diff(1)
    X["conc_diff_1d"] = diff_1d
    X["conc_diff_2d"] = df["concepcion"].diff(2)
    X["conc_diff_3d"] = df["concepcion"].diff(3)
    X["conc_diff_7d"] = df["concepcion"].diff(7)
    X["conc_aceleracion"] = diff_1d - diff_1d.shift(1)
    X["conc_media_7d"] = df["concepcion"].rolling(7, min_periods=1).mean()

    # Efecto laminación en planicie al superar 6.80 m
    X["cota_desborde_680"] = np.maximum(0.0, df["concepcion"] - 6.80)
    X["concepcion_cuadrado"] = df["concepcion"] ** 2

    # 2. Estaciones aguas arriba (Vallemí, Isla Margarita, Puerto Murtinho, Fuerte Olimpo, Bahía Negra)
    if "vallemi" in df.columns:
        X["gradiente_vallemi_conc"] = df["vallemi"] - df["concepcion"]
        X["vallemi_lag_0"] = df["vallemi"]
        X["vallemi_lag_2"] = df["vallemi"].shift(2)
        X["vallemi_lag_3"] = df["vallemi"].shift(3)
        X["vallemi_diff_1d"] = df["vallemi"].diff(1)
        X["vallemi_diff_3d"] = df["vallemi"].diff(3)

    if "isla_margarita" in df.columns and df["isla_margarita"].notna().sum() > 10:
        X["isla_margarita_lag_0"] = df["isla_margarita"]
        X["isla_margarita_lag_5"] = df["isla_margarita"].shift(5)
        X["isla_margarita_diff_3d"] = df["isla_margarita"].diff(3)

    if "puerto_murtinho" in df.columns and df["puerto_murtinho"].notna().sum() > 10:
        X["puerto_murtinho_lag_0"] = df["puerto_murtinho"]
        X["puerto_murtinho_lag_5"] = df["puerto_murtinho"].shift(5)
        X["puerto_murtinho_diff_3d"] = df["puerto_murtinho"].diff(3)

    if "fuerte_olimpo" in df.columns:
        X["fuerte_olimpo_lag_0"] = df["fuerte_olimpo"]
        X["fuerte_olimpo_lag_7"] = df["fuerte_olimpo"].shift(7)
        X["fuerte_olimpo_lag_9"] = df["fuerte_olimpo"].shift(9)
        X["fuerte_olimpo_diff_3d"] = df["fuerte_olimpo"].diff(3)

    if "bahia_negra" in df.columns:
        X["bahia_negra_lag_0"] = df["bahia_negra"]
        X["bahia_negra_lag_13"] = df["bahia_negra"].shift(13)

    # 3. Estaciones aguas abajo (Rosario, Asunción, Paso de Patria -> remanso y efecto tapón)
    if "rosario" in df.columns and df["rosario"].notna().sum() > 10:
        X["rosario_lag_0"] = df["rosario"]
        X["rosario_diff_2d"] = df["rosario"].diff(2)
        X["gradiente_conc_rosario"] = df["concepcion"] - df["rosario"]

    if "asuncion" in df.columns and df["asuncion"].notna().sum() > 10:
        X["asuncion_lag_0"] = df["asuncion"]
        X["asuncion_diff_3d"] = df["asuncion"].diff(3)
        X["gradiente_conc_asuncion"] = df["concepcion"] - df["asuncion"]

    if "paso_de_patria" in df.columns:
        X["paso_de_patria_lag_0"] = df["paso_de_patria"]
        X["paso_de_patria_diff_3d"] = df["paso_de_patria"].diff(3)
        X["gradiente_conc_parana"] = df["concepcion"] - df["paso_de_patria"]

    # 4. Afluente local (Río Ypané) y Pantanal (Ladário)
    if "rio_ypane" in df.columns and df["rio_ypane"].notna().sum() > 5:
        X["rio_ypane_lag_0"] = df["rio_ypane"]
        X["rio_ypane_diff_1d"] = df["rio_ypane"].diff(1)

    if modo_largo and "ladario" in df.columns and df["ladario"].notna().sum() > 60:
        X["ladario_lag_0"] = df["ladario"]
        X["ladario_lag_30"] = df["ladario"].shift(30)
        X["ladario_lag_45"] = df["ladario"].shift(45)

    # 5. Balance hídrico: eje principal + subcuencas Aquidabán (Paso Barreto) y Apa (San Carlos)
    if {"lluvia_conc", "lluvia_vallemi", "lluvia_fuerte_olimpo"}.issubset(df_clima.columns):
        s_eje = (
            0.50 * df_clima["lluvia_conc"]
            + 0.35 * df_clima["lluvia_vallemi"]
            + 0.15 * df_clima["lluvia_fuerte_olimpo"]
        ).sort_index()

        api_suelo = calcular_api_saturacion(s_eje, k=0.90)
        X["api_saturacion_suelo"] = api_suelo.reindex(df.index)
        X["lluvia_cuenca_pasada_7d"] = s_eje.rolling(7, min_periods=1).sum().reindex(df.index)

        lluvia_futura = s_eje.rolling(horizonte, min_periods=1).sum().shift(-horizonte)
        X["lluvia_cuenca_futura_h"] = lluvia_futura.reindex(df.index)
        X["interaccion_lluvia_saturacion"] = (
            X["lluvia_cuenca_futura_h"] * X["api_saturacion_suelo"] / 100.0
        )

        if {"lluvia_paso_barreto", "lluvia_san_carlos_apa"}.issubset(df_clima.columns):
            s_afluentes = (
                0.60 * df_clima["lluvia_paso_barreto"] + 0.40 * df_clima["lluvia_san_carlos_apa"]
            ).sort_index()
            X["lluvia_afluentes_pasada_5d"] = s_afluentes.rolling(5, min_periods=1).sum().reindex(df.index)
            X["lluvia_afluentes_futura_h"] = (
                s_afluentes.rolling(horizonte, min_periods=1).sum().shift(-horizonte).reindex(df.index)
            )

        if "et0_conc" in df_clima.columns:
            s_et0 = df_clima["et0_conc"].sort_index()
            X["balance_hidrico_7d"] = (s_eje - s_et0).rolling(7, min_periods=1).sum().reindex(df.index)

    if "humedad_suelo_0_7cm" in df_clima.columns:
        X["humedad_suelo_sup"] = df_clima["humedad_suelo_0_7cm"].reindex(df.index)
    if "humedad_suelo_7_28cm" in df_clima.columns:
        X["humedad_suelo_prof"] = df_clima["humedad_suelo_7_28cm"].reindex(df.index)

    # 6. Estacionalidad e Índice ONI
    if modo_largo:
        dia_anio = df.index.dayofyear
        X["sin_anio"] = np.sin(2 * np.pi * dia_anio / 365.25)
        X["cos_anio"] = np.cos(2 * np.pi * dia_anio / 365.25)
        if "oni" in df.columns:
            X["oni"] = df["oni"]
            if "lluvia_cuenca_futura_h" in X.columns:
                X["interaccion_elnino_lluvia"] = X["oni"] * X["lluvia_cuenca_futura_h"]

    y_delta = df["concepcion"].shift(-horizonte) - df["concepcion"]
    return X, y_delta


# ==============================================================================
# 4. OPTIMIZACIÓN DE HIPERPARÁMETROS (OBJETIVO L1 / MAE) Y ENTRENAMIENTO
# ==============================================================================
def grupo_horizonte(h: int) -> str:
    if h <= 3:
        return "corto_1_3d"
    if h <= 8:
        return "medio_4_8d"
    return "largo_9_15d"


def optimizar_hiperparametros_mae(df: pd.DataFrame, df_clima: pd.DataFrame) -> dict:
    log.info("Calibrando hiperparámetros con pérdida L1 para minimizar MAE...")
    horizontes_rep = {"corto_1_3d": 2, "medio_4_8d": 6, "largo_9_15d": 12}
    config_optima = {}

    for grupo, h_rep in horizontes_rep.items():
        X, y_delta = construir_matriz_features(df, df_clima, horizonte=h_rep)
        validos = y_delta.notna()
        X_tr, y_tr = X.loc[validos], y_delta.loc[validos]
        n_splits = min(5, max(2, len(X_tr) // 40))
        tscv = TimeSeriesSplit(n_splits=n_splits)

        pipe_lin = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge())
        busqueda_lin = RandomizedSearchCV(
            pipe_lin,
            param_distributions={"ridge__alpha": [0.5, 1.0, 3.0, 10.0, 25.0, 50.0, 100.0]},
            n_iter=7,
            cv=tscv,
            scoring="neg_mean_absolute_error",
            random_state=42,
            n_jobs=-1,
        )
        busqueda_lin.fit(X_tr, y_tr)
        mejor_alpha = float(busqueda_lin.best_params_["ridge__alpha"])
        mae_lin = float(-busqueda_lin.best_score_)

        if TIENE_XGBOOST:
            pipe_gb = make_pipeline(
                SimpleImputer(strategy="median"),
                XGBRegressor(objective="reg:absoluteerror", eval_metric="mae", random_state=42, n_jobs=1),
            )
            espacio_gb = {
                "xgbregressor__n_estimators": [150, 250, 400, 550],
                "xgbregressor__learning_rate": [0.015, 0.025, 0.04, 0.06],
                "xgbregressor__max_depth": [2, 3, 4, 5],
                "xgbregressor__min_child_weight": [3, 6, 12, 20],
                "xgbregressor__subsample": [0.7, 0.85, 1.0],
                "xgbregressor__colsample_bytree": [0.6, 0.8, 1.0],
                "xgbregressor__reg_alpha": [0.0, 0.5, 2.0, 5.0],
                "xgbregressor__reg_lambda": [1.0, 3.0, 8.0],
            }
            busqueda_gb = RandomizedSearchCV(
                pipe_gb,
                param_distributions=espacio_gb,
                n_iter=24,
                cv=tscv,
                scoring="neg_mean_absolute_error",
                random_state=42,
                n_jobs=-1,
            )
            busqueda_gb.fit(X_tr, y_tr)
            bp = busqueda_gb.best_params_
            params_gb = {
                "n_estimators": int(bp["xgbregressor__n_estimators"]),
                "learning_rate": float(bp["xgbregressor__learning_rate"]),
                "max_depth": int(bp["xgbregressor__max_depth"]),
                "min_child_weight": int(bp["xgbregressor__min_child_weight"]),
                "subsample": float(bp["xgbregressor__subsample"]),
                "colsample_bytree": float(bp["xgbregressor__colsample_bytree"]),
                "reg_alpha": float(bp["xgbregressor__reg_alpha"]),
                "reg_lambda": float(bp["xgbregressor__reg_lambda"]),
            }
            mae_gb = float(-busqueda_gb.best_score_)
        else:
            pipe_gb = make_pipeline(
                SimpleImputer(strategy="median"),
                HistGradientBoostingRegressor(loss="absolute_error", random_state=42),
            )
            espacio_gb = {
                "histgradientboostingregressor__max_iter": [150, 250, 400],
                "histgradientboostingregressor__learning_rate": [0.02, 0.03, 0.05],
                "histgradientboostingregressor__max_depth": [2, 3, 4],
                "histgradientboostingregressor__min_samples_leaf": [10, 20, 35],
                "histgradientboostingregressor__l2_regularization": [0.5, 2.0, 5.0],
            }
            busqueda_gb = RandomizedSearchCV(
                pipe_gb,
                param_distributions=espacio_gb,
                n_iter=18,
                cv=tscv,
                scoring="neg_mean_absolute_error",
                random_state=42,
                n_jobs=-1,
            )
            busqueda_gb.fit(X_tr, y_tr)
            bp = busqueda_gb.best_params_
            params_gb = {
                "max_iter": int(bp["histgradientboostingregressor__max_iter"]),
                "learning_rate": float(bp["histgradientboostingregressor__learning_rate"]),
                "max_depth": int(bp["histgradientboostingregressor__max_depth"]),
                "min_samples_leaf": int(bp["histgradientboostingregressor__min_samples_leaf"]),
                "l2_regularization": float(bp["histgradientboostingregressor__l2_regularization"]),
            }
            mae_gb = float(-busqueda_gb.best_score_)

        oof_lin, oof_gb, oof_y = [], [], []
        for idx_t, idx_v in tscv.split(X_tr):
            m1 = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=mejor_alpha))
            if TIENE_XGBOOST:
                m2 = make_pipeline(
                    SimpleImputer(strategy="median"),
                    XGBRegressor(objective="reg:absoluteerror", random_state=42, **params_gb),
                )
            else:
                m2 = make_pipeline(
                    SimpleImputer(strategy="median"),
                    HistGradientBoostingRegressor(loss="absolute_error", random_state=42, **params_gb),
                )
            m1.fit(X_tr.iloc[idx_t], y_tr.iloc[idx_t])
            m2.fit(X_tr.iloc[idx_t], y_tr.iloc[idx_t])
            oof_lin.extend(m1.predict(X_tr.iloc[idx_v]))
            oof_gb.extend(m2.predict(X_tr.iloc[idx_v]))
            oof_y.extend(y_tr.iloc[idx_v])

        oof_lin, oof_gb, oof_y = np.array(oof_lin), np.array(oof_gb), np.array(oof_y)
        mejor_w, mejor_mae_ens = 0.5, 999.0
        for w in np.linspace(0.0, 1.0, 21):
            mae_cand = mean_absolute_error(oof_y, w * oof_lin + (1.0 - w) * oof_gb)
            if mae_cand < mejor_mae_ens:
                mejor_mae_ens = float(mae_cand)
                mejor_w = round(float(w), 2)

        config_optima[grupo] = {
            "ridge_alpha": mejor_alpha,
            "gb_params": params_gb,
            "peso_ridge": mejor_w,
            "peso_gb": round(1.0 - mejor_w, 2),
            "cv_mae_ridge_cm": round(mae_lin * 100, 2),
            "cv_mae_gb_cm": round(mae_gb * 100, 2),
            "cv_mae_ensamble_cm": round(mejor_mae_ens * 100, 2),
        }

    with open(ARCHIVO_HIPERPARAMS, "w", encoding="utf-8") as f:
        json.dump(config_optima, f, indent=2, ensure_ascii=False)
    return config_optima


def cargar_o_calibrar_hiperparametros(
    df: pd.DataFrame, df_clima: pd.DataFrame, forzar_tuning: bool = False
) -> dict:
    if ARCHIVO_HIPERPARAMS.exists() and not forzar_tuning:
        with open(ARCHIVO_HIPERPARAMS, "r", encoding="utf-8") as f:
            return json.load(f)
    return optimizar_hiperparametros_mae(df, df_clima)


def construir_ensamble_desde_config(n_muestras: int, cfg_grupo: dict):
    alpha = cfg_grupo.get("ridge_alpha", 15.0)
    ridge = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        Ridge(alpha=alpha),
    )
    if n_muestras < 220:
        return ridge, None, 1.0, "Ridge L2 (Deltas)"

    gb_params = cfg_grupo.get("gb_params", {})
    w_ridge = float(cfg_grupo.get("peso_ridge", 0.45))

    if TIENE_XGBOOST:
        gboost = make_pipeline(
            SimpleImputer(strategy="median"),
            XGBRegressor(objective="reg:absoluteerror", random_state=42, **gb_params),
        )
        etiqueta = f"Ensamble Optimizado L1 ({w_ridge:.0%} Ridge + {1-w_ridge:.0%} XGBoost)"
    else:
        gboost = make_pipeline(
            SimpleImputer(strategy="median"),
            HistGradientBoostingRegressor(loss="absolute_error", random_state=42, **gb_params),
        )
        etiqueta = f"Ensamble Optimizado L1 ({w_ridge:.0%} Ridge + {1-w_ridge:.0%} HistGB)"

    return ridge, gboost, w_ridge, etiqueta


def estimar_bandas_cuantilicas(X_train, y_train, x_hoy, delta_central: float, rmse: float):
    try:
        if len(X_train) >= 90:
            q_low = make_pipeline(
                SimpleImputer(strategy="median"),
                GradientBoostingRegressor(
                    loss="quantile", alpha=0.10, n_estimators=120, max_depth=2, learning_rate=0.04, random_state=42
                ),
            )
            q_high = make_pipeline(
                SimpleImputer(strategy="median"),
                GradientBoostingRegressor(
                    loss="quantile", alpha=0.90, n_estimators=120, max_depth=2, learning_rate=0.04, random_state=42
                ),
            )
        else:
            q_low = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), QuantileRegressor(quantile=0.10, alpha=0.05))
            q_high = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), QuantileRegressor(quantile=0.90, alpha=0.05))

        q_low.fit(X_train, y_train)
        q_high.fit(X_train, y_train)
        d_p10 = float(q_low.predict(x_hoy)[0])
        d_p90 = float(q_high.predict(x_hoy)[0])
        return min(d_p10, delta_central - 0.65 * rmse), max(d_p90, delta_central + 0.65 * rmse)
    except Exception:
        return delta_central - 1.15 * rmse, delta_central + 1.15 * rmse


def entrenar_y_predecir(
    df: pd.DataFrame, df_clima: pd.DataFrame, config_hp: dict, max_dias: int = 15
) -> pd.DataFrame:
    if len(df) < 25:
        raise RuntimeError(f"Solo hay {len(df)} días; se requieren al menos 25 días.")

    ultima_fecha = df.index.max()
    nivel_actual = float(df.loc[ultima_fecha, "concepcion"])
    filas_proj = []

    for h in range(1, max_dias + 1):
        X, y_delta = construir_matriz_features(df, df_clima, horizonte=h)
        validos = y_delta.notna()
        X_train = X.loc[validos]
        y_train = y_delta.loc[validos]

        n_samples = len(X_train)
        cfg_g = config_hp.get(grupo_horizonte(h), {})
        m_lin, m_gb, w_lin, nombre_modelo = construir_ensamble_desde_config(n_samples, cfg_g)

        n_splits = min(5, max(2, n_samples // 25))
        tscv = TimeSeriesSplit(n_splits=n_splits)
        errores_sq, errores_abs, errores_sesgo, errores_persist = [], [], [], []

        for idx_tr, idx_va in tscv.split(X_train):
            X_tr, y_tr = X_train.iloc[idx_tr], y_train.iloc[idx_tr]
            X_va, y_va = X_train.iloc[idx_va], y_train.iloc[idx_va]

            m_lin.fit(X_tr, y_tr)
            p_lin = m_lin.predict(X_va)
            if m_gb is not None:
                m_gb.fit(X_tr, y_tr)
                p_gb = m_gb.predict(X_va)
                pred_va = w_lin * p_lin + (1.0 - w_lin) * p_gb
            else:
                pred_va = p_lin

            errores_sq.append(mean_squared_error(y_va, pred_va))
            errores_abs.append(mean_absolute_error(y_va, pred_va))
            errores_sesgo.append(float(np.mean(pred_va - y_va)))
            errores_persist.append(mean_absolute_error(y_va, np.zeros_like(y_va)))

        rmse = float(np.sqrt(np.mean(errores_sq)))
        mae = float(np.mean(errores_abs))
        sesgo = float(np.mean(errores_sesgo))
        mae_persist = float(np.mean(errores_persist))
        skill_pct = max(-100.0, (1.0 - (mae / mae_persist)) * 100.0) if mae_persist > 0 else 0.0

        x_hoy = X.loc[[ultima_fecha]].ffill()
        m_lin.fit(X_train, y_train)
        pred_hoy_lin = float(m_lin.predict(x_hoy)[0])
        if m_gb is not None:
            m_gb.fit(X_train, y_train)
            pred_hoy_gb = float(m_gb.predict(x_hoy)[0])
            delta_pred = w_lin * pred_hoy_lin + (1.0 - w_lin) * pred_hoy_gb
        else:
            delta_pred = pred_hoy_lin

        delta_p10, delta_p90 = estimar_bandas_cuantilicas(X_train, y_train, x_hoy, delta_pred, rmse)
        nivel_pred = nivel_actual + delta_pred
        fecha_obj = (ultima_fecha + pd.Timedelta(days=h)).date()

        filas_proj.append({
            "fecha_emision": ultima_fecha.date(),
            "fecha_objetivo": fecha_obj,
            "horizonte_dias": h,
            "nivel_actual_m": round(nivel_actual, 2),
            "delta_estimado_m": round(delta_pred, 3),
            "nivel_estimado_m": round(nivel_pred, 2),
            "escenario_conservador_p10_m": round(nivel_actual + delta_p10, 2),
            "escenario_critico_p90_m": round(nivel_actual + delta_p90, 2),
            "rmse_cm": round(rmse * 100, 1),
            "mae_cm": round(mae * 100, 1),
            "sesgo_cm": round(sesgo * 100, 1),
            "mae_persistencia_cm": round(mae_persist * 100, 1),
            "skill_score_pct": round(skill_pct, 1),
            "modelo_usado": nombre_modelo,
            "dias_entrenamiento": len(df),
        })

    df_proj = pd.DataFrame(filas_proj)
    df_proj.to_csv(ARCHIVO_PROYECCION, index=False)

    if ARCHIVO_HIST_PROJ.exists():
        hist_p = pd.read_csv(ARCHIVO_HIST_PROJ)
        hist_p = pd.concat([hist_p, df_proj], ignore_index=True)
        hist_p = hist_p.drop_duplicates(subset=["fecha_emision", "fecha_objetivo"], keep="last")
    else:
        hist_p = df_proj.copy()
    hist_p.to_csv(ARCHIVO_HIST_PROJ, index=False)

    return df_proj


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


def enviar_alerta_telegram(df_hist: pd.DataFrame, df_proj: pd.DataFrame):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return
    serie_conc = df_hist["concepcion"].dropna()
    fecha_hoy = serie_conc.index[-1].strftime("%d/%m/%Y")
    nivel_hoy = float(serie_conc.iloc[-1])
    var_hoy_cm = (nivel_hoy - float(serie_conc.iloc[-2])) * 100 if len(serie_conc) >= 2 else 0.0

    p3 = df_proj.loc[df_proj["horizonte_dias"] == 3, "nivel_estimado_m"].iloc[0]
    p7 = df_proj.loc[df_proj["horizonte_dias"] == 7, "nivel_estimado_m"].iloc[0]
    p15 = df_proj.loc[df_proj["horizonte_dias"] == 15, "nivel_estimado_m"].iloc[0]

    mensaje = (
        f"🌊 *Río Paraguay — Concepción ({fecha_hoy})*\n"
        f"• *Nivel hoy:* {nivel_hoy:.2f} m ({var_hoy_cm:+.0f} cm)\n"
        f"• *En 3 días:* {p3:.2f} m\n"
        f"• *En 7 días:* {p7:.2f} m\n"
        f"• *En 15 días:* {p15:.2f} m"
    )
    try:
        requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage",
            data={"chat_id": TELEGRAM_CHAT_ID, "text": mensaje, "parse_mode": "Markdown"},
            timeout=20,
        )
    except Exception as e:
        log.warning(f"No se pudo enviar alerta por Telegram: {e}")


def main(paginas_iniciales: int = PAGINAS_BACKFILL_INICIAL, forzar_tuning: bool = False):
    parser = argparse.ArgumentParser(description="Motor Predictivo Río Concepción")
    parser.add_argument("--paginas", type=int, default=paginas_iniciales)
    parser.add_argument("--tune", action="store_true", help="Recalibra hiperparámetros para minimizar MAE")
    args, _ = parser.parse_known_args()

    df_hist, df_clima, _ = sincronizar_base_datos(paginas_backfill=args.paginas)
    config_hp = cargar_o_calibrar_hiperparametros(df_hist, df_clima, forzar_tuning=(forzar_tuning or args.tune))
    df_proj = entrenar_y_predecir(df_hist, df_clima, config_hp, max_dias=15)
    ejecutar_auditoria(df_hist)
    enviar_alerta_telegram(df_hist, df_proj)
    log.info("Ejecución finalizada correctamente.")
    return df_hist, df_proj


if __name__ == "__main__":
    main()