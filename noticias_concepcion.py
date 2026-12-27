#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Lector de noticias locales (RSS) + motor de acciones sugeridas para Concepción.
Usa únicamente librería estándar + requests (sin dependencias extra).
"""

import datetime
import email.utils
import html
import json
import re
import unicodedata
import urllib.parse
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

try:
    from zoneinfo import ZoneInfo
    TZ_PY = ZoneInfo("America/Asuncion")
except Exception:
    TZ_PY = datetime.timezone(datetime.timedelta(hours=-3))

HEADERS_HTTP = {
    "User-Agent": "Mozilla/5.0 (compatible; MonitorRioConcepcion/1.0)"
}

CONSULTAS_GOOGLE_NEWS = [
    '"Concepción" ("río Paraguay" OR inundación OR crecida OR COE OR evacuación OR temporal OR lluvia)',
    '("Vallemí" OR "Fuerte Olimpo" OR "Aquidabán" OR "Ypané") ("río Paraguay" OR crecida OR desborde)',
]

URL_ABC_NACIONALES = "https://www.abc.com.py/arc/outboundfeeds/rss/nacionales/"

REGLAS_ACCION = [
    (
        "Evacuación y albergues",
        "Alta",
        1,
        ["evacuac", "coe", "albergue", "refugio", "desplazad", "alto riesgo", "san jose olero", "calaverita"],
        "Priorizar el traslado diurno de adultos mayores, niños, embarazadas y personas con movilidad reducida; verificar puntos de refugio vigentes con el COE y resguardar documentos y medicamentos en bolsa impermeable.",
    ),
    (
        "Riesgo estructural y muro",
        "Alta",
        1,
        ["muro", "filtraci", "derrumbe", "socavac", "hundimiento", "puerto antiguo", "fisura", "colapso"],
        "Evitar acercarse a la ribera socavada, muros de contención con filtraciones o estructuras húmedas antiguas; reportar fisuras nuevas a la Municipalidad o Bomberos Voluntarios (132).",
    ),
    (
        "Rutas, puentes y raudales",
        "Media",
        2,
        ["puente", "nanawa", "ruta", "clausur", "inhabilitad", "cortad", "raudal", "aislad", "transito", "tagatiya"],
        "Confirmar el estado de puentes y accesos (como Puente Nanawa / PY05 y ruta PY22) antes de viajar; no cruzar calles anegadas donde no se vea el cordón.",
    ),
    (
        "Energía, agua y salud",
        "Media",
        2,
        ["ande", "cable", "electri", "agua potable", "essap", "salud", "dengue", "leptospirosis", "hospital", "vibora"],
        "Si ingresa agua a la vivienda bajar la llave térmica general, reportar cables caídos al 160 (ANDE), usar agua hervida o potabilizada (2 gotas de lavandina común por litro y reposo de 30 min) y evitar el agua estancada.",
    ),
    (
        "Lluvias y alertas DMH",
        "Seguimiento",
        3,
        ["temporal", "tormenta", "milimetro", "mm", "alerta", "dmh", "meteorologia", "lluvia"],
        "Vigilar la crecida rápida de arroyos internos (Calaverita, Guasu y Zanja León), porque el río Paraguay alto frena el escurrimiento pluvial y acelera anegamientos urbanos.",
    ),
]


def _normalizar(texto: str) -> str:
    txt = unicodedata.normalize("NFKD", str(texto))
    txt = "".join(c for c in txt if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", txt).strip().lower()


def _limpiar_html(texto: str) -> str:
    sin_tags = re.sub(r"<[^>]+>", " ", html.unescape(texto or ""))
    return re.sub(r"\s+", " ", sin_tags).strip()


def _parsear_fecha_rss(fecha_raw: str):
    if not fecha_raw:
        return None
    try:
        dt = email.utils.parsedate_to_datetime(fecha_raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.timezone.utc)
        return dt.astimezone(TZ_PY)
    except Exception:
        return None


def _leer_feed_xml(url: str, fuente_defecto: str, timeout: int = 12) -> list[dict]:
    items = []
    try:
        resp = requests.get(url, headers=HEADERS_HTTP, timeout=timeout)
        resp.raise_for_status()
        root = ET.fromstring(resp.content)
        for el in root.findall(".//item"):
            titulo_raw = _limpiar_html(el.findtext("title", ""))
            link = (el.findtext("link", "") or "").strip()
            pub_dt = _parsear_fecha_rss(el.findtext("pubDate", ""))
            resumen = _limpiar_html(el.findtext("description", ""))
            fuente = (el.findtext("source", "") or fuente_defecto).strip()

            if fuente and titulo_raw.endswith(f" - {fuente}"):
                titulo_raw = titulo_raw[: -(len(fuente) + 3)].strip()

            if titulo_raw and link.startswith("http"):
                items.append({
                    "titulo": titulo_raw,
                    "fuente": fuente,
                    "link": link,
                    "fecha_dt": pub_dt,
                    "fecha_txt": pub_dt.strftime("%d/%m/%Y %H:%M PY") if pub_dt else "Sin fecha",
                    "resumen": resumen[:240],
                })
    except Exception:
        return []
    return items


def _clasificar_item(titulo: str, resumen: str) -> list[dict]:
    texto = _normalizar(f"{titulo} {resumen}")
    hallazgos = []
    for categoria, prioridad, orden, keywords, accion in REGLAS_ACCION:
        if any(kw in texto for kw in keywords):
            hallazgos.append({
                "categoria": categoria,
                "prioridad": prioridad,
                "orden": orden,
                "accion": accion,
            })
    return hallazgos


def obtener_noticias_y_acciones(dias_max: int = 7, limite: int = 40) -> dict:
    """Descarga noticias recientes, elimina duplicados y deriva acciones priorizadas."""
    urls = [
        (f"https://news.google.com/rss/search?q={urllib.parse.quote_plus(q)}&hl=es-419&gl=PY&ceid=PY:es-419", "Google News")
        for q in CONSULTAS_GOOGLE_NEWS
    ] + [(URL_ABC_NACIONALES, "ABC Color")]
    with ThreadPoolExecutor(max_workers=len(urls)) as ex:
        *de_google, de_abc = ex.map(lambda u: _leer_feed_xml(*u), urls)
    brutos = [item for feed in de_google for item in feed]

    palabras_cuenca = [
        "concepcion", "vallemi", "chaco'i", "calaverita",
        "san jose olero", "nanawa", "aquidaban", "ypane", "rio paraguay",
    ]
    for item in de_abc:
        if any(p in _normalizar(f"{item['titulo']} {item['resumen']}") for p in palabras_cuenca):
            brutos.append(item)

    ahora_py = datetime.datetime.now(TZ_PY)
    corte = ahora_py - datetime.timedelta(days=dias_max)

    vistos = set()
    filtradas = []
    for it in brutos:
        if it["fecha_dt"] is not None and it["fecha_dt"] < corte:
            continue
        clave = re.sub(r"[^a-z0-9]", "", _normalizar(it["titulo"]))[:55]
        if not clave or clave in vistos:
            continue
        vistos.add(clave)
        cats = _clasificar_item(it["titulo"], it["resumen"])
        it["etiquetas"] = [c["categoria"] for c in cats]
        it["prioridad_max"] = min((c["orden"] for c in cats), default=4)
        it["_hallazgos"] = cats
        filtradas.append(it)

    filtradas.sort(
        key=lambda x: (
            x["prioridad_max"],
            -(x["fecha_dt"].timestamp() if x["fecha_dt"] else 0.0),
        )
    )
    noticias_final = filtradas[:limite]

    acciones_por_cat = {}
    for it in noticias_final:
        for h in it["_hallazgos"]:
            cat = h["categoria"]
            if cat not in acciones_por_cat:
                acciones_por_cat[cat] = {
                    "categoria": cat,
                    "prioridad": h["prioridad"],
                    "orden": h["orden"],
                    "accion": h["accion"],
                    "disparado_por": it["titulo"],
                    "fuente": it["fuente"],
                }

    for it in noticias_final:
        it.pop("_hallazgos", None)
        it.pop("fecha_dt", None)

    acciones_final = sorted(acciones_por_cat.values(), key=lambda a: a["orden"])
    return {
        "actualizado_py": ahora_py.strftime("%d/%m/%Y %H:%M PY"),
        "noticias": noticias_final,
        "acciones": acciones_final,
    }


def filtrar_por_dias(paquete: dict, dias_max: int, limite: int = 12) -> dict:
    """Recorta un paquete ya descargado, sin volver a consultar los diarios."""
    corte = datetime.datetime.now(TZ_PY).replace(tzinfo=None) - datetime.timedelta(days=dias_max)
    noticias = []
    for n in paquete.get("noticias", []):
        try:
            if datetime.datetime.strptime(n["fecha_txt"], "%d/%m/%Y %H:%M PY") < corte:
                continue
        except ValueError:
            pass  # Sin fecha: se conserva, igual que al descargar
        noticias.append(n)
    noticias = noticias[:limite]
    acciones = []
    for categoria, prioridad, orden, _, accion in sorted(REGLAS_ACCION, key=lambda r: r[2]):
        origen = next((n for n in noticias if categoria in n.get("etiquetas", [])), None)
        if origen:
            acciones.append({"categoria": categoria, "prioridad": prioridad, "orden": orden, "accion": accion,
                             "disparado_por": origen["titulo"], "fuente": origen["fuente"]})
    return {"actualizado_py": paquete.get("actualizado_py", "s/d"), "noticias": noticias, "acciones": acciones}


def guardar_cache_noticias(ruta: Path = Path("datos_rio_concepcion/noticias_locales.json")) -> dict:
    datos = obtener_noticias_y_acciones()
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(datos, indent=2, ensure_ascii=False), encoding="utf-8")
    return datos


if __name__ == "__main__":
    res = guardar_cache_noticias()
    print(f"Noticias guardadas: {len(res['noticias'])} | Acciones detectadas: {len(res['acciones'])}")