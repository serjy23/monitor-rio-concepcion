"""Evaluación definida en PROTOCOLO.md. Uso: python investigacion/evaluacion.py [procesos]"""
import hashlib
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent))
import rio_concepcion_ml as m  # noqa: E402

CACHE = AQUI / "cache"
DATOS, SALIDA = AQUI / "datos" / "serie_congelada.csv.gz", AQUI / "resultados"
HORIZONTES = (1, 3, 5, 7, 10, 15)
PRINCIPALES = (3, 7, 15)
BLOQUES = [(f"{a}-01-01", f"{a + 3}-12-31") for a in range(1990, 2026, 4)] + [("2026-01-01", "2026-12-31")]
GRUPOS = {
    "aguas_arriba": lambda c: any(e in c for e in ("vallemi", "fuerte_olimpo", "bahia_negra", "isla_margarita")),
    "aguas_abajo": lambda c: "rosario" in c or "asuncion" in c,
    "lluvia": lambda c: "lluvia" in c or "api_" in c,
    "epoca": lambda c: c in ("sin_anio", "cos_anio"),
}


def congelar():
    """Une la base larga y la diaria una sola vez. Después siempre se lee el archivo congelado."""
    if not DATOS.exists():
        h = pd.read_csv(m.ARCHIVO_HISTORICO, parse_dates=["fecha"]).set_index("fecha").loc[:"2026-12-31"]
        niveles, clima = m.unir_historial_largo(h, pd.DataFrame(index=h.index))
        d = niveles.join(clima, how="outer").loc["1956-04-01":"2026-12-31"].round(4)
        d.to_csv(DATOS, compression={"method": "gzip", "mtime": 0}, index_label="fecha", lineterminator="\n")
        (DATOS.parent / "SHA256.txt").write_text(hashlib.sha256(DATOS.read_bytes()).hexdigest() + "  serie_congelada.csv.gz\n")


def leer():
    d = pd.read_csv(DATOS, parse_dates=["fecha"]).set_index("fecha").asfreq("D")
    return d[m.ESTACIONES_MODELO], d[list(m.PESOS_LLUVIA_CUENCA)]


def con_memoria(tarea):
    """Guarda cada tarea terminada para poder retomar si la corrida se corta."""
    h, bloque, ll, grupo = tarea
    f = CACHE / f"{h}_{bloque[0][:4]}_{int(ll)}_{grupo}.pkl"
    if f.exists():
        return pd.read_pickle(f)
    p = corrida(tarea)
    p.to_pickle(f.with_suffix(".tmp"), compression=None)
    f.with_suffix(".tmp").replace(f)
    return p


def corrida(tarea):
    """Un horizonte, un bloque y una variante de datos: entrena con el pasado y pronostica el bloque."""
    h, (desde, hasta), lluvia_futura, sin_grupo = tarea
    warnings.filterwarnings("ignore")
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import LinearRegression

    niveles, clima = leer()
    X, y = m.construir_variables(niveles, clima, h)
    if not lluvia_futura:
        X = X.drop(columns="lluvia_cuenca_futura_h")
    if sin_grupo:
        X = X.drop(columns=[c for c in X if GRUPOS[sin_grupo](c)])
    conc = niveles["concepcion"]
    idx = m.filas_entrenables(X, y)
    idx = idx[conc.reindex(idx).notna()]
    ini = pd.Timestamp(desde)
    entrena, prueba = idx[idx + pd.Timedelta(days=h) < ini], idx[(idx >= desde) & (idx <= hasta)]
    w = m.calcular_pesos_muestra(entrena, conc)
    mezcla = m.MezclaRio(hilos=1).ajustar(X.loc[entrena], y[entrena], w)
    P = mezcla.predecir(X.loc[prueba])
    if not sin_grupo:
        propias = [f"conc_diff_{k}d" for k in (1, 2, 3, 5, 7, 14)]
        P["tendencia"] = LinearRegression().fit(X.loc[entrena, propias].fillna(0), y[entrena]).predict(X.loc[prueba, propias].fillna(0))
        residuo = y[entrena] - mezcla.lineal.predict(X.loc[entrena, mezcla.cols_lineal])
        P["hibrido"] = P["lineal"] + HistGradientBoostingRegressor(**mezcla.hgb.get_params()).fit(X.loc[entrena], residuo, sample_weight=w).predict(X.loc[prueba])
        P["persistencia"] = 0.0
    P = P.assign(real=y[prueba], nivel=conc[prueba], cambio_3d=conc.diff(3)[prueba], h=h, bloque=desde[:4],
                 lluvia_futura=lluvia_futura, sin_grupo=sin_grupo or "")
    return P.rename_axis("fecha").reset_index()


if __name__ == "__main__":
    SALIDA.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    congelar()
    procesos = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    tareas = [(h, b, ll, None) for h in HORIZONTES for b in BLOQUES for ll in (False, True)]
    tareas += [(h, b, False, g) for h in PRINCIPALES for b in BLOQUES[:-1] for g in GRUPOS]
    with ProcessPoolExecutor(procesos) as ex:
        partes = []
        for i, p in enumerate(ex.map(con_memoria, tareas), 1):
            partes.append(p)
            if i % 20 == 0:
                print(f"{i}/{len(tareas)}", flush=True)
    pd.concat(partes, ignore_index=True).round(5).to_csv(SALIDA / "pronosticos.csv.gz", index=False)
    print(json.dumps({"tareas": len(tareas), "filas": int(sum(map(len, partes)))}))
