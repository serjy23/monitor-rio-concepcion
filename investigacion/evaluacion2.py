"""Ampliación 2 de PROTOCOLO.md. Uso: python investigacion/evaluacion2.py <afluentes|extremas> [procesos]"""
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path[:0] = [str(AQUI), str(AQUI.parent)]
import evaluacion as v1  # noqa: E402
import rio_concepcion_ml as m  # noqa: E402
from calidad import ORDEN  # noqa: E402

CACHE, PLAZOS = AQUI / "cache2", (3, 7, 15)
AFLUENTES = {"apa": "lluvia_san_carlos_apa", "aquidaban": "lluvia_paso_barreto"}


def datos():
    return pd.read_csv(AQUI / "datos" / "serie_corregida.csv.gz", parse_dates=["fecha"]).set_index("fecha").asfreq("D")


def afluentes(tarea):
    h, (desde, hasta), variante = tarea
    from sklearn.ensemble import HistGradientBoostingRegressor
    d = datos()
    niveles, conc = d[m.ESTACIONES_MODELO], d["concepcion"]
    X, y = m.construir_variables(niveles, d[list(m.PESOS_LLUVIA_CUENCA)], h)
    X = X.drop(columns="lluvia_cuenca_futura_h")
    if variante != "base":
        extra = pd.read_csv(AQUI / "datos" / "lluvia_afluentes.csv.gz", parse_dates=["fecha"]).set_index("fecha").reindex(X.index)
        for n, c in AFLUENTES.items():
            for k in (3, 7, 30):
                X[f"lluvia_{n}_{k}d"] = extra[c].rolling(k, min_periods=1).sum()
    if variante == "glofas":
        q = np.log1p(pd.read_csv(AQUI / "datos" / "caudal_glofas.csv.gz", parse_dates=["fecha"]).set_index("fecha").reindex(X.index))
        for c in q:
            X[f"caudal_{c}"] = q[c]
            for k in (1, 3, 7):
                X[f"caudal_{c}_dif{k}"] = q[c].diff(k)
    idx = m.filas_entrenables(X, y)
    idx = idx[conc.reindex(idx).notna()]
    entrena, prueba = idx[idx + pd.Timedelta(days=h) < pd.Timestamp(desde)], idx[(idx >= desde) & (idx <= hasta)]
    w = m.calcular_pesos_muestra(entrena, conc)
    M = m.MezclaRio(hilos=1).ajustar(X.loc[entrena], y[entrena], w)
    P = M.predecir(X.loc[prueba])
    if variante == "base":
        res = y[entrena] - M.lineal.predict(X.loc[entrena, M.cols_lineal])
        P["hibrido"] = P["lineal"] + HistGradientBoostingRegressor(**M.hgb.get_params()).fit(X.loc[entrena], res, sample_weight=w).predict(X.loc[prueba])
    return P.assign(real=y[prueba], nivel=conc[prueba], cambio_3d=conc.diff(3)[prueba], h=h, bloque=desde[:4], variante=variante)


def variables_estacion(d, e, h):
    k = ORDEN.index(e)
    usa = [e] + ORDEN[max(0, k - 3):k][::-1] + ORDEN[k + 1:k + 2]
    X = {f"{x}_dif{j}": d[x].diff(j) for x in usa for j in (1, 2, 3, 5, 7, 14)}
    X |= {f"grad_{x}": d[x] - d[e] for x in usa[1:]}
    ang = 2 * np.pi * d.index.day_of_year / 365.25
    X |= {"nivel_conc": d[e], "sin_anio": pd.Series(np.sin(ang), d.index), "cos_anio": pd.Series(np.cos(ang), d.index)}
    return pd.DataFrame(X), d[e].shift(-h) - d[e]


def anios_crecida(d, e):
    """Año hidrológico (se nombra por el año en que termina). Sirven los que tienen al menos 270 días medidos."""
    ah = pd.Series(d.index.year + (d.index.month >= 9), d.index)
    g = d[e].groupby(ah)
    mx = g.max()[g.count() >= 270]
    if 2027 not in mx.index and d[e]["2026-09-01":].notna().sum() > 60:
        mx[2027] = d[e]["2026-09-01":].max()  # temporada en curso, con la crecida récord
    return ah, mx.index[mx > mx.quantile(.8)].to_numpy(), mx.index.to_numpy()


def extremas(tarea):
    h, e, escenario, grupo = tarea
    d = datos()
    X, y = variables_estacion(d, e, h)
    ah, crecidas, todos = anios_crecida(d, e)
    azar = np.random.default_rng(7)
    grupos = np.array_split(azar.permutation(crecidas), 4)
    prueba_a = crecidas if escenario == "nunca" else grupos[grupo]
    fuera = set(crecidas) if escenario == "nunca" else set(prueba_a)
    if escenario == "control":
        tranquilos = np.setdiff1d(todos, crecidas)
        fuera |= set(np.random.default_rng(100 + grupo).choice(tranquilos, len(crecidas) - len(prueba_a), replace=False))
    ok = y.notna() & d[e].notna()
    ah_obj = pd.Series((d.index + pd.Timedelta(days=h)).year + ((d.index + pd.Timedelta(days=h)).month >= 9), d.index)
    entrena = d.index[ok & ~ah.isin(fuera) & ~ah_obj.isin(fuera)]
    prueba = d.index[ok & ah.isin(prueba_a)]
    P = m.MezclaRio(hilos=1).ajustar(X.loc[entrena], y[entrena], m.calcular_pesos_muestra(entrena, d[e])).predecir(X.loc[prueba])
    return P.assign(real=y[prueba], nivel=d.loc[prueba, e], cambio_3d=d[e].diff(3)[prueba], h=h, estacion=e, escenario=escenario,
                    anio=ah[prueba], p90=d[e].quantile(.9), max_entrena=d.loc[entrena, e].max(), n_entrena=len(entrena))


def con_memoria(a):
    parte, t = a
    f = CACHE / (parte + "_" + "_".join(str(x[0][:4] if isinstance(x, tuple) else x) for x in t) + ".pkl")
    if f.exists():
        return pd.read_pickle(f)
    warnings.filterwarnings("ignore")
    p = {"afluentes": afluentes, "extremas": extremas}[parte](t).rename_axis("fecha").reset_index()
    p.to_pickle(f.with_suffix(".tmp"), compression=None)
    f.with_suffix(".tmp").replace(f)
    return p


def tareas(parte):
    if parte == "afluentes":
        t = [(h, b, v) for h in PLAZOS for b in v1.BLOQUES for v in ("base", "lluvia")]
        return t + [(h, b, "glofas") for h in PLAZOS for b in v1.BLOQUES if b[0] >= "2006"]
    return [(h, e, s, g) for h in PLAZOS for e in ORDEN for s, gs in (("nunca", [0]), ("vista", range(4)), ("control", range(4))) for g in gs]


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True)
    parte, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 5
    T = tareas(parte)
    with ProcessPoolExecutor(n) as ex:
        R = pd.concat(ex.map(con_memoria, [(parte, t) for t in T]), ignore_index=True)
    R.to_pickle(AQUI / "resultados" / f"pronosticos_{parte}.pkl")
    print(parte, len(T), "tareas", len(R), "filas")
