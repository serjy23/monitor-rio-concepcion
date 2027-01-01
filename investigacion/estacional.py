"""Estudio estacional definido en la ampliación 1 de PROTOCOLO.md."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
D, R, UMBRAL, REP = AQUI / "datos", AQUI / "resultados", 5.5, 2000


def leer_psl(f):
    filas = [l.split() for l in (D / f).read_text().splitlines()]
    d = {pd.Timestamp(int(x[0]), k + 1, 1): float(v) for x in filas if len(x) == 13 and x[0].isdigit() for k, v in enumerate(x[1:])}
    return pd.Series(d).where(lambda s: s > -90)


def leer_indices():
    n = pd.read_csv(D / "nino34_cpc.txt", sep=r"\s+", header=0, names=["a", "m", "v1", "a1", "v2", "a2", "v3", "a3", "v4", "n34"])
    n34 = pd.Series(n["n34"].to_numpy(), pd.to_datetime(dict(year=n["a"], month=n["m"], day=1)))
    return pd.DataFrame({"n34": n34, "tna": leer_psl("tna_psl.txt"), "tsa": leer_psl("tsa_psl.txt")})


def armar():
    d = pd.read_csv(D / "serie_congelada.csv.gz", parse_dates=["fecha"]).set_index("fecha").asfreq("D")
    c, lluvia = d["concepcion"], .5 * d["lluvia_conc"] + .35 * d["lluvia_vallemi"] + .15 * d["lluvia_fuerte_olimpo"]
    I, filas = leer_indices(), []
    for t in pd.date_range("1966-01-01", "2026-12-01", freq="MS"):
        ayer = t - pd.Timedelta(days=1)
        f = {"t": t, "conc": c.get(ayer), "bahia": d["bahia_negra"].get(ayer), "cambio30": c.get(ayer) - c.get(ayer - pd.Timedelta(days=30)),
             "lluvia90": lluvia[ayer - pd.Timedelta(days=89):ayer].sum(), "sen": np.sin(2 * np.pi * t.month / 12), "cos": np.cos(2 * np.pi * t.month / 12)}
        f |= I.reindex([t - pd.DateOffset(months=2)]).iloc[0].to_dict()
        f |= {"n34_sen": f["n34"] * f["sen"], "n34_cos": f["n34"] * f["cos"]}
        for nom, a, b in (("m1_3", 0, 3), ("m4_6", 3, 6)):
            v = c[t + pd.DateOffset(months=a):t + pd.DateOffset(months=b) - pd.Timedelta(days=1)]
            completo = t + pd.DateOffset(months=b) - pd.Timedelta(days=1) <= c.index[-1]
            f[nom] = v.max() if completo and v.notna().mean() > .9 else np.nan
        filas.append(f)
    return pd.DataFrame(filas).set_index("t")


A = ["conc", "bahia", "cambio30", "lluvia90", "sen", "cos"]
B = A + ["n34", "tna", "tsa", "n34_sen", "n34_cos"]


def adelante(T, obj, meses):
    out = []
    T = T.dropna(subset=B + [obj])
    for a in range(1990, 2026):
        e = T[T.index + pd.DateOffset(months=meses) <= f"{a}-01-01"]
        p = T[T.index.year == a]
        if p.empty:
            continue
        r = pd.DataFrame({"real": p[obj], "clima": [e.loc[e.index.month == x.month, obj].mean() for x in p.index],
                          "p_clima": [(e.loc[e.index.month == x.month, obj] >= UMBRAL).mean() for x in p.index]})
        for n, cols in (("A", A), ("B", B)):
            r[n] = make_pipeline(StandardScaler(), Ridge(alpha=10)).fit(e[cols], e[obj]).predict(p[cols])
            r[f"p_{n}"] = make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=1000)).fit(e[cols], e[obj] >= UMBRAL).predict_proba(p[cols])[:, 1]
        out.append(r)
    return pd.concat(out)


def remuestreo(d, anio):
    g = d.groupby(anio).agg(["sum", "count"]).to_numpy(float)
    x = g[np.random.default_rng(1).integers(0, len(g), (REP, len(g)))].sum(axis=1)
    b = x[:, 0] / x[:, 1]
    return {"dif": d.mean(), "ic_bajo": np.quantile(b, .025), "ic_alto": np.quantile(b, .975), "p": min(1, 2 * (1 + min((b <= 0).sum(), (b >= 0).sum())) / (REP + 1))}


if __name__ == "__main__":
    from analisis import holm
    T, filas, comp = armar(), [], []
    for obj, meses in (("m1_3", 3), ("m4_6", 6)):
        r = adelante(T, obj, meses)
        r.round(4).to_csv(R / f"estacional_{obj}.csv")
        ev = r["real"] >= UMBRAL
        for n in ("clima", "A", "B"):
            filas.append({"objetivo": obj, "modelo": n, "emisiones": len(r), "mae_cm": (r["real"] - r[n]).abs().mean() * 100,
                          "mae_cm_si_llega": (r["real"] - r[n]).abs()[ev].mean() * 100, "brier": ((r[f"p_{n}"] - ev) ** 2).mean(), "eventos": int(ev.sum())})
        an = r.index.year
        for x, y in (("B", "A"), ("A", "clima")):
            comp.append({"objetivo": obj, "medida": "MAE cm", "a": x, "b": y, **remuestreo(((r["real"] - r[x]).abs() - (r["real"] - r[y]).abs()) * 100, an)})
            comp.append({"objetivo": obj, "medida": "Brier", "a": x, "b": y, **remuestreo((r[f"p_{x}"] - ev) ** 2 - (r[f"p_{y}"] - ev) ** 2, an)})
    C = pd.DataFrame(comp)
    k = (C["medida"] == "MAE cm") & (C["a"] == "B")
    C.loc[k, "p_holm"] = holm(C.loc[k, "p"])
    pd.DataFrame(filas).round(4).to_csv(R / "estacional_metricas.csv", index=False)
    C.round(4).to_csv(R / "estacional_comparaciones.csv", index=False)

    d = pd.read_csv(D / "serie_congelada.csv.gz", parse_dates=["fecha"]).set_index("fecha")["concepcion"]
    n34 = leer_indices()["n34"]
    Y = pd.DataFrame([{"anio": a + 1, "n34_ond": n34[f"{a}-10":f"{a}-12"].mean(), "maximo": d[f"{a + 1}-01":f"{a + 1}-07"].max()} for a in range(1956, 2025)])
    Y.round(3).to_csv(R / "estacional_anios.csv", index=False)
    tab = []
    for nom, k in (("Niño ≥ 1,0", Y["n34_ond"] >= 1), ("Niño ≥ 1,5", Y["n34_ond"] >= 1.5)):
        s, n = (Y.loc[k, "maximo"] >= UMBRAL), (Y.loc[~k, "maximo"] >= UMBRAL)
        o, p = fisher_exact([[s.sum(), (~s).sum()], [n.sum(), (~n).sum()]])
        tab.append({"grupo": nom, "anios": int(k.sum()), "con_crecida": int(s.sum()), "resto_anios": int((~k).sum()), "resto_con_crecida": int(n.sum()), "razon_chances": o, "p_fisher": p})
    pd.DataFrame(tab).round(4).to_csv(R / "estacional_frecuencias.csv", index=False)
    for f in ("metricas", "comparaciones", "frecuencias"):
        print(pd.read_csv(R / f"estacional_{f}.csv").to_string(), "\n")
