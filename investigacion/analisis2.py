"""Análisis de la ampliación 2 de PROTOCOLO.md."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
from analisis import diferencia, holm, medidas, subconjuntos  # noqa: E402

R, REP = AQUI / "resultados", 2000


def analizar_afluentes():
    T = pd.read_pickle(R / "pronosticos_afluentes.pkl")
    filas, comp = [], []
    for h in (3, 7, 15):
        d = T[T["h"] == h]
        b = d[d["variante"] == "base"].set_index("fecha")
        for v in ("lluvia", "glofas"):
            x = d[d["variante"] == v].set_index("fecha")
            b[f"mezcla_{v}"], b[f"lineal_{v}"] = x["mezcla"], x["lineal"]
        b = b.reset_index()
        for per, p in (("1990-2025", b[b["bloque"] < "2026"]), ("2026", b[b["bloque"] == "2026"])):
            S = {**subconjuntos(p), "sube": p[p["cambio_3d"] > .03]}
            for s, g in S.items():
                mets = ["lineal", "mezcla", "hibrido", "mezcla_lluvia", "lineal_lluvia", "mezcla_glofas", "lineal_glofas"]
                for k in mets:
                    q = g.dropna(subset=[k])
                    if len(q) >= 10:
                        filas.append({"periodo": per, "h": h, "subconjunto": s, "metodo": k, **medidas(q, k)})
                if per == "2026":
                    continue
                for a, c, pr in (("mezcla_lluvia", "mezcla", s == "sube"), ("lineal_lluvia", "lineal", False), ("mezcla_glofas", "mezcla", False),
                                 ("mezcla", "lineal", False), ("hibrido", "mezcla", False)):
                    comp.append({"h": h, "subconjunto": s, "a": a, "b": c, "principal": pr, **diferencia(g.dropna(subset=[a]), a, c)})
    C = pd.DataFrame(comp)
    C.loc[C["principal"], "p_holm"] = holm(C.loc[C["principal"], "p"])
    for nom, k in (("H1", (C["a"] == "mezcla") & (C["subconjunto"] == "todos")), ("H2", (C["a"] == "hibrido") & (C["subconjunto"] == "alto"))):
        C.loc[k, "repite"] = nom
    k = C["repite"].notna()
    C.loc[k, "p_holm"] = holm(C.loc[k, "p"])
    pd.DataFrame(filas).round(4).to_csv(R / "afluentes_metricas.csv", index=False)
    C.round(4).to_csv(R / "afluentes_comparaciones.csv", index=False)


def por_anios(d, col):
    """Media de col con remuestreo de años hidrológicos completos, todas las estaciones juntas."""
    g = d.groupby("anio")[col].agg(["sum", "count"]).to_numpy(float)
    x = g[np.random.default_rng(1).integers(0, len(g), (REP, len(g)))].sum(axis=1)
    b = x[:, 0] / x[:, 1]
    return {"media_cm": d[col].mean(), "ic_bajo": np.quantile(b, .025), "ic_alto": np.quantile(b, .975),
            "p": min(1, 2 * (1 + min((b <= 0).sum(), (b >= 0).sum())) / (REP + 1)), "anios": len(g), "casos": len(d)}


def analizar_extremas():
    T = pd.read_pickle(R / "pronosticos_extremas.pkl")
    mets = ["lineal", "hgb", "xgb", "mezcla"]
    for k in mets:
        T[f"e_{k}"] = (T["real"] - T[k]).abs() * 100
    T["e_igual"] = T["real"].abs() * 100
    T["objetivo"] = T["nivel"] + T["real"]
    llave = ["h", "estacion", "fecha"]
    W = T.pivot(index=llave, columns="escenario", values=[f"e_{k}" for k in mets])
    W.columns = [f"{a}_{b}" for a, b in W.columns]
    n = T[T["escenario"] == "nunca"].set_index(llave)
    W = W.join(n[["nivel", "cambio_3d", "anio", "p90", "max_entrena", "objetivo", "e_igual"]]).reset_index()
    tab, prin, est = [], [], []
    for h in (3, 7, 15):
        w = W[W["h"] == h]
        S = {"alto": w[w["nivel"] > w["p90"]], "alto_sube": w[(w["nivel"] > w["p90"]) & (w["cambio_3d"] > .03)],
             "supera_lo_visto": w[w["objetivo"] > w["max_entrena"]]}
        for s, g in S.items():
            for k in mets:
                tab.append({"h": h, "subconjunto": s, "metodo": k, "casos": len(g), "igual": g["e_igual"].mean(),
                            **{e: g[f"e_{k}_{e}"].mean() for e in ("vista", "control", "nunca")}})
            g = g.assign(**{f"det_{k}": g[f"e_{k}_nunca"] - g[f"e_{k}_control"] for k in mets})
            g["H6"] = g["det_mezcla"] - g["det_lineal"]
            g["nunca_mezcla_menos_lineal"] = g["e_mezcla_nunca"] - g["e_lineal_nunca"]
            g["vista_mezcla_menos_lineal"] = g["e_mezcla_vista"] - g["e_lineal_vista"]
            for q in ("H6", "det_mezcla", "det_lineal", "nunca_mezcla_menos_lineal", "vista_mezcla_menos_lineal"):
                prin.append({"h": h, "subconjunto": s, "medida": q, "principal": q == "H6" and s == "alto", **por_anios(g, q)})
            if s == "alto":
                est += [{"h": h, "estacion": e, **{x: q[x].mean() for x in ("det_lineal", "det_mezcla", "e_lineal_nunca", "e_mezcla_nunca", "e_igual")}, "casos": len(q)}
                        for e, q in g.groupby("estacion")]
    P = pd.DataFrame(prin)
    P.loc[P["principal"], "p_holm"] = holm(P.loc[P["principal"], "p"])
    pd.DataFrame(tab).round(3).to_csv(R / "extremas_metricas.csv", index=False)
    P.round(4).to_csv(R / "extremas_comparaciones.csv", index=False)
    pd.DataFrame(est).round(3).to_csv(R / "extremas_estaciones.csv", index=False)


if __name__ == "__main__":
    for parte in sys.argv[1:] or ("afluentes", "extremas"):
        {"afluentes": analizar_afluentes, "extremas": analizar_extremas}[parte]()
