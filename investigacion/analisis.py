"""Tablas y pruebas definidas en PROTOCOLO.md, a partir de resultados/pronosticos.csv.gz."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent))
import rio_concepcion_ml as m  # noqa: E402

R = AQUI / "resultados"
METODOS = ["persistencia", "tendencia", "lineal", "mezcla", "hibrido"]
PRINCIPALES, ALTO, REPETICIONES = (3, 7, 15), 5.5, 2000


def subconjuntos(d):
    alto = d["nivel"] >= ALTO
    return {"todos": d, "alto": d[alto], "alto_sube": d[alto & (d["cambio_3d"] > 0.03)]}


def medidas(g, met):
    sim, obs = g["nivel"] + g[met], g["nivel"] + g["real"]
    e = sim - obs
    r = np.corrcoef(sim, obs)[0, 1]
    kge = 1 - np.sqrt((r - 1) ** 2 + (sim.std() / obs.std() - 1) ** 2 + (sim.mean() / obs.mean() - 1) ** 2)
    return {"dias": len(g), "mae_cm": e.abs().mean() * 100, "rmse_cm": np.sqrt((e ** 2).mean()) * 100, "sesgo_cm": e.mean() * 100,
            "nse": 1 - (e ** 2).sum() / ((obs - obs.mean()) ** 2).sum(), "kge": kge,
            "habilidad_mae": 1 - e.abs().mean() / g["real"].abs().mean()}


def diferencia(g, a, b, semilla=1):
    """MAE(a) - MAE(b) en cm, remuestreando años completos. Negativo: a es mejor."""
    d = ((g["real"] - g[a]).abs() - (g["real"] - g[b]).abs()) * 100
    por_anio = d.groupby(g["fecha"].dt.year).agg(["sum", "count"]).to_numpy(float)
    azar = np.random.default_rng(semilla).integers(0, len(por_anio), (REPETICIONES, len(por_anio)))
    x = por_anio[azar].sum(axis=1)
    b_ = x[:, 0] / x[:, 1]
    p = min(1.0, 2 * (1 + min((b_ <= 0).sum(), (b_ >= 0).sum())) / (REPETICIONES + 1))
    return {"dif_cm": d.mean(), "ic_bajo": np.quantile(b_, .025), "ic_alto": np.quantile(b_, .975), "p": p, "anios": len(por_anio)}


def holm(p):
    p = np.asarray(p)
    orden, n, tope, out = np.argsort(p), len(p), 0.0, np.empty(len(p))
    for i, k in enumerate(orden):
        tope = max(tope, min(1.0, (n - i) * p[k]))
        out[k] = tope
    return out


def rangos(d, h, ventana=730, paso=0.02, nominal=0.8):
    """Rango fijo por régimen (bloques anteriores) y conforme adaptativo (solo errores ya conocidos)."""
    d = d.sort_values("fecha").reset_index(drop=True)
    d["err"], d["regimen"] = d["real"] - d["mezcla"], m.clasificar_regimen(d["nivel"], d["cambio_3d"])
    d["f_bajo"] = d["f_alto"] = np.nan
    for b in sorted(d["bloque"].unique())[1:]:
        previo = d[(d["bloque"] < b) & (d["fecha"] + pd.Timedelta(days=h) < pd.Timestamp(f"{b}-01-01"))]
        for reg in d.loc[d["bloque"] == b, "regimen"].unique():
            e = previo.loc[previo["regimen"] == reg, "err"]
            e = e if len(e) >= 30 else previo["err"]
            k = (d["bloque"] == b) & (d["regimen"] == reg)
            d.loc[k, ["f_bajo", "f_alto"]] = e.quantile([.1, .9]).to_numpy()
    fechas, abso = d["fecha"].to_numpy(), d["err"].abs().to_numpy()
    conocido = np.searchsorted(fechas, fechas - np.timedelta64(h, "D"), side="right")  # errores cuyo objetivo ya se midió
    alfa, medio, dentro, hecho = 1 - nominal, np.full(len(d), np.nan), np.full(len(d), np.nan), 0
    for i in range(len(d)):
        n = conocido[i]
        for j in range(hecho, n):
            if not np.isnan(dentro[j]):
                alfa += paso * ((1 - nominal) - (1 - dentro[j]))
        hecho = max(hecho, n)
        if n >= 365:
            # Con alfa <= 0 hace falta un rango mayor que todo error visto: se usa el máximo ampliado 50 %.
            v = abso[max(0, n - ventana):n]
            medio[i] = v.max() * 1.5 if alfa <= 0 else np.quantile(v, min(1.0, max(0.0, 1 - alfa)))
            dentro[i] = float(abso[i] <= medio[i])
    d["a_bajo"], d["a_alto"] = -medio, medio
    return d


def medir_rango(g, pre, nominal=0.8):
    lo, hi, e, a = g[f"{pre}_bajo"], g[f"{pre}_alto"], g["err"], 1 - nominal
    return {"dias": len(g), "cobertura": ((e >= lo) & (e <= hi)).mean(), "ancho_cm": (hi - lo).mean() * 100,
            "puntaje_cm": ((hi - lo) + 2 / a * (lo - e).clip(lower=0) + 2 / a * (e - hi).clip(lower=0)).mean() * 100}


def main():
    T = pd.read_csv(R / "pronosticos.csv.gz", parse_dates=["fecha"], keep_default_na=True)
    T["bloque"], T["sin_grupo"] = T["bloque"].astype(str), T["sin_grupo"].fillna("")
    base = T[T["sin_grupo"] == ""]
    filas, avisos = [], []
    for (ll, h), d in base.groupby(["lluvia_futura", "h"]):
        for per, x in (("1990-2025", d[d["bloque"] < "2026"]), ("2026", d[d["bloque"] == "2026"])):
            for sub, g in subconjuntos(x).items():
                if len(g) >= 10:
                    filas += [{"periodo": per, "lluvia_futura": ll, "h": h, "subconjunto": sub, "metodo": k, **medidas(g, k)} for k in METODOS]
            g = x[x["nivel"] < ALTO]
            real = g["nivel"] + g["real"] >= ALTO
            for k in METODOS:
                av = g["nivel"] + g[k] >= ALTO
                avisos.append({"periodo": per, "lluvia_futura": ll, "h": h, "metodo": k, "cruces": int(real.sum()), "avisos": int(av.sum()),
                               "detectados": int((real & av).sum()), "detecta": (real & av).sum() / max(1, real.sum()),
                               "falsas": (av & ~real).sum() / max(1, av.sum())})
    pd.DataFrame(filas).round(4).to_csv(R / "metricas.csv", index=False)
    pd.DataFrame(avisos).round(4).to_csv(R / "avisos_cruce.csv", index=False)

    comp = []
    for h in sorted(base["h"].unique()):
        d = base[(base["h"] == h) & ~base["lluvia_futura"] & (base["bloque"] < "2026")]
        for sub, g in subconjuntos(d).items():
            for a, b in (("mezcla", "lineal"), ("hibrido", "mezcla"), ("hibrido", "lineal"), ("lineal", "persistencia"), ("mezcla", "tendencia")):
                pr = h in PRINCIPALES and ((a, b, sub) in (("mezcla", "lineal", "todos"), ("hibrido", "mezcla", "alto")))
                comp.append({"h": h, "subconjunto": sub, "a": a, "b": b, "principal": pr, **diferencia(g, a, b)})
    C = pd.DataFrame(comp)
    C.loc[C["principal"], "p_holm"] = holm(C.loc[C["principal"], "p"])
    C.round(4).to_csv(R / "comparaciones.csv", index=False)

    rr, series = [], []
    for h in sorted(base["h"].unique()):
        d = rangos(base[(base["h"] == h) & ~base["lluvia_futura"]], h)
        d = d[(d["bloque"] >= "1994") & d["a_alto"].notna()]
        for per, x in (("1994-2025", d[d["bloque"] < "2026"]), ("2026", d[d["bloque"] == "2026"])):
            for sub, g in subconjuntos(x).items():
                if len(g) >= 10:
                    rr += [{"periodo": per, "h": h, "subconjunto": sub, "rango": n, **medir_rango(g, p)} for n, p in (("fijo", "f"), ("adaptativo", "a"))]
        series.append(d[d["bloque"] == "2026"])
    pd.DataFrame(rr).round(4).to_csv(R / "rangos.csv", index=False)
    pd.concat(series).round(4).to_csv(R / "rangos_2026.csv", index=False)

    ab = []
    for h in PRINCIPALES:
        ref = base[(base["h"] == h) & ~base["lluvia_futura"] & (base["bloque"] < "2026")].set_index("fecha")
        for gr, x in T[(T["h"] == h) & (T["sin_grupo"] != "")].groupby("sin_grupo"):
            j = ref.assign(sin=x.set_index("fecha")["mezcla"]).reset_index()
            for sub, g in subconjuntos(j).items():
                ab.append({"h": h, "sin_grupo": gr, "subconjunto": sub, **diferencia(g, "sin", "mezcla")})
    pd.DataFrame(ab).round(4).to_csv(R / "aporte_datos.csv", index=False)
    print(json.dumps({"metricas": len(filas), "comparaciones": len(C), "rangos": len(rr), "aporte": len(ab)}))


if __name__ == "__main__":
    main()
