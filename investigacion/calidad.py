"""Control de calidad: anula huecos que la fuente rellenó con líneas rectas o copiando otro año. Uso: python investigacion/calidad.py <carpeta con pkl>"""
import hashlib
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

D = Path(__file__).resolve().parent / "datos"
ORDEN = ["bahia_negra", "fuerte_olimpo", "vallemi", "concepcion", "rosario", "villeta", "asuncion", "alberdi", "pilar"]
MIN_DIAS, TOLERANCIA, MOV_VECINA = 20, 0.0101, 0.20


def rectos(s):
    """Tramos máximos de al menos MIN_DIAS en que todo valor dista de la recta entre extremos no más que el redondeo."""
    v, i, out = s.to_numpy(float), 0, []
    n = len(v)
    while i < n - MIN_DIAS:
        j, fin = i + MIN_DIAS, None
        while j < n and not np.isnan(v[i:j + 1]).any() and np.abs(v[i:j + 1] - np.linspace(v[i], v[j], j - i + 1)).max() <= TOLERANCIA:
            fin, j = j, j + 1
        if fin:
            out.append((i, fin))
            i = fin
        else:
            i += 1
    return out


def desvio(s):
    """Cuánto se aparta una serie de su propia recta: las vecinas no suelen moverse en línea recta a la vez."""
    s = s.dropna()
    return 0.0 if len(s) < 10 else float(np.abs(s.to_numpy() - np.linspace(s.iloc[0], s.iloc[-1], len(s))).max())


def duplicados(s, min_dias=60):
    """Pares de años con al menos 60 días del calendario iguales (±1 cm): uno es copia del otro o ambos son relleno."""
    por_anio = {a: x.set_axis(x.index.strftime("%m-%d")) for a, x in s.dropna().groupby(s.dropna().index.year)}
    out, anios = [], sorted(por_anio)
    for i, a in enumerate(anios):
        for b in anios[i + 1:]:
            z = (por_anio[a] - por_anio[b]).dropna().abs() <= 0.0101
            if z.sum() >= min_dias:
                out.append((a, b, z.index[z][0], z.index[z][-1], int(z.sum())))
    return out


def limpiar(d):
    filas, limpio = [], d.copy()
    for k, e in enumerate(ORDEN):
        for a, b in rectos(d[e]):
            t = slice(d.index[a], d.index[b])
            vecinas = [x for x in ORDEN[max(0, k - 2):k + 3] if x != e]
            m = max(desvio(d.loc[t, x]) for x in vecinas)
            if m >= MOV_VECINA:
                limpio.loc[d.index[a + 1]:d.index[b - 1], e] = np.nan
                filas.append({"estacion": e, "desde": d.index[a].date(), "hasta": d.index[b].date(), "dias": b - a - 1, "motivo": "recta", "desvio_vecinas_m": round(m, 2)})
        for a, b, ini, fin, _ in duplicados(d[e]):
            for anio in (a, b):
                t = slice(f"{anio}-{ini}", f"{anio}-{fin}")
                filas.append({"estacion": e, "desde": pd.Timestamp(t.start).date(), "hasta": pd.Timestamp(t.stop).date(), "dias": int(limpio.loc[t, e].notna().sum()), "motivo": f"copia {a}-{b}"})
                limpio.loc[t, e] = np.nan
    return limpio, pd.DataFrame(filas)


if __name__ == "__main__":
    base = pd.read_csv(D / "serie_congelada.csv.gz", parse_dates=["fecha"]).set_index("fecha").asfreq("D")
    for e in ("villeta", "alberdi", "pilar"):
        x = {k: v for p in pickle.load(open(Path(sys.argv[1]) / f"{e}.pkl", "rb")).values() for k, v in p.items()}
        s = pd.Series(x, dtype=float)
        s.index = pd.to_datetime(s.index)
        s = s[(s > -3) & (s < 14)].sort_index()
        base[e] = s[~s.index.duplicated()].reindex(base.index).interpolate(limit=3, limit_area="inside")
    limpio, T = limpiar(base)
    T.to_csv(D / "tramos_anulados.csv", index=False)
    limpio.round(4).to_csv(D / "serie_corregida.csv.gz", compression={"method": "gzip", "mtime": 0}, index_label="fecha", lineterminator="\n")
    (D / "SHA256.txt").write_text("".join(f"{hashlib.sha256((D / f).read_bytes()).hexdigest()}  {f}\n" for f in ("serie_congelada.csv.gz", "serie_corregida.csv.gz")))
    print(T.groupby("estacion").agg(tramos=("dias", "size"), dias=("dias", "sum")).to_string())
    print(T.sort_values("dias", ascending=False).head(25).to_string())
    print(limpio[ORDEN].agg([lambda s: s.first_valid_index().date(), lambda s: round(s.isna().mean() * 100, 1), "max", lambda s: s.idxmax().date()]).T.to_string())
    print("saltos diarios > 0,8 m:", {e: int((limpio[e].diff().abs() > .8).sum()) for e in ORDEN})
