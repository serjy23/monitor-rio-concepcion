"""Figuras del artículo a partir de resultados/."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

AQUI = Path(__file__).resolve().parent
M = pd.read_csv(AQUI / "resultados" / "extremas_metricas.csv")
M = M[M["subconjunto"] == "alto_sube"].set_index(["h", "metodo"])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": "#222", "axes.labelcolor": "#444"})
fig, ejes = plt.subplots(1, 3, figsize=(9.5, 4), constrained_layout=True)
for ax, h in zip(ejes, (3, 7, 15)):
    vals = {k: (M.loc[(h, k), "control"], M.loc[(h, k), "nunca"]) for k in ("lineal", "mezcla")}
    alto = max(max(v) for v in vals.values())
    for k, color, marca, nombre in (("lineal", "#2a78d6", "o", "Lineal"), ("mezcla", "#eb6834", "s", "Mezcla (ML)")):
        v, otro = vals[k], vals["mezcla" if k == "lineal" else "lineal"]
        ax.plot([0, 1], v, color=color, lw=2, marker=marca, ms=8, mec="white", mew=1.5, label=nombre)
        for x in (0, 1):
            ax.annotate(f"{v[x]:.1f}".replace(".", ","), (x, v[x]), xytext=(-10 if x == 0 else 10, 5 if v[x] >= otro[x] else -5),
                        textcoords="offset points", ha="right" if x == 0 else "left", va="center")
    ax.set(xlim=(-.45, 1.45), ylim=(0, alto * 1.2), xticks=[0, 1], title=f"A {h} días")
    ax.set_xticklabels(["Conoce otras\ncrecidas", "Nunca vio\nuna crecida"])
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#bbb")
    ax.tick_params(colors="#444", length=0)
    ax.grid(axis="y", color="#eee")
    ax.set_axisbelow(True)
ejes[0].set_ylabel("Error absoluto medio (cm)")
ejes[0].legend(frameon=False, loc="lower center")
fig.savefig(AQUI / "figuras" / "fig1_crecidas_nunca_vistas.png", dpi=200)
