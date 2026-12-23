"""Fig. 3: mean net energy vs mean mutation score on S1, with the Pareto front. Reads numbers.json given as argv[1]."""
import json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

N = json.load(open(sys.argv[1]))["gen"]
out = sys.argv[2] if len(sys.argv) > 2 else "fig1_energy_quality.png"
base = {"Pynguin": "Pynguin", "LLM-32B": "LLM-32B", "CF": "CF", "MF": "MF"}
eco = {"EcoTG-k0": "EcoTG-base", "EcoTG-k1": "EcoTG-1R", "EcoTG-stopfail": "SF", "EcoTG-lam2": "λ2",
       "EcoTG-lam1": "λ1", "EcoTG-lam0.5": "λ0.5", "EcoTG-k2": "2R", "EcoTG-k3": "3R"}
# label offsets in points (dx, dy) and alignment
off = {"Pynguin": (10, -12, "left"), "LLM-32B": (12, -20, "left"), "CF": (0, -26, "center"), "MF": (12, -14, "left"),
       "EcoTG-base": (-14, 18, "right"), "EcoTG-1R": (-22, 22, "right"), "SF": (-12, 26, "center"),
       "λ2": (-10, -28, "center"), "λ1": (8, -28, "center"), "λ0.5": (26, -28, "center"),
       "2R": (-6, 26, "center"), "3R": (0, 18, "center")}
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
                     "font.size": 11})
fig, ax = plt.subplots(figsize=(5.1, 3.85), dpi=200)
pts = {}
for k, lab in {**base, **eco}.items():
    pts[lab] = (N[k]["net_wh"], N[k]["mut_score"])
# Pareto front: lower energy and higher score
order = sorted(pts.items(), key=lambda kv: (kv[1][0], -kv[1][1]))
front, best = [], -1
for lab, (x, y) in order:
    if y > best:
        front.append((x, y)); best = y
ax.plot(*zip(*front), ls="--", color="#999999", lw=1.1, zorder=1, label="Pareto front")
first_b = first_e = True
for lab, (x, y) in pts.items():
    isb = lab in base.values()
    kw = dict(marker="s" if isb else "o", color="#b5533c" if isb else "#234e7a", zorder=3,
              s=42 if lab != "EcoTG-1R" else 80, edgecolors="black" if lab == "EcoTG-1R" else "none", linewidths=1)
    if isb and first_b:
        kw["label"] = "Baselines"; first_b = False
    if not isb and first_e:
        kw["label"] = "EcoTG configurations"; first_e = False
    ax.scatter(x, y, **kw)
    dx, dy, ha = off[lab]
    ax.annotate(lab, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=9,
                fontweight="bold" if lab == "EcoTG-1R" else "normal",
                arrowprops=dict(arrowstyle="-", color="#555555", lw=0.6, shrinkA=0, shrinkB=3))
ax.set_xlabel("Mean net energy per function (Wh)")
ax.set_ylabel("Mean mutation score (%)")
ax.grid(alpha=0.25, lw=0.6)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set_xlim(-0.5, max(p[0] for p in pts.values()) + 1.2)
ax.set_ylim(min(p[1] for p in pts.values()) - 4, max(p[1] for p in pts.values()) + 5)
ax.legend(loc="lower right", fontsize=8.5, frameon=False)
fig.tight_layout()
fig.savefig(out)
print("front:", front)
