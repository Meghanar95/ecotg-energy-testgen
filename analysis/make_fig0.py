"""Fig. 1: EcoTG workflow for one target function."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"]})
fig, ax = plt.subplots(figsize=(4.6, 5.1), dpi=200)
ax.set_xlim(0, 100); ax.set_ylim(3, 114); ax.axis("off")
GREY, GREEN, BLUE, PEACH = "#f2f2f2", "#e6efe2", "#dde8f3", "#f6e3da"


def box(x, y, w, h, text, fc=GREY, bold=False, fs=8.2):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.4,rounding_size=1.6",
                                fc=fc, ec="#333333", lw=0.9))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal",
            linespacing=1.25)


def arrow(x1, y1, x2, y2, label=None, lx=0, ly=0):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color="#333333", lw=0.9, mutation_scale=9))
    if label:
        ax.text((x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly, label, fontsize=7.6, style="italic", ha="center", va="center")


box(50, 109, 46, 7, "Target function and its module", bold=True)
box(25, 95, 40, 9, "Tier 0a: Pynguin search\n(CPU, up to 60 s)", GREEN)
box(75, 95, 42, 9, "Tier 0b: LLM-written suite\n(32B model, up to 2 repair calls)", BLUE)
arrow(42, 105.2, 30, 99.8); arrow(58, 105.2, 70, 99.8)
box(50, 81, 50, 7, "Combined base suite (EcoTG-base)", bold=True)
arrow(25, 90.2, 40, 85); arrow(75, 90.2, 60, 85)
box(50, 67, 76, 9, "Residual analysis: uncovered lines and branches,\nsurviving internal mutants (up to 20 in the function)")
arrow(50, 77.2, 50, 71.8)
box(38, 51, 60, 9, "Residual round: the prompt lists only the gaps\n(up to 10 surviving mutants), 1 repair call", BLUE)
box(86, 51, 20, 9, "Done\n(no LLM call)", PEACH)
arrow(38, 62.2, 38, 55.8, "gaps left", lx=8)
arrow(76, 62.2, 86, 55.8, "nothing left", lx=7, ly=1.5)
box(38, 35, 60, 9, "Keep the file only if it kills more\ninternal mutants or raises coverage")
arrow(38, 46.2, 38, 39.8)
box(86, 35, 22, 13, "Nothing kept:\nfresh-suite prompt\nwith pytest errors\n(once; never resent)", BLUE, fs=7.6)
arrow(68.5, 35, 74.5, 35)
box(38, 18, 60, 9, "Stopping rule: 1 round (default), 2R, 3R,\nSF, or continue while kills per Wh ≥ λ")
arrow(38, 30.2, 38, 22.8); arrow(84, 28.2, 68.5, 20.5)
ax.plot([7.5, 3, 3, 7.5], [18, 18, 51, 51], color="#333333", lw=0.9)
ax.annotate("", xy=(7.6, 51), xytext=(3, 51), arrowprops=dict(arrowstyle="-|>", color="#333333", lw=0.9, mutation_scale=9))
ax.text(1.2, 34.5, "next round", rotation=90, fontsize=7.6, style="italic", ha="center", va="center")
ax.text(50, 7.5, "Every step is metered: net GPU energy (NVML) and net CPU energy (LibreHardwareMonitor)",
        ha="center", va="center", fontsize=7.4)
fig.subplots_adjust(0.01, 0.01, 0.99, 0.99)
fig.savefig("fig0_workflow.png")
