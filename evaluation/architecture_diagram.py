"""Member 4: draw the system architecture diagram for the report."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)

fig, ax = plt.subplots(figsize=(11, 5.6))
ax.set_xlim(0, 110)
ax.set_ylim(0, 56)
ax.axis("off")


def box(x, y, w, h, text, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4",
                                fc=color, ec="#333", lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9)


def arrow(x1, y1, x2, y2, text="", dy=1.5):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->", lw=1.4, color="#333"))
    if text:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + dy, text, ha="center", fontsize=8)


# data pipeline
box(2, 40, 20, 10, "Spambase CSV\n4601 emails, 57 features", "#e8f1fa")
box(30, 40, 24, 10, "Remove duplicates, normalize,\nsplit 70 / 15 / 15", "#e8f1fa")
arrow(22.5, 45, 29.5, 45)

# GA side (Java)
box(2, 14, 30, 16, "Genetic Algorithm (Java toolbox)\nchromosome = 5 genes in [0, 1]\ntournament, 2-point crossover,\nuniform mutation, elitism", "#fdf0d5")
# NN side (Python)
box(52, 14, 34, 16, "Neural network (Python, from scratch)\ndecode genes to config:\nlayers, neurons, activation, lr\ntrain 150 epochs, measure val accuracy", "#e3f4e6")

arrow(32.5, 25, 51.5, 25, "EVAL genes (stdout)", dy=1.8)
arrow(51.5, 19, 32.5, 19, "fitness (stdin)", dy=-3)

arrow(42, 39.5, 69, 30.5, "train / val data", dy=2)

# final stage
box(8, 1, 28, 8, "Best chromosome after 8 generations", "#fdf0d5")
box(50, 1, 26, 8, "Final NN: 1000 epochs\non the training set", "#e3f4e6")
box(84, 1, 24, 8, "Test accuracy,\nsaved model (.npz)", "#f3e3f4")
arrow(20, 13.5, 20, 9.5)
arrow(36.5, 5, 49.5, 5)
arrow(76.5, 5, 83.5, 5)

ax.text(55, 54, "Neuro-genetic hybrid (auxiliary integration): the GA tunes the NN hyperparameters",
        ha="center", fontsize=11, fontweight="bold")
fig.savefig(OUT / "architecture.png", dpi=150, bbox_inches="tight")
print("saved", OUT / "architecture.png")
