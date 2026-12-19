
import ast
import csv
import re
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from neural_network import Network
from hybrid.data import prepare
from evaluation.metrics import all_metrics

OUT = ROOT / "evaluation" / "results"
OUT.mkdir(parents=True, exist_ok=True)

# ---------- settings ----------
DATA = ROOT / "data" / "dataset.csv"
SEEDS = [1, 2, 3, 4, 5]               # weight-initialisation seeds for the plain NN
EPOCHS, BATCH = 1000, 32              # same as the hybrid final training
HYBRID_FILES = sorted(ROOT.glob("results_hybrid_run*.txt"))

# plain NN: a reasonable hand-chosen config (no GA)
PLAIN_CONFIG = {
    "input_size": 57,
    "layers": [{"neurons": 16, "activation": "relu"},
               {"neurons": 1, "activation": "sigmoid"}],
    "learning_rate": 0.1, "loss": "binary_crossentropy",
    "epochs": EPOCHS, "batch_size": BATCH,
}


# ---------- helpers ----------
def train_and_score(config, train, val, test):
    """Train one network, return metrics on val and test plus the loss curve."""
    net = Network(config)
    t = time.time()
    history = net.train(train[0], train[1].reshape(-1, 1))
    seconds = time.time() - t
    out = {"history": history, "seconds": seconds, "net": net}
    for name, (X, y) in (("val", val), ("test", test)):
        out[name] = all_metrics(y, net.predict_classes(X))
    return out


def read_text(path):
    """Result files may be UTF-16 (PowerShell). Try both."""
    raw = Path(path).read_bytes()
    for enc in ("utf-16", "utf-8"):
        try:
            text = raw.decode(enc)
            if "Best config" in text:
                return text
        except UnicodeError:
            pass
    raise ValueError(f"cannot read {path}")


def parse_hybrid_file(path):
    """Get the GA config, validation accuracy, test accuracy and history."""
    text = read_text(path)
    config = ast.literal_eval(re.search(r"Best config found by GA: (\{.*\})", text).group(1))
    val = float(re.search(r"GA best validation accuracy: ([\d.]+)", text).group(1))
    test = float(re.search(r"Test accuracy: ([\d.]+)", text).group(1))
    history = ast.literal_eval(re.search(r"GA progress.*?: (\[.*\])", text).group(1))
    return config, val, test, history


def describe(config):
    hidden = [str(l["neurons"]) for l in config["layers"][:-1]]
    act = config["layers"][0]["activation"]
    return f"{'-'.join(hidden)} {act}, lr={config['learning_rate']:.3f}"


def mean_std(values):
    return float(np.mean(values)), float(np.std(values))


def save_csv(name, header, rows):
    with open(OUT / name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


# ---------- experiments ----------
def main():
    train, val, test = prepare(str(DATA))
    print(f"Spambase: train={len(train[0])}, val={len(val[0])}, test={len(test[0])}, "
          f"features={train[0].shape[1]}")

    # 1) plain NN, several seeds
    print("\n=== Plain NN (no GA), several seeds ===")
    plain = []
    for seed in SEEDS:
        r = train_and_score({**PLAIN_CONFIG, "seed": seed}, train, val, test)
        plain.append(r)
        print(f"seed {seed}: val={r['val']['accuracy']:.4f} test={r['test']['accuracy']:.4f} "
              f"f1={r['test']['f1']:.4f} ({r['seconds']:.1f}s)")

    # 2) hybrid: retrain the GA's best config of every saved run, check it reproduces
    print("\n=== Neuro-genetic hybrid (best config of each GA run) ===")
    hybrid, histories = [], []
    for i, path in enumerate(HYBRID_FILES, 1):
        config, ga_val, ga_test, history = parse_hybrid_file(path)
        r = train_and_score(config, train, val, test)
        r["config"], r["ga_val"], r["ga_test"] = config, ga_val, ga_test
        hybrid.append(r)
        histories.append(history)
        same = abs(r["test"]["accuracy"] - ga_test) < 1e-3
        print(f"run {i}: {describe(config)}  test={r['test']['accuracy']:.4f} "
              f"(file says {ga_test:.4f}, reproduced={same})")

    # ---------- tables ----------
    keys = ["accuracy", "precision", "recall", "f1"]
    rows = []
    for i, r in enumerate(plain, 1):
        rows.append(["Plain NN", f"seed {SEEDS[i-1]}", describe(PLAIN_CONFIG)]
                    + [round(r["test"][k], 4) for k in keys])
    for i, r in enumerate(hybrid, 1):
        rows.append(["Hybrid NN+GA", f"run {i}", describe(r["config"])]
                    + [round(r["test"][k], 4) for k in keys])
    save_csv("test_metrics_per_run.csv", ["system", "run", "config"] + keys, rows)

    summary = []
    for name, runs in (("Plain NN", plain), ("Hybrid NN+GA", hybrid)):
        row = [name, len(runs)]
        for k in keys:
            m, s = mean_std([r["test"][k] for r in runs])
            row.append(f"{m:.4f} +- {s:.4f}")
        summary.append(row)
    save_csv("test_metrics_summary.csv", ["system", "runs"] + keys, summary)

    print("\n=== Test summary (mean +- std) ===")
    print(f"{'system':<14}{'runs':>5}  " + "  ".join(f"{k:<16}" for k in keys))
    for row in summary:
        print(f"{row[0]:<14}{row[1]:>5}  " + "  ".join(f"{v:<16}" for v in row[2:]))

    # ---------- plots ----------
    # a) accuracy comparison
    fig, ax = plt.subplots(figsize=(7, 4))
    p_acc = [r["test"]["accuracy"] for r in plain]
    h_acc = [r["test"]["accuracy"] for r in hybrid]
    ax.scatter([0] * len(p_acc), p_acc, label="runs", color="tab:blue")
    ax.scatter([1] * len(h_acc), h_acc, color="tab:blue")
    means = [np.mean(p_acc), np.mean(h_acc)]
    ax.bar([0, 1], means, alpha=0.3, color=["tab:gray", "tab:green"], label="mean")
    ax.set_xticks([0, 1], ["Plain NN", "Hybrid NN+GA"])
    ax.set_ylim(min(p_acc + h_acc) - 0.02, max(p_acc + h_acc) + 0.02)
    ax.set_ylabel("Test accuracy")
    ax.set_title("Plain NN vs hybrid on Spambase (test set)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "accuracy_comparison.png", dpi=150)
    plt.close(fig)

    # b) GA convergence
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, h in enumerate(histories, 1):
        ax.plot(range(len(h)), h, marker="o", label=f"run {i}")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Best validation accuracy")
    ax.set_title("GA convergence")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "ga_convergence.png", dpi=150)
    plt.close(fig)

    # c) training loss: first plain run vs each hybrid run
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(plain[0]["history"], label="plain NN (seed 1)", color="black")
    for i, r in enumerate(hybrid, 1):
        ax.plot(r["history"], label=f"hybrid run {i}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training loss (binary cross-entropy)")
    ax.set_yscale("log")
    ax.set_title("Training loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "training_loss.png", dpi=150)
    plt.close(fig)

    # d) confusion matrices: first plain run and the best hybrid run (by test acc)
    best = max(hybrid, key=lambda r: r["test"]["accuracy"])
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
    for ax, title, r in ((axes[0], "Plain NN (seed 1)", plain[0]),
                         (axes[1], "Best hybrid run", best)):
        m = r["test"]
        grid = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        ax.imshow(grid, cmap="Blues")
        for (i, j), v in np.ndenumerate(grid):
            ax.text(j, i, v, ha="center", va="center", fontsize=14)
        ax.set_xticks([0, 1], ["not spam", "spam"])
        ax.set_yticks([0, 1], ["not spam", "spam"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(OUT / "confusion_matrices.png", dpi=150)
    plt.close(fig)

    print(f"\nSaved tables and plots in {OUT}")


if __name__ == "__main__":
    main()
