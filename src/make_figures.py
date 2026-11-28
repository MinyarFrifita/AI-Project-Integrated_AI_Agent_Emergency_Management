"""Figures du rapport B3 -> reports/figures/*.png   (python -m src.make_figures)"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.m2_config import FIGURES_DIR, LABELS, REPORTS_DIR


def _cm(ax, cm, title):
    cm = np.array(cm); norm = cm / cm.sum(1, keepdims=True)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(4), LABELS, rotation=30); ax.set_yticks(range(4), LABELS)
    ax.set_xlabel("Prédit"); ax.set_ylabel("Réel"); ax.set_title(title)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black")


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    ml = json.loads((REPORTS_DIR / "ml_metrics.json").read_text())
    dl = json.loads((REPORTS_DIR / "dl_metrics.json").read_text())

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    _cm(ax[0], ml["models"][ml["selected_model"]]["confusion_matrix"], f"ML - {ml['selected_model']}")
    _cm(ax[1], dl["models"][dl["selected_model"].lower()]["confusion_matrix"], f"DL - {dl['selected_model']}")
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "confusion_matrices.png", dpi=130); plt.close(fig)

    names = list(ml["models"]) + [f"DL {k.upper()}" for k in dl["models"]] + ["Snapshot t5\n(LogReg)", "15 valeurs\n(LogReg)"]
    f1 = [m["macro_f1"] for m in ml["models"].values()] + [m["macro_f1"] for m in dl["models"].values()] + \
         [dl["ablation"]["snapshot_t5_logreg"]["macro_f1"], dl["ablation"]["flatten_15_values_logreg"]["macro_f1"]]
    fig, ax = plt.subplots(figsize=(10, 4))
    colors = ["#2c7fb8"] * 3 + ["#d95f0e"] * 2 + ["#999999"] * 2
    ax.bar(names, f1, color=colors); ax.set_ylabel("Macro-F1 (test)"); ax.set_ylim(0, 1)
    ax.set_title("ML (jeu tabulaire)  |  DL (séquences)  |  baselines sur les séquences")
    for i, v in enumerate(f1):
        ax.text(i, v + 0.01, f"{v:.2f}", ha="center")
    plt.xticks(fontsize=8); fig.tight_layout(); fig.savefig(FIGURES_DIR / "model_comparison.png", dpi=130); plt.close(fig)

    h = dl["history"]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot([e["train_loss"] for e in h], label="loss train"); ax.plot([e["val_loss"] for e in h], label="loss validation")
    ax.set_xlabel("Époque"); ax.set_ylabel("Cross-entropy pondérée"); ax.legend(); ax.set_title(f"Courbe d'apprentissage - {dl['selected_model']}")
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "dl_learning_curve.png", dpi=130); plt.close(fig)

    mi = ml["mutual_information"]
    fig, ax = plt.subplots(figsize=(7, 4))
    items = sorted(mi.items(), key=lambda kv: kv[1])
    ax.barh([k for k, _ in items], [v for _, v in items], color="#2c7fb8"); ax.set_xlabel("Information mutuelle")
    ax.set_title("Sélection de variables (ML)"); fig.tight_layout()
    fig.savefig(FIGURES_DIR / "ml_feature_mi.png", dpi=130); plt.close(fig)
    print("Figures ->", FIGURES_DIR)


if __name__ == "__main__":
    main()
