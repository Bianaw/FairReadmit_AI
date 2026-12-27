"""Figures of the stage-B model search (written to outputs/stage_F/figures). Same style as plots.py."""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from . import config as C
from .plots import BLUE, NEUTRAL, ORANGE, TEXT, TEXT2  # importing plots sets rcParams

def _save(fig, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / name)
    plt.close(fig)


def model_auc(vt: pd.DataFrame, base_rate: float, folder):
    d = vt[vt["group"].isin(["stage B", "tuned"])].copy()
    d["label"] = d["algorithm"] + " · " + d["group"].where(d["group"] == "stage B", "tuned") + \
        " · " + d["features"].map({"stage B": "base feats", "stage B + engineered": "+FE"})
    d = d.sort_values("pr_auc")
    labels = list(dict.fromkeys(d["label"]))
    y = {l: i for i, l in enumerate(labels)}
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.32 * len(labels) + 1.6), sharey=True)
    for ax, metric, ref, title in ((axes[0], "pr_auc", base_rate, "PR-AUC (validation)"),
                                   (axes[1], "roc_auc", 0.5, "ROC-AUC (validation)")):
        for prot, col, mk in (("without", BLUE, "o"), ("with", ORANGE, "s")):
            s = d[d["protected"] == prot]
            ax.scatter(s[metric], [y[l] for l in s["label"]], color=col, marker=mk, s=34,
                       label=f"{prot} protected attributes", zorder=3,
                       edgecolor="white", linewidth=1)
        ax.axvline(ref, color=TEXT2, lw=1, ls="--")
        ax.text(ref, len(labels) - 0.4, " dummy", color=TEXT2, fontsize=8, va="bottom")
        ax.set_title(title)
    axes[0].set_yticks(range(len(labels)), labels, fontsize=8)
    axes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle("Threshold-free ranking quality of every model (validation)", x=0.01,
                 ha="left", fontweight="bold")
    _save(fig, folder, "F1_model_auc_validation.png")


def acc_recall(curves: dict, vt: pd.DataFrame, base_rate: float, folder):
    """Accuracy vs recall of the best tuned model of every algorithm (no
    protected inputs), with the accuracy target and the quality guard."""
    fig, ax = plt.subplots(figsize=(8, 5.2))
    best = (vt[(vt["group"] == "tuned") & (vt["protected"] == "without")]
            .sort_values("pr_auc", ascending=False).groupby("algo").head(1)["model"])
    first = True
    for m in best:
        c = curves[m]
        ax.plot(c["recall"], c["accuracy"], color=NEUTRAL, lw=1.2,
                label="best tuned model of each algorithm" if first else None)
        first = False
    c = curves["xgboost_stageB_without"]
    ax.plot(c["recall"], c["accuracy"], color=ORANGE, lw=2, label="Stage-B XGBoost (reference)")
    ax.scatter([0], [1 - base_rate], color=TEXT, s=40, zorder=4)
    ax.annotate(f"Dummy: predict nobody\naccuracy {1 - base_rate:.1%}, recall 0",
                (0, 1 - base_rate), (0.08, 0.93), fontsize=8, color=TEXT,
                arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.8))
    ax.axhline(C.V3_ACCURACY_TARGET, color=BLUE, lw=1.1, ls="--")
    ax.text(1.0, C.V3_ACCURACY_TARGET, f"accuracy target {C.V3_ACCURACY_TARGET:.0%}", color=BLUE,
            fontsize=8, ha="right", va="bottom")
    ax.axvline(C.V3_MIN_RECALL, color=TEXT2, lw=0.9, ls=":")
    ax.text(C.V3_MIN_RECALL + 0.005, 0.12, f"quality guard: recall {C.V3_MIN_RECALL:.0%}",
            color=TEXT2, fontsize=8, rotation=90)
    ax.set_xlabel("Recall (share of readmitted patients flagged)")
    ax.set_ylabel("Accuracy")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0.1, 1.0)
    ax.set_title("Accuracy vs recall over all thresholds (validation)")
    ax.legend(loc="lower left", fontsize=8)
    _save(fig, folder, "F2_accuracy_vs_recall_validation.png")


def make_all(vt, curves, base_rate, folder):
    model_auc(vt, base_rate, folder)
    acc_recall(curves, vt, base_rate, folder)
