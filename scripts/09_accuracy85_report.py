"""Tables and confusion matrices of the accuracy >= 85% review (reads outputs/acc85_review only).

    python scripts/09_accuracy85_report.py      # after 08_accuracy85_review.py select / cv / test
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from readmission_fairness import config as C  # noqa: E402

OUT = C.OUTPUT_DIR / "acc85_review"
NAMES = {"baseline": "Baseline", "random_oversampling": "Random Oversampling",
         "random_undersampling": "Random Undersampling", "hybrid_resampling": "Hybrid Resampling",
         "weighted_loss": "Weighted Loss", "group_threshold": "Group Threshold Adjustment",
         "threshold_optimizer": "Fairlearn ThresholdOptimizer"}
STUDY = {"current": "current rule (recall ≥ 30% guard)", "strict": "accuracy ≥ 85.0% on validation",
         "margin": "accuracy ≥ 85.5% on validation (safety margin)"}
YES = {True: "✔", False: "✘"}


def figure(d, study):
    fig, ax = plt.subplots(2, 7, figsize=(21, 7.4))
    for i, split in enumerate(("validation", "test")):
        for j, a in enumerate(NAMES):
            r, x = d[(d.study == study) & (d.split == split) & (d.approach == a)].iloc[0], ax[i, j]
            m = np.array([[r.TN, r.FP], [r.FN, r.TP]])
            share = m / m.sum(1, keepdims=True)
            x.imshow(share, cmap="Blues", vmin=0, vmax=1.15)
            for p in range(2):
                for q in range(2):
                    x.text(q, p, f"{['TN', 'FP', 'FN', 'TP'][2 * p + q]}\n{m[p, q]:,}\n({share[p, q]:.1%})",
                           ha="center", va="center", fontsize=10,
                           color="white" if share[p, q] > .6 else "#12323A")
            x.set_xticks([0, 1], ["Not flagged", "Flagged"])
            x.set_yticks([0, 1], ["Not\nreadmitted", "Readmitted"] if j == 0 else ["", ""])
            x.set_title(f"{NAMES[a]}{' (best)' if r.final else ''}\n{split}: acc {r.accuracy:.1%}, "
                        f"recall {r.recall_TPR:.1%}\nworst EO {r.worst_EO:.3f}", fontsize=10,
                        fontweight="bold" if r.final else "normal")
    fig.suptitle(f"Confusion matrices: {STUDY[study]}. Percentages are per actual class.", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT / "figures" / f"confusion_matrices_{study}.png", dpi=110)
    plt.close(fig)


def pc(v):
    return "–" if pd.isna(v) else f"{v:.1%}"


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                     + ["| " + " | ".join(map(str, r)) + " |" for r in rows]) + "\n"


def thr(t):
    return str(t).replace('"', "").strip("{}") if str(t).startswith("{") else t


def metric_cells(r, eo="worst_EO"):
    return [pc(r.accuracy), pc(r.recall_TPR), pc(r.precision), f"{r.f1:.3f}", f"{r.balanced_accuracy:.3f}",
            f"{r[eo]:.3f}", f"{r.EO_age_group:.3f}", f"{r.EO_race:.3f}", f"{r.EO_gender:.3f}"]


METRICS = ["Accuracy", "Recall", "Precision", "F1", "Bal. Acc.", "EO גרוע", "EO גיל", "EO מוצא", "EO מגדר"]


def main():
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(OUT / "tables" / "confusion_and_metrics.csv")
    mit = pd.read_csv(OUT / "tables" / "mitigation_validation.csv")
    cur = pd.read_csv(C.TABLE_DIR / "mitigation_validation_overall.csv")
    md = ["# נספח: מטריצות בלבול והשוואת פרמטרים\n",
          "> נוצר מקובצי התוצאות על ידי `scripts/09_accuracy85_report.py`. אב-טיפוס לימודי, לא אומת קלינית.\n",
          "## 1. מטריצות בלבול\n"]
    for st in STUDY:
        figure(d, st)
        md.append(f"### {STUDY[st]}\n\n![{st}](figures/confusion_matrices_{st}.png)\n")
        for split in ("validation", "test"):
            q = d[(d.study == st) & (d.split == split)]
            md.append(f"**{split.capitalize()}**\n\n" + table(
                ["שיטה", "תצורה", "סף", "TP", "TN", "FP", "FN"] + METRICS,
                [[("**" + NAMES[r.approach] + " (סופי)**") if r.final else NAMES[r.approach], f"`{r.candidate}`",
                  thr(r.threshold), *(f"{r[k]:,}" for k in ("TP", "TN", "FP", "FN")), *metric_cells(r)]
                 for _, r in q.iterrows()]))
    md.append("## 2. פרמטרים שנבדקו בכל שיטה (Validation)\n\n"
              "עמודות הדרישות: Accuracy ≥ 85% · Recall ≥ 30% · Balanced Accuracy ≥ 0.55 · EO ≤ 0.10. "
              "✅ = נבחרה בשיטה לפי אותו כלל.\n")
    for a in NAMES:
        rows = []
        for _, r in cur[cur.approach == a].iterrows():
            req = [r.accuracy >= .85, r.recall_TPR >= .30, r.balanced_accuracy >= .55, r.worst_EO_stable <= .10]
            rows.append(["נוכחי", f"`{r.candidate}`", thr(r.threshold), *metric_cells(r, "worst_EO_stable"),
                         " ".join(YES[bool(x)] for x in req), "✅" if r.selected_in_approach else ""])
        for fl, lab in (("strict", "≥85.0%"), ("margin", "≥85.5%")):
            for _, r in mit[(mit.approach == a) & (mit.floor == fl)].iterrows():
                if a == "threshold_optimizer":
                    continue                       # no threshold to move: same rows as "current"
                req = [r.meets_accuracy_85, r.meets_recall_30, r.meets_balanced_55, r.meets_EO_10]
                rows.append([lab, f"`{r.candidate}`", thr(r.threshold), *metric_cells(r),
                             " ".join(YES[bool(x)] for x in req), "✅" if r.selected_in_approach else ""])
        md.append(f"### {NAMES[a]}\n\n" + table(["כלל", "פרמטרים", "סף"] + METRICS + ["דרישות", "נבחרה"], rows))
    (OUT / "APPENDIX_tables.md").write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    main()
