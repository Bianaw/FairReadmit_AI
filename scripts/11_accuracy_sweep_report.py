"""Pareto figure and appendix tables of the accuracy sweep (reads outputs/acc_sweep only; the
per-age table re-applies the saved winners to the validation split; test is never read)."""
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

_s = importlib.util.spec_from_file_location("sweep", Path(__file__).with_name("10_accuracy_sweep.py"))
W = importlib.util.module_from_spec(_s)
_s.loader.exec_module(W)
T, INK, INK2 = W.OUT / "tables", "#191919", "#666666"
METHOD = {"none": "ללא טיפול (סף אחד)", "random_oversampling": "Random Oversampling",
          "random_undersampling": "Random Undersampling", "hybrid_resampling": "Hybrid Resampling",
          "weighted_loss": "Weighted Loss", "group_threshold": "Group Threshold (גיל)",
          "threshold_optimizer": "Fairlearn ThresholdOptimizer"}
CAPS = [(1.0, "No EO limit", "#257de0", "o"), (0.10, "EO ≤ 0.10", "#f47230", "s"), (0.05, "EO ≤ 0.05", "#00b894", "^")]


def figure(win):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    for ax, (name, title, pool) in zip(axes, (
            ("pareto_tested", "Experiments already run", "tested"),
            ("pareto_extended", "Plus age thresholds on the other saved models", "extended"))):
        p = pd.read_csv(T / f"{name}.csv")
        grid = np.arange(0.80 if pool == "tested" else 0.85, 0.8801, 0.0025)
        for cap, lab, col, mk in CAPS:
            y = np.array([p[(p.accuracy >= g - 1e-9) & (p.worst_EO <= cap + 1e-9)].recall_TPR.max() for g in grid])
            ax.plot(grid, y, color=col, lw=2, label=lab, zorder=3)
            on = np.isclose((grid * 200) % 1, 0, atol=1e-6) | np.isclose((grid * 200) % 1, 1, atol=1e-6)
            ax.plot(grid[on], y[on], mk, color=col, ms=7, mec="white", mew=1.5, zorder=4)
        ax.axvline(0.85, color=INK2, lw=1, ls="--")
        ax.text(0.8495, 0.02, "Lecturer: 85%", rotation=90, ha="right", va="bottom", color=INK2, fontsize=9)
        ax.axhline(0.30, color=INK2, lw=1, ls=":")
        ax.text(0.8895, 0.303, "Original recall goal: 30%", color=INK2, fontsize=9, ha="right")
        ax.plot([0.8861], [0], "X", color=INK, ms=10, mec="white", zorder=5, clip_on=False)
        ax.annotate("Dummy", (0.8861, 0), (-10, 9), textcoords="offset points", ha="right", color=INK, fontsize=9)
        r = win[(win.target == 0.855) & (win.search_pool == pool)].iloc[0]
        ax.plot(r.accuracy, r.recall_TPR, "o", ms=15, mfc="none", mec=INK, mew=1.8, zorder=6)
        ax.annotate(f"Rule at 85.5%\nrecall {r.recall_TPR:.1%}, EO {r.worst_EO:.3f}", (r.accuracy, r.recall_TPR),
                    (-28, -52), textcoords="offset points", ha="right", color=INK, fontsize=9,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=.8))
        if pool == "tested":
            ax.plot(0.8050, 0.3177, "D", ms=9, color=INK, mec="white", zorder=6)
            ax.annotate("Active model", (0.8050, 0.3177), (14, 34), textcoords="offset points", color=INK, fontsize=9,
                        arrowprops=dict(arrowstyle="-", color=INK2, lw=.8))
        ax.set(title=title, xlabel="Accuracy (at least)", xlim=(0.798, 0.89), ylim=(0, 0.36))
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(color="#e6e6e6", lw=.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, loc="lower left", title="Pareto front: best recall")
    axes[0].set_ylabel("Recall")
    fig.suptitle("Accuracy, recall and fairness trade-off (validation; balanced accuracy ≥ 0.55)", fontsize=13)
    fig.tight_layout()
    (W.OUT / "figures").mkdir(exist_ok=True)
    fig.savefig(W.OUT / "figures" / "pareto_accuracy_recall_EO.png", dpi=120)


def md(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                     + ["| " + " | ".join(map(str, r)) + " |" for r in rows]) + "\n"


HEAD = ["מודל", "שיטה", "תצורה", "ספים", "Accuracy", "Recall", "Precision", "F1", "Bal. Acc.", "EO גיל", "EO מוצא",
        "EO מגדר", "TP", "TN", "FP", "FN", "Acc", "Bal", "EO", "עומד בכלל", "Recall ≥ 30%"]


def cells(r):
    y = {True: "✔", False: "✘"}
    pc = lambda v: "–" if pd.isna(v) else f"{v:.1%}"  # noqa: E731
    return [f"`{r.model}`", METHOD[r.method], f"`{r.configuration}`", str(r.threshold).replace('"', "").strip("{}"),
            f"{r.accuracy:.2%}", pc(r.recall_TPR), pc(r.precision), f"{r.f1:.3f}", f"{r.balanced_accuracy:.3f}",
            f"{r.EO_age_group:.3f}", f"{r.EO_race:.3f}", f"{r.EO_gender:.3f}",
            *(f"{int(r[k]):,}" for k in ("TP", "TN", "FP", "FN")),
            *(y[bool(r[k])] for k in ("ok_accuracy", "ok_balanced", "ok_EO", "meets_updated_rule", "ok_recall_30"))]


def main():
    d, win = pd.read_csv(T / "all_candidates.csv"), pd.read_csv(T / "winners.csv")
    figure(win)
    out = ["# נספח: כל יעדי ה-Accuracy (Validation בלבד)\n",
           "> נוצר על ידי `scripts/11_accuracy_sweep_report.py`. לכל שיטה מוצגת התצורה הטובה ביותר לפי הכלל. "
           "כשאף תצורה לא עומדת בכלל, מוצגת זו עם ה-Recall הגבוה ביותר, והדרישה שנכשלה מסומנת ב-✘. "
           "כל התצורות: `tables/all_candidates.csv`.\n"]
    for f in W.FLOORS:
        q = d[d.target == f].sort_values(["meets_updated_rule", "ok_accuracy", "recall_TPR"], ascending=False)
        rows = [cells(q[(q.pool == "tested") & (q.method == m)].iloc[0]) for m in METHOD]
        ext = q[(q.pool == "extended")].head(3)
        out.append(f"## יעד {f:.1%}\n\n### ניסויים שכבר נבדקו\n\n{md(HEAD, rows)}\n### הרחבה: ספי גיל על מודלים שמורים "
                   f"אחרים (3 המובילים)\n\n{md(HEAD, [cells(r) for _, r in ext.iterrows()])}")
    (W.OUT / "APPENDIX_tables.md").write_text("\n".join(out), encoding="utf-8")

    val, y = W.load_val()
    sc = {c[1:4]: c[4] for c in W.candidates(val)}
    age, rows = val["age_group"].astype(str).to_numpy(), []
    lgb, gt = "lightgbm_tuned_without_base", ("group_threshold", "one threshold per age group")
    show = [("active", lgb, *gt, '{"<30": 0.6, "30-60": 0.6, "60+": 0.59}'),
            ("one threshold 0.665", lgb, "none", "one threshold", "0.665")]
    show += [(f"{r.search_pool} {r.target:.1%}", r.model, r.method, r.configuration, r.threshold)
             for r in win.dropna(subset=["model"]).itertuples()]
    for lab, mo, me, co, t in show:
        p = W.R.apply(json.loads(t), sc[mo, me, co], val)
        for g in W.AGES:
            m = age == g
            rows.append({"option": lab, "model": mo, "threshold": t, "age_group": g,
                         "positives": int(y[m].sum()), "TP": int((p[m] & y[m]).sum()),
                         "recall": p[m & (y == 1)].mean(), "FPR": p[m & (y == 0)].mean()})
    a = pd.DataFrame(rows)
    a.to_csv(T / "winners_by_age_group.csv", index=False)
    print(a.pivot_table(index="option", columns="age_group", values=["TP", "recall", "FPR"], sort=False).round(3).to_string())


if __name__ == "__main__":
    main()
