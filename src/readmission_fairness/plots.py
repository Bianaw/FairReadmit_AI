"""Matplotlib figures for EDA and model audits (PNG, report/slide ready)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import config as C  # noqa: E402

# Validated categorical palette (fixed order, never cycled) + text/grid inks.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#b3b3b3"

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 160, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.edgecolor": NEUTRAL, "axes.labelcolor": TEXT2, "text.color": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False,
})

ATTR_TITLES = {"race": "Race", "age_group": "Age group", "age": "Age (10-year band)",
               "gender": "Gender"}


def _save(fig, name: str):
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = C.FIG_DIR / name
    fig.savefig(path)
    plt.close(fig)
    return path


def _order(attr, index):
    order = [g for g in C.GROUP_ORDER.get(attr, []) if g in index]
    return order + [g for g in index if g not in order]


def class_balance(df: pd.DataFrame):
    """Original 3-class label and the binary target used for modelling."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    three = df["readmitted"].value_counts().reindex(["NO", ">30", "<30"])
    labels3 = ["Not readmitted", "Readmitted >30 days", "Readmitted <30 days"]
    axes[0].barh(labels3[::-1], three.values[::-1],
                 color=[ORANGE, NEUTRAL, NEUTRAL], height=0.6)
    axes[0].set_title("Original label (3 classes)")
    two = df[C.TARGET].value_counts().reindex([0, 1])
    labels2 = ["Rest (0)", "<30 days (1)"]
    axes[1].barh(labels2[::-1], two.values[::-1], color=[ORANGE, BLUE], height=0.6)
    axes[1].set_title(f"Target: {C.TARGET}")
    for ax, vals in ((axes[0], three.values[::-1]), (axes[1], two.values[::-1])):
        total = vals.sum()
        for i, v in enumerate(vals):
            ax.text(v, i, f"  {v:,} ({v / total:.1%})", va="center", color=TEXT)
        ax.set_xlim(0, vals.max() * 1.45)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Encounters")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
            lambda v, _: f"{v / 1000:.0f}k"))
    rate = two.loc[1] / two.sum()
    fig.suptitle(f"Class imbalance: {rate:.1%} of encounters are 30-day readmissions",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return _save(fig, "01_class_balance.png")


def representation(rep: dict[str, pd.DataFrame]):
    """Share of the dataset held by each protected group."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6),
                             gridspec_kw={"width_ratios": [1.4, 1, 0.8]})
    for ax, (attr, t) in zip(axes, rep.items()):
        t = t.loc[_order(attr, t.index)][::-1]
        ax.barh(t.index, t["share"], color=BLUE, height=0.6)
        for i, (s, n) in enumerate(zip(t["share"], t["n"])):
            ax.text(s, i, f"  {s:.1%}  (n={n:,})", va="center", fontsize=9)
        ax.set_xlim(0, t["share"].max() * 1.7)
        ax.set_xticks([x for x in np.arange(0, 1.01, 0.25) if x <= t["share"].max() * 1.7])
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0))
        ax.set_title(ATTR_TITLES[attr])
        ax.grid(axis="y", visible=False)
    fig.suptitle("Representation of protected groups (share of all encounters)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return _save(fig, "02_group_representation.png")


def base_rates(rep: dict[str, pd.DataFrame], overall_rate: float):
    """30-day readmission rate per group with 95% Wilson intervals."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6),
                             gridspec_kw={"width_ratios": [1.4, 1, 0.8]})
    for ax, (attr, t) in zip(axes, rep.items()):
        t = t.loc[_order(attr, t.index)][::-1]
        y = np.arange(len(t))
        err = np.vstack([t["rate"] - t["ci_low"], t["ci_high"] - t["rate"]])
        ax.errorbar(t["rate"], y, xerr=err, fmt="o", color=BLUE, ecolor=TEXT2,
                    elinewidth=1.2, capsize=3, markersize=7)
        ax.axvline(overall_rate, color=ORANGE, lw=1.5, ls="--",
                   label=f"Overall rate {overall_rate:.1%}")
        ax.set_yticks(y, t.index)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0))
        ax.set_xlim(0.04, 0.18)
        ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.02))
        ax.set_title(ATTR_TITLES[attr])
        ax.grid(axis="y", visible=False)
    axes[0].legend(loc="lower right", fontsize=9)
    fig.suptitle("30-day readmission rate (base rate) by group, 95% CI",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return _save(fig, "03_base_rate_by_group.png")


def intersection_heatmap(df: pd.DataFrame, a="race", b="age"):
    """Counts and base rates for the intersection of two attributes."""
    counts = pd.crosstab(df[a], df[b]).loc[_order(a, df[a].unique()),
                                           _order(b, df[b].unique())]
    rates = pd.crosstab(df[a], df[b], values=df[C.TARGET], aggfunc="mean")
    rates = rates.loc[counts.index, counts.columns]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    for ax, mat, title, fmt, cmap in (
            (axes[0], counts, "Encounters (log colour scale)", "{:,.0f}", "Blues"),
            (axes[1], rates, "30-day readmission rate", "{:.1%}", "Blues")):
        vals = np.log10(mat.values + 1) if mat is counts else mat.values
        ax.imshow(vals, cmap=cmap, aspect="auto",
                  vmin=vals.min() - (vals.max() - vals.min()) * 0.3)
        ax.set_xticks(range(mat.shape[1]), mat.columns)
        ax.set_yticks(range(mat.shape[0]), mat.index)
        ax.grid(False)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                v = mat.values[i, j]
                note = fmt.format(v)
                if mat is rates and counts.values[i, j] < 100:
                    note += "*"
                ax.text(j, i, note, ha="center", va="center", fontsize=9,
                        color="white" if (vals[i, j] - vals.min()) / (np.ptp(vals) or 1) > 0.5
                        else TEXT)
        ax.set_title(title)
    fig.suptitle(f"Intersection {a} x {b}  (* = fewer than 100 encounters)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return _save(fig, f"04_intersection_{a}_{b}.png")


def group_error_rates(per_group: dict[str, pd.DataFrame], model_label: str, fname: str):
    """Per-group recall (TPR) and FPR side by side: the Equalized-Odds picture."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8),
                             gridspec_kw={"width_ratios": [1.4, 1, 0.8]})
    for ax, (attr, t) in zip(axes, per_group.items()):
        t = t[::-1]
        y = np.arange(len(t))
        h = 0.36
        for off, col, lo, hi, colour, lab in (
                (h / 2 + 0.01, "recall_TPR", "recall_ci_low", "recall_ci_high", BLUE,
                 "Recall / TPR (higher = fewer missed patients)"),
                (-h / 2 - 0.01, "FPR", "FPR_ci_low", "FPR_ci_high", ORANGE,
                 "False-positive rate")):
            v = t[col].astype(float)
            err = np.vstack([v - t[lo].astype(float), t[hi].astype(float) - v])
            ax.barh(y + off, v, h, color=colour, label=lab, xerr=err,
                    error_kw={"ecolor": TEXT2, "elinewidth": 1, "capsize": 2})
        labels = [f"{g}{'' if s else ' †'}" for g, s in zip(t.index, t["stable"])]
        ax.set_yticks(y, labels)
        for yi, v in zip(y, t["recall_TPR"].astype(float)):
            ax.text(0.01, yi + h / 2, f"{v:.0%}", va="center", fontsize=8, color="white")
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0))
        ax.set_xlim(0, 1)
        ax.set_title(ATTR_TITLES[attr])
        ax.grid(axis="y", visible=False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(f"{model_label}: error rates by group, 95% CI  († = unstable: < "
                 f"{C.MIN_POSITIVES_FOR_STABLE} positives in test set, or race unknown)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return _save(fig, fname)


def missing_values(side: pd.DataFrame, n_after: int):
    """% missing per column in the raw file vs. how it is held after cleaning.

    side: the missing_summary table written by scripts/01_eda.py.
    """
    side = side.sort_values("pct_before")
    dropped = side["status_after"] == "column dropped"
    after = 100 * side["recoded_as_category_after"] / n_after
    fig, ax = plt.subplots(figsize=(9.5, 0.45 * len(side) + 1.2))
    y = np.arange(len(side))
    h = 0.38
    ax.barh(y + h / 2, side["pct_before"], h, color=ORANGE,
            label="Raw file: missing ('?', empty, Unknown/Invalid, missing codes)")
    ax.barh(y - h / 2, np.where(dropped, 0, after), h, color=BLUE,
            label="After cleaning: still missing, recoded as 'Unknown'/'Missing' (not imputed)")
    for yi, b, a, d in zip(y, side["pct_before"], after, dropped):
        ax.text(b, yi + h / 2, f" {b:.1f}%", va="center", fontsize=8)
        ax.text(0 if d else a, yi - h / 2, " column dropped" if d else f" {a:.1f}%",
                va="center", fontsize=8)
    ax.set_yticks(y, side.index)
    ax.set_xlim(0, 115)
    ax.set_xlabel("% of rows")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", fontsize=8)
    fig.suptitle("Missing values per column: 0 left unhandled, 0 imputed, the rest recoded as a category",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return _save(fig, "00_missing_values.png")


def age_decades(t: pd.DataFrame):
    """Encounters and base rate by original 10-year age band."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.4))
    x = np.arange(len(t))
    axes[0].bar(x, t["n"], color=BLUE, width=0.65)
    for xi, n in zip(x, t["n"]):
        axes[0].text(xi, n, f"{n:,}", ha="center", va="bottom", fontsize=8)
    axes[0].set_title("Encounters")
    err = np.vstack([t["rate"] - t["ci_low"], t["ci_high"] - t["rate"]])
    axes[1].errorbar(x, t["rate"], yerr=err, fmt="o", color=BLUE, ecolor=TEXT2, capsize=3)
    axes[1].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0))
    axes[1].yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.05))
    axes[1].set_title("30-day readmission rate, 95% CI")
    for ax in axes:
        ax.set_xticks(x, t.index, rotation=30)
        ax.grid(axis="x", visible=False)
    fig.suptitle("Original age bands (audited as <30 / 30-60 / 60+)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return _save(fig, "02b_age_decades.png")


def threshold_curves(curve: pd.DataFrame, thresholds: dict, model_label: str, fname: str):
    """Validation accuracy / balanced accuracy / recall / precision vs threshold,
    chosen thresholds marked; the two performance requirements dotted."""
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for col, colour, lab in (("accuracy", BLUE, "Accuracy"),
                             ("balanced_accuracy", TEXT2, "Balanced accuracy"),
                             ("recall", ORANGE, "Recall (1 - FNR)"),
                             ("precision", AQUA, "Precision")):
        ax.plot(curve["threshold"], curve[col], color=colour, lw=2, label=lab)
    for i, (name, t) in enumerate(thresholds.items()):
        ax.axvline(t, color=NEUTRAL, lw=1, ls="--")
        ax.text(t, 1.02 + 0.07 * (i % 2), f"{name}\n{t:.3f}", ha="center", fontsize=8,
                color=TEXT2)
    ax.axhline(C.MIN_ACCURACY, color=BLUE, lw=0.8, ls=":")
    ax.axhline(C.MIN_BALANCED_ACCURACY, color=TEXT2, lw=0.8, ls=":")
    ax.set_xlim(0, 0.6)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0))
    ax.set_xlabel("Decision threshold (validation set)")
    ax.legend(loc="center right", fontsize=9)
    fig.suptitle(f"{model_label}: threshold trade-offs (dotted: accuracy "
                 f"{C.MIN_ACCURACY:.0%}, balanced accuracy {C.MIN_BALANCED_ACCURACY:.2f})",
                 x=0.01, ha="left", fontweight="bold", y=1.04)
    fig.tight_layout()
    return _save(fig, fname)


def model_search_selection(table: pd.DataFrame, selected_key: str, fname: str):
    """Stage B: validation accuracy vs. worst-case EO of every candidate at its
    single accuracy-first threshold (models without protected inputs)."""
    d = table[(table["protected"] == "without") & (table["family"] != "reference")]
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    fam_colour = {"classical baseline": NEUTRAL, "tuned": BLUE, "feature selection": AQUA,
                  "ensemble": ORANGE}
    for fam, part in d.groupby("family"):
        ok = part
        ax.scatter(ok["worst_EO_stable"], ok["accuracy"], s=46, color=fam_colour.get(fam, TEXT),
                   edgecolors="white", linewidths=1, label=fam, zorder=3)
    w = d[d["key"] == selected_key]
    ax.scatter(w["worst_EO_stable"], w["accuracy"], s=160, facecolors="none", edgecolors=TEXT,
               linewidths=1.6, zorder=4, label="selected base model")
    f = w[w["age_accuracy"].notna()]
    ax.scatter(f["age_worst_EO"], f["age_accuracy"], s=120, marker="*", color=TEXT, zorder=5,
               label="selected model with age thresholds")
    ax.axhline(C.MIN_ACCURACY, color=NEUTRAL, ls="--", lw=1)
    ax.axvline(C.MAX_EO_GAP, color=NEUTRAL, ls="--", lw=1)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 2))
    ax.set_xlabel("worst-case Equalized-Odds difference, stable groups (lower = fairer)")
    ax.set_ylabel("validation accuracy")
    ax.legend(fontsize=8, loc="lower right")
    fig.suptitle("Stage B: accuracy with one threshold vs. fairness "
                 "(validation, no protected inputs; dashed: requirements)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return _save(fig, fname)


def protected_ablation(summary: pd.DataFrame, metric: str, fname: str):
    """With vs. without protected attributes: one fairness gap per attribute/model."""
    d = summary[(summary["scope"] == "stable groups")]
    models = list(dict.fromkeys(d["model"]))
    attrs = list(dict.fromkeys(d["attribute"]))
    fig, axes = plt.subplots(1, len(models), figsize=(5.5 * len(models), 3.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, models):
        dm = d[d["model"] == m]
        x = np.arange(len(attrs))
        w = 0.36
        for off, cond, colour in ((-w / 2 - 0.01, "with", BLUE), (w / 2 + 0.01, "without", ORANGE)):
            v = [dm[(dm["attribute"] == a) & (dm["protected"] == cond)][metric].astype(float).mean()
                 for a in attrs]
            ax.bar(x + off, v, w, color=colour, label=f"{cond} protected attributes")
            for xi, vi in zip(x, v):
                ax.text(xi + off, vi, f"{vi:.3f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x, [ATTR_TITLES.get(a, a) for a in attrs])
        ax.set_title(m)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel(metric.replace("_", " "))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle(f"{metric.replace('_', ' ')} (stable groups, one accuracy-first threshold, test set)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return _save(fig, fname)


# ---------------------------------------------------------------- stage C
METHOD_COLOURS = {"baseline": TEXT, "pre": BLUE, "in": ORANGE, "post": AQUA}
METHOD_LABELS = {"baseline": "baseline", "pre": "pre-processing", "in": "in-processing",
                 "post": "post-processing"}


APPROACH_MARKERS = {"baseline": "o", "random_oversampling": "^", "random_undersampling": "v",
                    "hybrid_resampling": "s", "weighted_loss": "D", "group_threshold": "o",
                    "threshold_optimizer": "P"}
APPROACH_SHORT = {"baseline": "baseline", "random_oversampling": "random oversampling",
                  "random_undersampling": "random undersampling",
                  "hybrid_resampling": "hybrid resampling", "weighted_loss": "weighted loss",
                  "group_threshold": "group thresholds", "threshold_optimizer": "ThresholdOptimizer"}


def _tradeoff(d: pd.DataFrame, title: str, fname: str, label_points: bool):
    """Left: accuracy vs. fairness (accuracy vs. worst-case EO difference).
    Right: recall vs. balanced accuracy. Dashed = requirements; hollow = not
    all of them met. Colour = category (pre / in / post), marker = approach."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8))
    a1.axhline(C.MIN_ACCURACY, color=NEUTRAL, ls="--", lw=1)
    a1.axvline(C.MAX_EO_GAP, color=NEUTRAL, ls="--", lw=1)
    a2.axhline(C.MIN_BALANCED_ACCURACY, color=NEUTRAL, ls="--", lw=1)
    for k, (_, r) in enumerate(d.iterrows()):
        colour = METHOD_COLOURS[r["method"]]
        ok = (r["accuracy"] >= C.MIN_ACCURACY and r["balanced_accuracy"] >= C.MIN_BALANCED_ACCURACY
              and r["worst_EO_stable"] <= C.MAX_EO_GAP)
        mk = APPROACH_MARKERS.get(r["approach"], "o")
        for ax, x, y in ((a1, "worst_EO_stable", "accuracy"), (a2, "recall_TPR", "balanced_accuracy")):
            ax.scatter(r[x], r[y], s=60, marker=mk, color=colour if ok else "none",
                       edgecolors=colour, linewidths=1.5)
            if label_points and ax is a1:     # right panel: legend markers only
                ax.annotate(APPROACH_SHORT.get(r["approach"], r["approach"]), (r[x], r[y]),
                            xytext=(6, 10 if k % 2 else -12), textcoords="offset points",
                            fontsize=8, color=colour)
    a1.set_xlabel("worst-case Equalized-Odds difference, stable groups (lower = fairer)")
    a1.set_ylabel("accuracy (higher = better)")
    a1.text(a1.get_xlim()[0], C.MIN_ACCURACY, f" accuracy {C.MIN_ACCURACY:.0%}",
            fontsize=8, color=TEXT2, va="bottom")
    a2.set_xlabel("recall / TPR")
    a2.set_ylabel("balanced accuracy")
    a2.text(a2.get_xlim()[0], C.MIN_BALANCED_ACCURACY,
            f" balanced accuracy {C.MIN_BALANCED_ACCURACY:.2f}", fontsize=8, color=TEXT2,
            va="bottom")
    present = list(dict.fromkeys(d["approach"]))
    handles = [plt.Line2D([], [], ls="", marker=APPROACH_MARKERS.get(a, "o"), markersize=7,
                          color=METHOD_COLOURS[d.loc[d["approach"] == a, "method"].iloc[0]])
               for a in present]
    fig.legend(handles, [APPROACH_SHORT.get(a, a) for a in present], loc="lower center",
               ncol=min(len(present), 7), bbox_to_anchor=(0.5, -0.07))
    fig.suptitle(title + "  (hollow = requirements not all met)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return _save(fig, fname)


def mitigation_candidates(val_overall: pd.DataFrame, fname: str):
    """All stage-C candidates on the validation split (used for selection)."""
    return _tradeoff(val_overall, "Stage C candidates, validation split", fname, False)


def mitigation_tradeoff(test_overall: pd.DataFrame, fname: str):
    """Baseline vs. the selected method of each type on the test split (run once)."""
    return _tradeoff(test_overall, "Baseline vs. selected methods, test split", fname, False)


def resampling_distribution(dist: pd.DataFrame, fname: str):
    """Training rows per (group x class) before and after each pre-processing approach.

    One row of panels per approach; columns: overall class balance, then age group,
    race and gender. Log scale: group sizes differ by two orders of magnitude.
    """
    approaches = list(dict.fromkeys(dist["approach"]))
    attrs = ["all", "age_group", "race", "gender"]
    fig, axes = plt.subplots(len(approaches), 4, figsize=(16, 3.3 * len(approaches)),
                             gridspec_kw={"width_ratios": [0.6, 1, 1.6, 0.8]}, squeeze=False)
    bars = (("n_before", 0, NEUTRAL, "negatives before"), ("n_after", 0, BLUE, "negatives after"),
            ("n_before", 1, "#f9b48f", "positives before"), ("n_after", 1, ORANGE, "positives after"))
    for row, a in zip(axes, approaches):
        da = dist[dist["approach"] == a]
        for ax, attr in zip(row, attrs):
            dd = da[da["attribute"] == attr]
            groups = _order(attr, pd.Index(dd["group"].unique())) if attr != "all" else ["all"]
            x = np.arange(len(groups))
            w = 0.2
            for k, (col, cls, colour, lab) in enumerate(bars):
                v = [dd[(dd["group"] == g) & (dd["class"] == cls)][col].sum() for g in groups]
                ax.bar(x + (k - 1.5) * w, v, w, color=colour, label=lab)
            ax.set_yscale("log")
            ax.set_xticks(x, groups, fontsize=8)
            ax.grid(axis="x", visible=False)
            ax.set_title(f"{APPROACH_SHORT.get(a, a)}: "
                         f"{'class balance' if attr == 'all' else ATTR_TITLES[attr]}", fontsize=9)
        row[0].set_ylabel("training rows (log)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle("Training data before vs. after resampling (train split only)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return _save(fig, fname)
