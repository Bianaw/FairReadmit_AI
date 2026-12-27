"""Review of the saved experiments under the lecturer's requirement accuracy >= 85%.

ANALYSIS ONLY. Reads the saved results, writes only to outputs/acc85_review/.
The active model, outputs/tables and the application are not touched.

    python scripts/08_accuracy85_review.py select   # validation only; saves the selection
    python scripts/08_accuracy85_review.py cv       # stability inside train+validation
    python scripts/08_accuracy85_review.py test     # after `select`: reports, never selects
    python scripts/08_accuracy85_review.py picks    # same, for the unmitigated model picks

Requirements and rule (fixed before the test part is run)
  lecturer      accuracy >= 0.85; at least one fairness metric (here Equalized Odds)
  project       quality guard of config.py (recall >= 0.30, balanced accuracy >= 0.55)
                experimental fairness target: worst EO over stable groups <= 0.10
  decision      threshold(s): highest validation recall with accuracy >= the floor.
                Among candidates with accuracy >= floor and balanced accuracy >= 0.55:
                those with EO <= 0.10 first, then the highest recall; recalls within 0.01
                are tied and the lowest EO wins. Recall >= 0.30 is always checked and
                reported, never silently dropped.
  floors        strict = 0.85; margin = 0.855 (one-sided 95% sampling margin of an
                accuracy of 0.85 on the validation split is about 0.005)
"""
import importlib.util
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

from readmission_fairness import config as C, data, metrics, mitigation as M, models  # noqa: E402

_spec = importlib.util.spec_from_file_location("stage_c", Path(__file__).with_name("03_mitigation.py"))
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)

OUT = C.OUTPUT_DIR / "acc85_review"
CACHE = C.OUTPUT_DIR / "stage_F" / "cache"
ACC, EO_TARGET, RECALL_TOL = 0.85, 0.10, 0.01
FLOORS = {"strict": 0.85, "margin": 0.855}
GRID = models.THRESHOLD_GRID


def report(y, score, pred, df, **meta):
    over, per_group, summ = metrics.full_report(y, pred, score, df)
    row = {**meta, **over, "worst_EO": M.worst_eo(summ)}
    for a in C.PROTECTED:
        s = summ[(summ.attribute == a) & (summ.scope == "stable groups")].iloc[0]
        row |= {f"EO_{a}": s["equalized_odds_difference"], f"EOpp_{a}": s["equal_opportunity_difference"],
                f"FPRgap_{a}": s["FPR_gap"], f"DP_{a}": s["demographic_parity_difference"],
                f"DI_{a}": s["disparate_impact_ratio"]}
    row["meets_accuracy_85"] = row["accuracy"] >= ACC
    row["meets_recall_30"] = row["recall_TPR"] >= C.V3_MIN_RECALL
    row["meets_balanced_55"] = row["balanced_accuracy"] >= C.MIN_BALANCED_ACCURACY
    row["meets_EO_10"] = row["worst_EO"] <= EO_TARGET
    row["meets_all"] = all(row[k] for k in ("meets_accuracy_85", "meets_recall_30",
                                            "meets_balanced_55", "meets_EO_10"))
    return row, per_group


def curve(y, s):
    """Vectorised accuracy / recall / balanced accuracy on models.THRESHOLD_GRID."""
    y, s = np.asarray(y).astype(int), np.asarray(s)
    pos, neg = np.sort(s[y == 1]), np.sort(s[y == 0])
    tp, fp = len(pos) - np.searchsorted(pos, GRID), len(neg) - np.searchsorted(neg, GRID)
    rec, fpr = tp / len(pos), fp / len(neg)
    return pd.DataFrame({"threshold": GRID, "accuracy": (tp + len(neg) - fp) / len(y),
                         "recall": rec, "balanced_accuracy": (rec + 1 - fpr) / 2})


def global_threshold(y, s, floor):
    """Highest recall with accuracy >= floor (ties -> higher accuracy); None if infeasible."""
    c = curve(y, s)
    ok = c[c.accuracy >= floor]
    return None if ok.empty else float(
        ok.sort_values(["recall", "accuracy"], ascending=False).iloc[0]["threshold"])


class GroupSearch:
    """All combinations of one threshold per age group (window around `centre`)."""

    def __init__(self, y, s, df, centre, half=0.15):
        y, s = np.asarray(y).astype(int), np.asarray(s, float)
        self.grid = GRID[np.abs(GRID - centre) <= half + 1e-9]
        age = df["age_group"].astype(str).to_numpy()
        self.names = [g for g in C.GROUP_ORDER["age_group"] if (age == g).any()]
        k = len(self.grid)
        self.idx = [a.ravel() for a in np.meshgrid(*[np.arange(k)] * len(self.names), indexing="ij")]

        def counts(mask):
            tp = fp = 0
            for i, g in enumerate(self.names):
                m = mask & (age == g)
                flag = s[m][None, :] >= self.grid[:, None]
                tp = tp + (flag & (y[m] == 1)).sum(1)[self.idx[i]]
                fp = fp + (flag & (y[m] == 0)).sum(1)[self.idx[i]]
            return tp, fp, int((y[mask] == 1).sum()), int((y[mask] == 0).sum())
        tp, fp, P, N = counts(np.ones(len(y), bool))
        self.acc, self.rec = (tp + N - fp) / (P + N), tp / P
        self.bal = (self.rec + 1 - fp / N) / 2
        self.eo = {}
        for a in C.PROTECTED:
            v, rates = df[a].astype(str).to_numpy(), []
            for g in pd.unique(v):
                t, f, p, n = counts(v == g)
                if metrics.is_stable(p, n, g):
                    rates.append((t / p, f / n))
            tpr, fpr = np.stack([r[0] for r in rates]), np.stack([r[1] for r in rates])
            self.eo[a] = np.maximum(np.ptp(tpr, axis=0), np.ptp(fpr, axis=0))
        self.worst = np.maximum.reduce(list(self.eo.values()))

    def best(self, floor, objective, min_recall=None):
        """objective 'age' or 'worst': smallest EO with accuracy >= floor and recall >= min_recall."""
        ok = (self.acc >= floor - 1e-12) & (self.bal >= C.MIN_BALANCED_ACCURACY)
        if not ok.any():
            return None
        if objective == "recall":
            ok &= self.worst <= EO_TARGET
            min_recall = 0.0
        top = self.rec[ok].max() if ok.any() else 0.0
        ok &= self.rec >= (top - RECALL_TOL if min_recall is None else min_recall) - 1e-12
        if not ok.any():
            return None
        if objective == "recall":        # decision rule itself: highest recall with worst EO <= target
            return self._thr(np.flatnonzero(ok), -self.rec, self.worst)
        eo, c = self.eo["age_group"] if objective == "age" else self.worst, np.flatnonzero(ok)
        return self._thr(c, np.round(eo, 12), -self.rec)

    def _thr(self, c, first, then):
        j = c[np.lexsort((then[c], first[c]))[0]]
        return {g: float(self.grid[self.idx[i][j]]) for i, g in enumerate(self.names)}


def group_recall_thresholds(y, s, df, floor):
    y, age = np.asarray(y), df["age_group"].astype(str).to_numpy()
    out = {g: global_threshold(y[age == g], s[age == g], floor) for g in pd.unique(age)}
    return None if None in out.values() else out


def fit_candidate(c, train, base):
    if c["method"] in ("baseline", "post"):
        return base
    if c["method"] == "pre":
        return models.fit(S.make_base(), S.training_frame(c, train))
    w = M.reweighing_weights(train[C.TARGET], M.group_key(train, c["params"]["groups"]),
                             c["params"]["balance_classes"])
    return models.fit(S.make_base(), train, sample_weight=w)


def apply(thr, s, df):
    return M.apply_group_thresholds(s, df["age_group"], thr) if isinstance(thr, dict) \
        else (s >= thr).astype(int)


def choose(d):
    """Decision rule of the module docstring on a table of candidates."""
    ok = d[d.meets_accuracy_85 & d.meets_balanced_55]
    if ok.empty:
        return None
    ok = ok[ok.meets_EO_10] if ok.meets_EO_10.any() else ok
    tied = ok[ok.recall_TPR >= ok.recall_TPR.max() - RECALL_TOL - 1e-12]
    return tied.sort_values(["worst_EO", "recall_TPR"], ascending=[True, False]).iloc[0]


GROUP_RULES = {"group_max_recall": "highest recall inside every age group, group accuracy >= floor",
               "group_min_age_EO": "smallest age EO, recall within 0.01 of the best feasible",
               "group_min_worst_EO": "smallest worst EO (race, age, gender), recall within 0.01 of the best",
               "group_max_recall_EO10": "highest recall with worst EO <= 0.10"}


def threshold_options(c, y, s, df, floor):
    if c["approach"] != "group_threshold":
        return {"global": global_threshold(y, s, floor)}
    gs = GroupSearch(y, s, df, global_threshold(y, s, floor))
    return {"group_max_recall": group_recall_thresholds(y, s, df, floor),
            "group_min_age_EO": gs.best(floor, "age"), "group_min_worst_EO": gs.best(floor, "worst"),
            "group_max_recall_EO10": gs.best(floor, "recall")}


UNIQUE = [c for c in S.CANDIDATES if c["approach"] not in ("group_threshold", "threshold_optimizer")] \
    + [next(c for c in S.CANDIDATES if c["approach"] == "group_threshold")]
OPTIMIZERS = [c for c in S.CANDIDATES if c["approach"] == "threshold_optimizer"]


def load_split():
    return data.split(data.load())


def dump(df, name):
    df.to_csv(OUT / "tables" / name, index=False)


def _t(t):
    return json.dumps(t) if isinstance(t, dict) else t


# ------------------------------------------------------------------ validation
def run_select():
    train, val, _ = load_split()
    y = val[C.TARGET].to_numpy()
    # 1. every saved model, saved validation scores, no training
    info = pd.read_csv(C.TABLE_DIR / "accuracy_goals_validation.csv").set_index("key")
    rows, frontier = [], []
    for key, m in info.iterrows():
        path = CACHE / f"{key}.joblib"
        if not path.exists():
            path = CACHE / f"ens_{key}.joblib"
        if not path.exists():
            print("no cached scores:", key)
            continue
        s = np.asarray(joblib.load(path)["val"], float)
        meta = dict(key=key, model=m["model"], protected=m["protected"], features=m["features"])
        cur = curve(y, s)
        g = cur[models.passes_guard(cur.recall, cur.balanced_accuracy)]
        frontier.append({**meta, "max_accuracy_with_guard": g.accuracy.max() if len(g) else np.nan,
                         "max_recall_with_accuracy_85": cur[cur.accuracy >= ACC].recall.max(),
                         "thresholds_meeting_accuracy_and_guard": int((g.accuracy >= ACC).sum())})
        for f, floor in FLOORS.items():
            t = global_threshold(y, s, floor)
            if t is not None:
                rows.append(report(y, s, (s >= t).astype(int), val, **meta, floor=f, threshold=t)[0])
    mod = pd.DataFrame(rows)
    dump(mod, "models_validation.csv")
    dump(pd.DataFrame(frontier), "feasibility_models_validation.csv")

    # 2. the six techniques on the current base model
    saved = pd.read_csv(C.TABLE_DIR / "mitigation_validation_overall.csv").set_index("candidate")
    base = models.load("selected_base_model")["pipeline"]
    (OUT / "models").mkdir(parents=True, exist_ok=True)
    rows, pareto = [], []
    for c in UNIQUE:
        pipe = fit_candidate(c, train, base)
        s = models.predict_proba(pipe, val)
        if c["approach"] != "group_threshold":       # same model as in the saved study?
            r = saved.loc[c["name"]]
            chk = metrics.classification_metrics(y, (s >= float(r["threshold"])).astype(int), s)
            assert (chk["TP"], chk["FP"]) == (r["TP"], r["FP"]), f"{c['name']} not reproduced"
            joblib.dump(pipe, OUT / "models" / f"{c['name']}.joblib")
        for f, floor in FLOORS.items():
            for rule, thr in threshold_options(c, y, s, val, floor).items():
                if thr is None:
                    print("infeasible:", c["name"], f, rule)
                    continue
                rows.append(report(y, s, apply(thr, s, val), val, approach=c["approach"],
                                   candidate=c["name"] if rule == "global" else rule,
                                   floor=f, threshold=_t(thr))[0])
        if c["approach"] == "group_threshold":
            gs = GroupSearch(y, s, val, global_threshold(y, s, ACC))
            print("group-threshold combinations:", len(gs.acc), "| max recall with accuracy >= 0.85:",
                  round(gs.rec[gs.acc >= ACC].max(), 4), "| max accuracy with guard in window:",
                  round(gs.acc[(gs.rec >= .30) & (gs.bal >= .55)].max(), 4))
            for mr in (0.10, 0.12, 0.14, 0.16, 0.17, 0.18, 0.19, 0.20):
                thr = gs.best(ACC, "worst", min_recall=mr)
                if thr:
                    pareto.append(report(y, s, apply(thr, s, val), val, min_recall=mr, threshold=_t(thr))[0])
    for c in OPTIMIZERS:
        predict, _ = S.build(c, train, val, base_pipe=base)
        s, yhat = predict(val)
        for f in FLOORS:
            rows.append(report(y, s, yhat, val, approach=c["approach"], candidate=c["name"], floor=f,
                               threshold="randomised")[0])
    mit = pd.DataFrame(rows)
    sel = {}
    for f in FLOORS:
        d, w = mit[mit.floor == f], {}
        for a, part in d.groupby("approach", sort=False):
            r = choose(part)
            if r is not None:
                w[a] = r["candidate"]
        best = choose(d[[w.get(a) == n for a, n in zip(d.approach, d.candidate)]])
        pool = mod[(mod.floor == f) & (mod.protected == "without")]
        sel[f] = {"per_approach": w, "best": {"approach": best["approach"], "candidate": best["candidate"],
                                              "threshold": best["threshold"]},
                  "best_model_without_mitigation": choose(pool)["key"]}
    mit["selected_in_approach"] = [sel[f]["per_approach"].get(a) == n for f, a, n in
                                   zip(mit.floor, mit.approach, mit.candidate)]
    mit["best_overall"] = [sel[f]["best"]["candidate"] == n for f, n in zip(mit.floor, mit.candidate)]
    dump(mit, "mitigation_validation.csv")
    dump(pd.DataFrame(pareto), "tradeoff_recall_vs_EO_validation.csv")
    (OUT / "selection_validation.json").write_text(json.dumps(sel, indent=2))
    show = ["accuracy", "recall_TPR", "precision", "f1", "balanced_accuracy", "worst_EO",
            "EO_race", "EO_age_group", "EO_gender", "meets_all"]
    fr = pd.DataFrame(frontier)
    print(fr.sort_values("max_recall_with_accuracy_85", ascending=False)
          .drop(columns=["model", "features"]).round(4).to_string(index=False))
    for f in FLOORS:
        print(f"\nmodels, {f}\n", mod[(mod.floor == f) & (mod.protected == "without")].sort_values(
            "recall_TPR", ascending=False)[["key", "threshold"] + show].round(3).to_string(index=False))
        print(f"\nmitigation, {f}\n", mit[mit.floor == f][["candidate", "threshold"] + show +
              ["selected_in_approach", "best_overall"]].round(3).to_string(index=False))
    print("\ntrade-off\n", pd.DataFrame(pareto)[["min_recall", "threshold"] + show].round(3).to_string(index=False))
    print(json.dumps(sel, indent=2))


# ------------------------------------------------------------------ stability
def _fold(args):
    k, fit_df, tune, ev, sel = args
    base, rows = models.fit(S.make_base(), fit_df), []
    yt, ye = tune[C.TARGET].to_numpy(), ev[C.TARGET].to_numpy()
    wanted = {n for f in FLOORS for n in sel[f]["per_approach"].values()}
    for c in UNIQUE:
        if c["approach"] != "group_threshold" and c["name"] not in wanted:
            continue
        pipe = fit_candidate(c, fit_df, base)
        st, se = models.predict_proba(pipe, tune), models.predict_proba(pipe, ev)
        for f, floor in FLOORS.items():
            for rule, thr in threshold_options(c, yt, st, tune, floor).items():
                if thr is not None:
                    rows.append(report(ye, se, apply(thr, se, ev), ev, fold=k, floor=f,
                                       approach=c["approach"],
                                       candidate=c["name"] if rule == "global" else rule)[0])
    return rows


def run_cv():
    train, val, _ = load_split()
    tv = pd.concat([train, val], ignore_index=True)
    sel = json.loads((OUT / "selection_validation.json").read_text())
    jobs = []
    for k, (a, b) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=C.SEED).split(
            tv, data._strata(tv), groups=tv[C.PATIENT_ID])):
        tune, ev = data._one_grouped_fold(tv.iloc[b], 2)
        jobs.append((k, tv.iloc[a].reset_index(drop=True), tune.reset_index(drop=True),
                     ev.reset_index(drop=True), sel))
    with ThreadPoolExecutor(2) as ex:                # 2 folds x 4 LightGBM threads = 8 cores
        cv = pd.DataFrame([r for rows in ex.map(_fold, jobs) for r in rows])
    dump(cv, "cv_folds.csv")
    g = cv.groupby(["floor", "approach", "candidate"], sort=False)
    out = g[["accuracy", "recall_TPR", "precision", "f1", "balanced_accuracy", "worst_EO"]].agg(["mean", "std"])
    out.columns = ["_".join(c) for c in out.columns]
    for k in ("meets_accuracy_85", "meets_recall_30", "meets_balanced_55", "meets_EO_10", "meets_all"):
        out[f"folds_{k}"] = g[k].sum()
    dump(out.reset_index(), "cv_summary.csv")
    print(out.round(3).to_string())


# ------------------------------------------------------------------ test
def bootstrap_eo(y, pred, df, n=300):
    """Patient-level bootstrap interval of the worst EO over the stable groups of the split."""
    rng = np.random.default_rng(C.SEED)
    codes, pats = pd.factorize(df[C.PATIENT_ID])
    masks = []
    for a in C.PROTECTED:
        v = df[a].astype(str).to_numpy()
        masks.append([v == g for g in pd.unique(v)
                      if metrics.is_stable((y[v == g] == 1).sum(), (y[v == g] == 0).sum(), g)])
    out = []
    for _ in range(n):
        w = np.bincount(rng.integers(0, len(pats), len(pats)), minlength=len(pats))[codes]
        gaps = []
        for ms in masks:
            for cls in (1, 0):
                r = [(w * pred)[m & (y == cls)].sum() / max(w[m & (y == cls)].sum(), 1) for m in ms]
                gaps.append(max(r) - min(r))
        out.append(max(gaps))
    return np.percentile(out, [2.5, 97.5])


def run_test():
    """Report the saved selection on test (and the current study's saved rows). Nothing is chosen."""
    train, val, test = load_split()
    sel = json.loads((OUT / "selection_validation.json").read_text())
    mit = pd.read_csv(OUT / "tables" / "mitigation_validation.csv")
    base = models.load("selected_base_model")["pipeline"]
    scores = {}

    def pipe_of(name):
        p = OUT / "models" / f"{name}.joblib"
        return joblib.load(p) if p.exists() else base
    rows, groups = [], []

    def add(name, approach, study, predict, thr, best):
        for split, df in (("validation", val), ("test", test)):
            y = df[C.TARGET].to_numpy()
            s, yhat = predict(df, split)
            row, pg = report(y, s, yhat, df, study=study, split=split, approach=approach,
                             candidate=name, threshold=thr, final=best)
            if best or approach == "baseline":
                row["worst_EO_ci_low"], row["worst_EO_ci_high"] = bootstrap_eo(y, yhat, df)
            rows.append(row)
            for a, tab in pg.items():
                groups.append(tab.reset_index(names="group").assign(
                    attribute=a, study=study, split=split, approach=approach, candidate=name))

    def plain(name, thr):
        def f(df, split):
            if (name, split) not in scores:
                scores[name, split] = models.predict_proba(pipe_of(name), df)
            s = scores[name, split]
            return s, apply(thr, s, df)
        return f

    def optimizer(c):
        predict, _ = S.build(c, train, val, base_pipe=base)
        return lambda df, split: predict(df)
    opt = {c["name"]: c for c in OPTIMIZERS}

    def parse(t):
        return json.loads(t) if str(t).startswith("{") else float(t)
    cur = pd.read_csv(C.TABLE_DIR / "mitigation_comparison_validation.csv")
    for _, r in cur.iterrows():                       # current study, as saved
        f = optimizer(opt[r.candidate]) if r.candidate in opt else plain(r.candidate, parse(r.threshold))
        add(r.candidate, r.approach, "current", f, r.threshold, bool(r.final_model))
    for fl in FLOORS:
        for a in S.APPROACHES:
            d = mit[(mit.floor == fl) & (mit.approach == a)]
            d = d[d.selected_in_approach] if d.selected_in_approach.any() else \
                d.sort_values("balanced_accuracy", ascending=False)
            r = d.iloc[0]
            f = optimizer(opt[r.candidate]) if r.candidate in opt else plain(r.candidate, parse(r.threshold))
            add(r.candidate, a, fl, f, r.threshold, sel[fl]["best"]["candidate"] == r.candidate)
    out = pd.DataFrame(rows)
    old = pd.read_csv(C.TABLE_DIR / "mitigation_comparison_test.csv").set_index("candidate")
    for _, r in out[(out.study == "current") & (out.split == "test")].iterrows():
        assert (r.TP, r.FP) == (old.loc[r.candidate, "TP"], old.loc[r.candidate, "FP"]), r.candidate
    dump(out, "confusion_and_metrics.csv")
    dump(pd.concat(groups, ignore_index=True), "by_group.csv")
    print(out[["study", "split", "approach", "candidate", "TP", "FP", "FN", "TN", "accuracy", "recall_TPR",
               "precision", "f1", "balanced_accuracy", "worst_EO", "EO_race", "EO_age_group", "EO_gender",
               "worst_EO_ci_low", "worst_EO_ci_high", "final"]].round(3).to_string(index=False))


def run_picks():
    """The unmitigated model named in the saved selection for each floor (cached scores)."""
    _, val, test = load_split()
    sel = json.loads((OUT / "selection_validation.json").read_text())
    mod, rows = pd.read_csv(OUT / "tables" / "models_validation.csv"), []
    for f in FLOORS:
        k = sel[f]["best_model_without_mitigation"]
        thr, cached = mod[(mod.floor == f) & (mod.key == k)].threshold.iloc[0], joblib.load(CACHE / f"{k}.joblib")
        for n, df in (("val", val), ("test", test)):
            s, y = np.asarray(cached[n], float), df[C.TARGET].to_numpy()
            pred = (s >= thr).astype(int)
            row = report(y, s, pred, df, floor=f, key=k, threshold=thr, split=n)[0]
            row["worst_EO_ci_low"], row["worst_EO_ci_high"] = bootstrap_eo(y, pred, df)
            rows.append(row)
    dump(pd.DataFrame(rows), "unmitigated_model_picks.csv")


if __name__ == "__main__":
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    {"select": run_select, "cv": run_cv, "test": run_test, "picks": run_picks}[sys.argv[1]]()
