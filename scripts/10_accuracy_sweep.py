"""Accuracy targets 85% ... 88% under the updated selection rule (analysis only, VALIDATION only).

    python scripts/10_accuracy_sweep.py search      # candidates, winners, Pareto front
    python scripts/10_accuracy_sweep.py stability 0 20   # split-half repeats 0..19 of validation
    python scripts/10_accuracy_sweep.py merge       # (repeats can be split over parallel runs)
    python scripts/10_accuracy_sweep.py finalists   # finalists at 85.5% against LightGBM

The test split and the cached test scores are never read. Writes only to outputs/acc_sweep/.

Updated rule, applied to every accuracy target A:
    accuracy >= A, balanced accuracy >= 0.55, worst EO (stable groups; age, race, gender) <= 0.10
    -> highest recall; exact ties -> lower EO, then higher accuracy.
No recall tolerance and no recall budget, so results for growing A are comparable: the feasible
sets are nested. If nothing meets the EO target, the highest-recall option is listed as failing.
Pools: "tested" = the 23 models without protected inputs and the six techniques on LightGBM (the
experiments already run); "extended" = age-group thresholds on the other saved models (no training).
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

from readmission_fairness import config as C, data, metrics, models  # noqa: E402

_spec = importlib.util.spec_from_file_location("r85", Path(__file__).with_name("08_accuracy85_review.py"))
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)

OUT = C.OUTPUT_DIR / "acc_sweep"
FLOORS = (0.85, 0.855, 0.86, 0.865, 0.87, 0.875, 0.88)
MIN_BAL, MAX_EO = C.MIN_BALANCED_ACCURACY, 0.10
AGES = C.GROUP_ORDER["age_group"]
GRID = models.THRESHOLD_GRID
# single models whose Pareto points at 85.5% (EO <= 0.05) beat LightGBM's: checked for stability too
EXTRA = ("catboost_tuned_without_fe", "lightgbm_tuned_without_fe")


def stable_groups(y, df):
    out = {}
    for a in C.PROTECTED:
        v = df[a].astype(str).to_numpy()
        out[a] = [g for g in pd.unique(v) if metrics.is_stable((y[v == g] == 1).sum(), (y[v == g] == 0).sum(), g)]
    return out


class Space:
    """Every threshold (one for all patients) or every combination of one threshold per age group
    over the WHOLE useful score range. Only options with accuracy >= amin and balanced accuracy
    >= 0.55 are kept; `total` is the number of options examined."""

    def __init__(self, y, s, df, groups, per_age, amin=0.80):
        y, s = np.asarray(y).astype(int), np.asarray(s, float)
        self.per_age = per_age
        age = df["age_group"].astype(str).to_numpy()
        parts = [age == g for g in AGES] if per_age else [np.ones(len(y), bool)]
        shapes = [(-1, 1, 1), (1, -1, 1), (1, 1, -1)] if per_age else [(-1,)]

        # Per part, keep a threshold only if (a) accuracy >= amin is still possible when every other
        # part is at its own best, and (b) it flags different patients than the previous one.
        # Both prunings are exact: no reachable result is lost.
        right = [np.array([((s[m] >= t) == (y[m] == 1)).sum() for t in GRID]) for m in parts]
        best = sum(c.max() for c in right)
        self.grids = []
        for m, c in zip(parts, right):
            n_flag = np.array([(s[m] >= t).sum() for t in GRID])
            new = np.r_[True, n_flag[1:] != n_flag[:-1]]
            self.grids.append(GRID[new & (best - c.max() + c >= amin * len(y) - 1e-9)])

        def tables(mask, cls):
            """Flagged rows at every threshold, per age part."""
            out = []
            for m, grid in zip(parts, self.grids):
                v = np.sort(s[mask & m & (y == cls)])
                out.append((len(v) - np.searchsorted(v, grid)).astype(np.int32))
            return out, int((mask & (y == cls)).sum())
        every = np.ones(len(y), bool)
        (tp, self.P), (fp, self.N) = tables(every, 1), tables(every, 0)
        tp, fp = (sum(t.reshape(sh) for t, sh in zip(x, shapes)) for x in (tp, fp))
        self.total = tp.size
        a = (tp + self.N - fp) / (self.P + self.N)
        bal = (tp / self.P + 1 - fp / self.N) / 2
        keep = (a >= amin - 1e-9) & (bal >= MIN_BAL - 1e-9)
        self.idx = np.nonzero(keep)
        self.tp, self.fp, self.acc, self.bal = tp[keep], fp[keep], a[keep], bal[keep]
        self.rec, self.eo = self.tp / self.P, {}
        for at, gs in groups.items():
            v, gap = df[at].astype(str).to_numpy(), np.zeros(len(self.tp))
            for cls in (1, 0):
                top, low = np.full(len(gap), -1.0), np.full(len(gap), 2.0)
                for g in gs:
                    ts, n = tables(v == g, cls)
                    r = sum(t[i] for t, i in zip(ts, self.idx)) / n
                    np.maximum(top, r, out=top)
                    np.minimum(low, r, out=low)
                np.maximum(gap, top - low, out=gap)
            self.eo[at] = gap
        self.worst = np.maximum.reduce(list(self.eo.values()))

    def thr(self, j):
        return {g: float(k[i[j]]) for g, k, i in zip(AGES, self.grids, self.idx)} if self.per_age \
            else float(self.grids[0][self.idx[0][j]])

    def row(self, j, **meta):
        tp, fp = int(self.tp[j]), int(self.fp[j])
        return {**meta, "threshold": json.dumps(self.thr(j)), "accuracy": self.acc[j], "recall_TPR": self.rec[j],
                "precision": tp / (tp + fp), "f1": 2 * tp / (tp + fp + self.P), "balanced_accuracy": self.bal[j],
                "worst_EO": self.worst[j], **{f"EO_{a}": v[j] for a, v in self.eo.items()},
                "TP": tp, "TN": self.N - fp, "FP": fp, "FN": self.P - tp}

    def pick(self, mask, *keys):
        c = np.flatnonzero(mask)
        if not len(c):
            return None
        for k in keys:                                      # successive exact minimisation
            v = k[c]
            c = c[v <= v.min() + 1e-9]
        return int(c[0])

    def ok(self, floor, max_eo=1.0):
        return (self.acc >= floor - 1e-9) & (self.worst <= max_eo + 1e-9)

    def rule(self, floor, max_eo=MAX_EO):
        return self.pick(self.ok(floor, max_eo), -self.rec, self.worst, -self.acc)

    def budget(self, floor, eo):
        """Earlier strategy: lowest EO with recall within 0.01 of the unconstrained best recall."""
        ok = self.ok(floor)
        return self.pick(ok & (self.rec >= self.rec[ok].max() - 0.01 - 1e-9), eo, -self.rec) if ok.any() else None

    def front(self):
        """Exact Pareto set in (accuracy, recall, worst EO), EO compared at 0.005 resolution."""
        eo, out = np.ceil(self.worst / 0.005 - 1e-9), set()
        order = np.lexsort((self.worst, -self.rec, -self.acc))
        for lev in np.unique(eo):
            o = order[eo[order] <= lev]
            best = np.maximum.accumulate(self.rec[o])
            out |= set(o[np.r_[True, best[1:] > best[:-1]]].tolist())
        return out


def load_val():
    _, val, _ = data.split(data.load())
    return val, val[C.TARGET].to_numpy()


def candidates(val):
    """(pool, model, method, configuration, validation scores)"""
    info = pd.read_csv(C.TABLE_DIR / "accuracy_goals_validation.csv")
    info = info[(info.protected == "without") & ~info.key.str.startswith("dummy")]
    out = []
    for r in info.itertuples():
        p = R.CACHE / f"{r.key}.joblib"
        s = np.asarray(joblib.load(p)["val"], float)
        out.append(("tested", r.key, "none", "one threshold", s, False))
        cur = r.key == "lightgbm_tuned_without_base"
        out.append(("tested" if cur else "extended", r.key, "group_threshold", "one threshold per age group", s, True))
    for c in R.UNIQUE:
        if c["method"] in ("pre", "in"):
            pipe = joblib.load(R.OUT / "models" / f"{c['name']}.joblib")
            out.append(("tested", "lightgbm_tuned_without_base", c["approach"], c["name"],
                        models.predict_proba(pipe, val), False))
    return out


def gs_recall(y, s, df, t):
    return metrics.classification_metrics(y, R.apply(t, s, df))["recall_TPR"]


def flags(r, floor):
    r["target"] = floor
    r["ok_accuracy"], r["ok_balanced"] = r["accuracy"] >= floor - 1e-9, r["balanced_accuracy"] >= MIN_BAL - 1e-9
    r["ok_EO"], r["ok_recall_30"] = r["worst_EO"] <= MAX_EO + 1e-9, r["recall_TPR"] >= C.V3_MIN_RECALL
    r["meets_updated_rule"] = bool(r["ok_accuracy"] and r["ok_balanced"] and r["ok_EO"])
    return r


def run_search():
    val, y = load_val()
    groups = stable_groups(y, val)
    print("stable groups on validation:", groups)

    def one(c):
        pool, model, method, conf, s, per_age = c
        sp = Space(y, s, val, groups, per_age, amin=0.80 if pool == "tested" else 0.85)
        meta = dict(pool=pool, model=model, method=method, configuration=conf)
        rows, strat = [], []
        for f in FLOORS:
            j = sp.rule(f)
            if j is None:
                j = sp.pick(sp.ok(f), -sp.rec, sp.worst)
            if j is not None:
                rows.append(flags(sp.row(j, **meta), f))
            else:                                           # balanced accuracy >= 0.55 impossible
                t = R.global_threshold(y, s, f)
                rows.append(flags(R.report(y, s, (s >= t).astype(int), val, **meta, threshold=json.dumps(t))[0], f))
        front = [sp.row(j, **meta) for j in sp.front()]
        if per_age and pool == "tested":
            for f in FLOORS:
                gs = R.GroupSearch(y, s, val, R.global_threshold(y, s, f))
                old = {"old: min age EO, recall budget, +-0.15 window": gs.best(f, "age"),
                       "old: min worst EO, recall budget, +-0.15 window": gs.best(f, "worst"),
                       "old: max recall with EO<=0.10, +-0.15 window": gs.best(f, "recall")}
                j, t = sp.rule(f), old["old: max recall with EO<=0.10, +-0.15 window"]
                assert t is None or sp.rec[j] >= gs_recall(y, s, val, t) - 1e-9, "full search worse than old"
                for name, t in old.items():
                    if t is not None:
                        strat.append(R.report(y, s, R.apply(t, s, val), val, strategy=name, target=f,
                                              threshold=json.dumps(t))[0])
                for name, j in (("full range: min worst EO, recall budget", sp.budget(f, sp.worst)),
                                ("full range: max recall, no EO limit", sp.pick(sp.ok(f), -sp.rec, sp.worst)),
                                ("updated rule: max recall with EO<=0.10", sp.rule(f))):
                    if j is not None:
                        strat.append(sp.row(j, strategy=name, target=f))
        good = sp.ok(0, MAX_EO)
        return rows, front, strat, {**meta, "options_examined": sp.total,
                                    "max_accuracy_meeting_balanced_and_EO": sp.acc[good].max() if good.any() else np.nan,
                                    "max_accuracy_meeting_balanced": sp.acc.max() if len(sp.acc) else np.nan}
    cands = candidates(val)
    scores = {c[1:4]: c[4] for c in cands}
    with ThreadPoolExecutor(3) as ex:
        res = list(ex.map(one, cands))
    rows, front, strat = ([x for r in res for x in r[i]] for i in range(3))
    lim = pd.DataFrame([r[3] for r in res])
    # Fairlearn ThresholdOptimizer: its two operating points were stored by the earlier review
    opt = pd.read_csv(R.OUT / "tables" / "mitigation_validation.csv")
    opt = opt[(opt.approach == "threshold_optimizer") & (opt.floor == "strict")]
    for _, r in opt.iterrows():
        d = {**r.to_dict(), "pool": "tested", "model": "lightgbm_tuned_without_base", "method": "threshold_optimizer",
             "configuration": r["candidate"], "threshold": "randomised"}
        rows += [flags(dict(d), f) for f in FLOORS]
        front.append(d)
    keep = ["target", "pool", "model", "method", "configuration", "threshold", "accuracy", "recall_TPR", "precision",
            "f1", "balanced_accuracy", "worst_EO", "EO_age_group", "EO_race", "EO_gender", "TP", "TN", "FP", "FN"]
    d = pd.DataFrame(rows)[keep + ["ok_accuracy", "ok_balanced", "ok_EO", "meets_updated_rule", "ok_recall_30"]]
    d = d.sort_values(["target", "meets_updated_rule", "recall_TPR", "worst_EO"], ascending=[True, False, False, True])
    d.to_csv(OUT / "tables" / "all_candidates.csv", index=False)
    win = []
    for f in FLOORS:
        for pool in ("tested", "extended"):
            q = d[(d.target == f) & d.meets_updated_rule & (d.pool.eq("tested") if pool == "tested" else True)]
            win.append({"target": f, "search_pool": pool, "n_meeting_rule": len(q),
                        **(q.iloc[0].drop(["target", "pool"]).to_dict() if len(q) else {})})
    win = pd.DataFrame(win)
    for _, r in win.dropna(subset=["model"]).iterrows():    # winners re-computed with the project's metrics code
        sc = scores[r.model, r.method, r.configuration]
        o = R.report(y, sc, R.apply(json.loads(r.threshold), sc, val), val)[0]
        assert all(abs(o[k] - r[k]) < 1e-9 for k in ("TP", "FP", "accuracy", "f1", "worst_EO", "EO_age_group"))
    win.to_csv(OUT / "tables" / "winners.csv", index=False)
    lim.to_csv(OUT / "tables" / "accuracy_limits.csv", index=False)
    pd.DataFrame(strat).to_csv(OUT / "tables" / "age_threshold_strategies.csv", index=False)
    p = pd.DataFrame(front)
    p = p[p.balanced_accuracy >= MIN_BAL - 1e-9].reset_index(drop=True)
    for name, q in (("pareto_tested", p[p.pool == "tested"]), ("pareto_extended", p)):
        q = q.drop_duplicates(["TP", "FP", "worst_EO"])
        a = np.c_[-q.accuracy, -q.recall_TPR, np.ceil(q.worst_EO / 0.005 - 1e-9)]   # EO in steps of 0.005
        dom = np.array([((a <= x).all(1) & (a < x).any(1)).any() for x in a])
        q[~dom].drop_duplicates(["accuracy", "recall_TPR", "worst_EO"]).sort_values("accuracy")[keep[1:]].to_csv(
            OUT / "tables" / f"{name}.csv", index=False)
        print(name, len(q), "->", int((~dom).sum()))
    pd.set_option("display.width", 260, "display.max_columns", 40, "display.max_colwidth", 60)
    cols = ["target", "search_pool", "n_meeting_rule", "model", "method", "configuration", "threshold", "accuracy",
            "recall_TPR", "precision", "f1", "balanced_accuracy", "worst_EO", "TP", "FP"]
    print(win[cols].round(4).to_string(index=False))
    t = d[d.pool == "tested"]
    print(t.groupby(["target", "method"], sort=False).head(1)[["target", "method", "model", "configuration", "threshold",
          "accuracy", "recall_TPR", "balanced_accuracy", "worst_EO", "meets_updated_rule"]].round(3).to_string(index=False))
    st = pd.DataFrame(strat)
    print(st[["target", "strategy", "threshold", "accuracy", "recall_TPR", "worst_EO"]].round(4).to_string(index=False))
    print(lim.sort_values("max_accuracy_meeting_balanced_and_EO", ascending=False).drop(columns="configuration").head(12).round(4).to_string(index=False))


def run_stability(first, last):
    """Choose thresholds on one half of the validation patients, measure on the other half.
    The model is fixed (as in use); group membership of the EO is fixed too, so every
    strategy is measured on the same groups in every half."""
    val, y = load_val()
    groups = stable_groups(y, val)
    win = pd.read_csv(OUT / "tables" / "winners.csv").dropna(subset=["model"])
    lgb = "lightgbm_tuned_without_base"
    want = {(lgb, "none", "one threshold"), (lgb, "group_threshold", "one threshold per age group")} | \
        {(m, *x) for m in EXTRA for x in (("none", "one threshold"),
                                          ("group_threshold", "one threshold per age group"))} | \
        set(win[["model", "method", "configuration"]].itertuples(index=False, name=None))
    cands = [c for c in candidates(val) if (c[1], c[2], c[3]) in want]
    print([c[1:4] for c in cands])
    codes, pats = pd.factorize(val[C.PATIENT_ID])

    def rep(k):
        half = np.random.default_rng(C.SEED + k).permutation(len(pats)) % 2
        rows = []
        for side in (0, 1):
            a, b = half[codes] == side, half[codes] != side
            va, vb = val[a], val[b]
            for _, model, method, conf, s, per_age in cands:
                sa = Space(y[a], s[a], va, groups, per_age, amin=0.85)
                for f in FLOORS:
                    todo = {"updated rule": sa.rule(f)}
                    if per_age:
                        todo["rule with EO<=0.05"] = sa.rule(f, 0.05)
                    if model == lgb or not per_age:
                        todo["max recall, no EO limit"] = sa.pick(sa.ok(f), -sa.rec, sa.worst)
                        if per_age:
                            todo["min worst EO, recall budget"] = sa.budget(f, sa.worst)
                    for name, j in todo.items():
                        t = None if j is None else sa.thr(j)
                        row = dict(repeat=k, side=side, target=f, model=model, method=method, configuration=conf,
                                   strategy=name, feasible=t is not None)
                        if t is not None:
                            for lab, m, df in (("tune", a, va), ("held", b, vb)):
                                pred = R.apply(t, s[m], df)
                                o = metrics.classification_metrics(y[m], pred)
                                eo = {}
                                for at, gs in groups.items():
                                    v = df[at].astype(str).to_numpy()
                                    q = np.array([[pred[(v == g) & (y[m] == c)].mean() for g in gs] for c in (1, 0)])
                                    eo[at] = np.ptp(q, axis=1).max()
                                row |= {f"{lab}_accuracy": o["accuracy"], f"{lab}_recall": o["recall_TPR"],
                                        f"{lab}_balanced": o["balanced_accuracy"], f"{lab}_EO": max(eo.values()),
                                        f"{lab}_EO_age": eo["age_group"]}
                        rows.append(row)
        return rows
    with ThreadPoolExecutor(2) as ex:
        d = pd.DataFrame([r for x in ex.map(rep, range(first, last)) for r in x])
    d.to_csv(OUT / "tables" / f"stability_part_{first:02d}.csv", index=False)


def run_picks():
    """Fixed finalists on validation: patient bootstrap of their differences from LightGBM."""
    val, y = load_val()
    groups, sc = stable_groups(y, val), {c[1:4]: c[4] for c in candidates(val)}
    lgb, gt = "lightgbm_tuned_without_base", ("group_threshold", "one threshold per age group")
    opts = {"LightGBM": (lgb, 0.10)} | {m: (m, 0.05) for m in EXTRA}
    preds, rows = {}, []
    for name, (m, cap) in opts.items():
        s = sc[(m, *gt)]
        sp = Space(y, s, val, groups, True, amin=0.85)
        j = sp.rule(0.855, cap)
        preds[name] = R.apply(sp.thr(j), s, val)
        o = R.report(y, s, preds[name], val)[0]
        assert o["TP"] == sp.tp[j] and abs(o["worst_EO"] - sp.worst[j]) < 1e-9
        age = val["age_group"].astype(str).to_numpy()
        rows.append(sp.row(j, option=name, EO_cap=cap, roc_auc=o["roc_auc"], pr_auc=o["pr_auc"],
                           **{f"TP_{g}": int((preds[name][(age == g) & (y == 1)]).sum()) for g in AGES}))
    codes, pats = pd.factorize(val[C.PATIENT_ID])
    rng, diffs = np.random.default_rng(C.SEED), {m: [] for m in EXTRA}
    masks = [[val[a].astype(str).to_numpy() == g for g in gs] for a, gs in groups.items()]

    def stats(w, p):
        eo = max(np.ptp([(w * p)[m & (y == c)].sum() / w[m & (y == c)].sum() for m in ms]) for ms in masks for c in (1, 0))
        return np.array([(w * (p == y)).sum() / w.sum(), (w * p)[y == 1].sum() / w[y == 1].sum(), eo])
    for _ in range(500):
        w = np.bincount(rng.integers(0, len(pats), len(pats)), minlength=len(pats))[codes]
        ref = stats(w, preds["LightGBM"])
        for m in EXTRA:
            diffs[m].append(stats(w, preds[m]) - ref)
    for r in rows[1:]:
        x = np.array(diffs[r["option"]])
        for i, k in enumerate(("accuracy", "recall", "EO")):
            r[f"diff_{k}_low"], r[f"diff_{k}_high"] = np.percentile(x[:, i], [2.5, 97.5])
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "tables" / "finalists.csv", index=False)
    print(out.T.to_string())


def run_merge():
    parts = sorted((OUT / "tables").glob("stability_part_*.csv"))
    d = pd.concat(map(pd.read_csv, parts), ignore_index=True)
    d.to_csv(OUT / "tables" / "stability_split_half.csv", index=False)
    for x in parts:
        x.unlink()
    d["acc_ok"], d["acc85"], d["eo_ok"] = d.held_accuracy >= d.target, d.held_accuracy >= .85, d.held_EO <= MAX_EO
    g = d.groupby(["target", "model", "method", "strategy"], sort=False)
    f = d[d.feasible].groupby(["target", "model", "method", "strategy"], sort=False)
    out = pd.DataFrame({"halves": g.size(), "feasible": g.feasible.sum()}).join(
        f[["held_accuracy", "held_recall", "held_balanced", "tune_EO", "held_EO", "acc_ok", "acc85", "eo_ok"]].mean())
    out.reset_index().to_csv(OUT / "tables" / "stability_summary.csv", index=False)
    pd.set_option("display.width", 220)
    print(out.round(3).to_string())
    # paired: only halves in which both options exist (the earlier 5-fold means mixed fold sets)
    key, lgb = ["repeat", "side", "target"], "lightgbm_tuned_without_base"
    ref = d[(d.model == lgb) & (d.method == "none") & (d.strategy == "max recall, no EO limit") & d.feasible]
    alt = d[(d.method == "group_threshold") & d.feasible].merge(ref, on=key, suffixes=("", "_ref"))
    for k in ("held_EO", "held_recall", "held_accuracy"):
        alt[f"diff_{k}"] = alt[k] - alt[f"{k}_ref"]
    alt["lower_EO"] = alt.diff_held_EO < 0
    pair = alt.groupby(["target", "model", "strategy"], sort=False)[
        ["held_EO", "held_EO_ref", "diff_held_EO", "lower_EO", "diff_held_recall", "diff_held_accuracy"]].mean()
    pair.insert(0, "halves", alt.groupby(["target", "model", "strategy"], sort=False).size())
    pair.reset_index().to_csv(OUT / "tables" / "stability_paired_vs_one_threshold.csv", index=False)
    print(pair.round(3).to_string())
    # model against model: same strategy, same halves, LightGBM as the reference
    base = d[(d.model == lgb) & d.feasible]
    mm = d[(d.model != lgb) & d.feasible].merge(base, on=key + ["method", "strategy"], suffixes=("", "_ref"))
    for k in ("held_recall", "held_accuracy", "held_EO"):
        mm[f"diff_{k}"] = mm[k] - mm[f"{k}_ref"]
    mm["higher_recall"], mm["lower_EO"] = mm.diff_held_recall > 0, mm.diff_held_EO < 0
    g = mm.groupby(["target", "model", "method", "strategy"], sort=False)
    mm = g[["diff_held_recall", "diff_held_accuracy", "diff_held_EO", "higher_recall", "lower_EO"]].mean()
    mm.insert(0, "halves", g.size())
    mm.reset_index().to_csv(OUT / "tables" / "stability_paired_models.csv", index=False)
    print("MODELS\n" + mm.round(4).to_string())


if __name__ == "__main__":
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    {"search": run_search, "stability": run_stability, "merge": run_merge, "finalists": run_picks}[sys.argv[1]](*map(int, sys.argv[2:]))
