"""Exact maximum accuracy under: balanced accuracy >= 0.55 and worst EO <= 0.10 (VALIDATION only).

    python scripts/12_max_accuracy.py exact            # exact optimum of every saved model
    python scripts/12_max_accuracy.py stability 0 20   # split-half repeats (can run in shards)
    python scripts/12_max_accuracy.py merge
    python scripts/12_max_accuracy.py finalists        # patient bootstrap of the fixed finalists
    python scripts/12_max_accuracy.py app              # finalists served by the unchanged application

The test split and cached test scores are never read. Writes only to outputs/max_accuracy/.

Why the search is exact (no threshold grid). Take any thresholds that satisfy the rule and raise each
one to the next positive patient's score: the same positives stay flagged and only negatives drop out,
so accuracy and balanced accuracy cannot fall and every TPR gap is unchanged. Hence the best
combination of positive-score thresholds under accuracy, balanced accuracy and the TPR gaps alone is
an upper bound; when it also satisfies the FPR gaps it is the true optimum (`proved` = True).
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
from readmission_fairness.threshold_search import Exact  # noqa: E402

_s = importlib.util.spec_from_file_location("sweep", Path(__file__).with_name("10_accuracy_sweep.py"))
W = importlib.util.module_from_spec(_s)
_s.loader.exec_module(W)
R, AGES = W.R, W.AGES
OUT = C.OUTPUT_DIR / "max_accuracy"
RULES = [(b, e) for b in (0.55, 0.555, 0.56) for e in (0.10, 0.05)]     # balanced-accuracy floor, EO cap


def measure(y, s, df, thr):
    r = R.report(y, s, R.apply(thr, s, df), df)[0]
    r["lift"] = r["precision"] / r["base_rate"]
    return r


COLS = ["accuracy", "recall_TPR", "precision", "f1", "balanced_accuracy", "worst_EO", "EO_age_group", "EO_race",
        "EO_gender", "TP", "TN", "FP", "FN", "roc_auc", "pr_auc", "lift"]


def run_exact():
    val, y = W.load_val()
    groups = W.stable_groups(y, val)

    def one(c):
        _, model, method, conf, s, per_age = c
        ex, rows = Exact(y, s, val, groups, per_age), []
        for b, e in RULES:
            j, proved = ex.best(b, e)
            row = dict(model=model, method=method, configuration=conf, balanced_floor=b, EO_cap=e,
                       examined=ex.examined, feasible=j is not None)
            if j is not None:
                t = ex.thr(j)
                o = measure(y, s, val, t)
                assert (o["TP"], o["FP"]) == (ex.tp[j], ex.fp[j]) and abs(o["worst_EO"] - ex.eo[j]) < 1e-9
                row |= {"proved": proved, "threshold": json.dumps(t), **{k: o[k] for k in COLS}}
            rows.append(row)
        return rows
    with ThreadPoolExecutor(3) as pool:
        d = pd.DataFrame([r for x in pool.map(one, W.candidates(val)) for r in x])
    d.to_csv(OUT / "tables" / "exact_maximum.csv", index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 60)
    print("dummy accuracy", (y == 0).mean(), "| proved:", d[d.feasible].proved.all(), "| examined:",
          d.drop_duplicates(["model", "method", "configuration"]).examined.sum())
    for (b, e), q in d[d.feasible].groupby(["balanced_floor", "EO_cap"]):
        print(b, e, "feasible", len(q))
        print(q.sort_values("accuracy", ascending=False).head(7)[["model", "method", "threshold", *COLS[:6], "TP", "FP"]]
              .round(4).to_string(index=False))


def run_stability(first, last):
    val, y = W.load_val()
    groups = W.stable_groups(y, val)
    d = pd.read_csv(OUT / "tables" / "exact_maximum.csv")
    d = d[d.feasible.astype(bool) & (d.method == "group_threshold")]
    keep = set(d[(d.balanced_floor == 0.55) & (d.EO_cap == 0.10)].nlargest(6, "accuracy").model) | \
        set(d[(d.balanced_floor == 0.56) & (d.EO_cap == 0.05)].nlargest(4, "accuracy").model) | \
        {"lightgbm_tuned_without_base"}
    cands = [c for c in W.candidates(val) if c[2] == "group_threshold" and c[1] in keep]
    codes, pats = pd.factorize(val[C.PATIENT_ID])

    def rep(k):
        half, rows = np.random.default_rng(C.SEED + k).permutation(len(pats)) % 2, []
        for side in (0, 1):
            a, b = half[codes] == side, half[codes] != side
            va, vb = val[a], val[b]
            for _, model, _, _, s, _ in cands:
                ex = Exact(y[a], s[a], va, groups, True)
                for floor, cap in RULES:
                    j, _ = ex.best(floor, cap)
                    row = dict(repeat=k, side=side, model=model, balanced_floor=floor, EO_cap=cap, feasible=j is not None)
                    if j is not None:
                        p = R.apply(ex.thr(j), s[b], vb)
                        o, eo = metrics.classification_metrics(y[b], p), 0
                        for at, gs in groups.items():
                            v = vb[at].astype(str).to_numpy()
                            for cls in (1, 0):
                                eo = max(eo, np.ptp([p[(v == g) & (y[b] == cls)].mean() for g in gs]))
                        row |= dict(tune_accuracy=ex.acc[j], held_accuracy=o["accuracy"], held_recall=o["recall_TPR"],
                                    held_balanced=o["balanced_accuracy"], held_EO=eo)
                    rows.append(row)
        return rows
    with ThreadPoolExecutor(2) as pool:
        out = pd.DataFrame([r for x in pool.map(rep, range(first, last)) for r in x])
    out.to_csv(OUT / "tables" / f"part_{first:02d}.csv", index=False)


def run_merge():
    parts = sorted((OUT / "tables").glob("part_*.csv"))
    d = pd.concat(map(pd.read_csv, parts), ignore_index=True)
    d.to_csv(OUT / "tables" / "stability_split_half.csv", index=False)
    for p in parts:
        p.unlink()
    d["acc85"], d["bal55"], d["eo10"] = d.held_accuracy >= .85, d.held_balanced >= .55, d.held_EO <= .10
    k = ["model", "balanced_floor", "EO_cap"]
    f = d[d.feasible].groupby(k)
    out = d.groupby(k).agg(halves=("feasible", "size"), feasible=("feasible", "sum")).join(
        f[["tune_accuracy", "held_accuracy", "held_recall", "held_balanced", "held_EO", "acc85", "bal55", "eo10"]].mean())
    out.reset_index().to_csv(OUT / "tables" / "stability_summary.csv", index=False)
    print(out.round(3).to_string())


def finalists():
    """Fixed options compared in the report: model, balanced-accuracy floor, EO cap (or fixed thresholds)."""
    d = pd.read_csv(OUT / "tables" / "exact_maximum.csv")
    d = d[d.feasible.astype(bool) & (d.method == "group_threshold")]
    out = {"active model": ("lightgbm_tuned_without_base", {"<30": 0.6, "30-60": 0.6, "60+": 0.59}),
           "previous recommendation (85.5%)": ("catboost_tuned_without_fe", {"<30": 0.54, "30-60": 0.455, "60+": 0.42})}
    for b, e in RULES:
        r = d[(d.balanced_floor == b) & (d.EO_cap == e)].nlargest(1, "accuracy").iloc[0]
        out[f"max accuracy, BA>={b}, EO<={e}"] = (r.model, json.loads(r.threshold))
        r = d[(d.balanced_floor == b) & (d.EO_cap == e) & (d.model == "catboost_tuned_without_fe")]
        if len(r) and out[f"max accuracy, BA>={b}, EO<={e}"][0] != "catboost_tuned_without_fe":
            out[f"max accuracy, BA>={b}, EO<={e} (CatBoost)"] = ("catboost_tuned_without_fe", json.loads(r.iloc[0].threshold))
    return out


def run_finalists():
    val, y = W.load_val()
    groups, sc = W.stable_groups(y, val), {c[1]: c[4] for c in W.candidates(val) if c[2] == "group_threshold"}
    codes, pats = pd.factorize(val[C.PATIENT_ID])
    age = val["age_group"].astype(str).to_numpy()
    masks = [[(val[a].astype(str).to_numpy() == g) & (y == c) for g in gs] for a, gs in groups.items() for c in (1, 0)]
    rng = np.random.default_rng(C.SEED)
    ws = [np.bincount(rng.integers(0, len(pats), len(pats)), minlength=len(pats))[codes] for _ in range(1000)]
    rows = []
    for name, (m, t) in finalists().items():
        p, o = R.apply(t, sc[m], val), measure(y, sc[m], val, t)
        b = np.array([[(w * (p == y)).sum() / w.sum(),
                       ((w * p)[y == 1].sum() / w[y == 1].sum() + 1 - (w * p)[y == 0].sum() / w[y == 0].sum()) / 2,
                       max(np.ptp([(w * p)[g].sum() / w[g].sum() for g in ms]) for ms in masks)] for w in ws])
        rows.append(dict(option=name, model=m, threshold=json.dumps(t), **{k: o[k] for k in COLS},
                         **{f"recall_{g}": p[(age == g) & (y == 1)].mean() for g in AGES},
                         **{f"TP_{g}": int(p[(age == g) & (y == 1)].sum()) for g in AGES},
                         p_accuracy_85=(b[:, 0] >= .85).mean(), p_balanced_55=(b[:, 1] >= .55).mean(),
                         p_EO_10=(b[:, 2] <= .10).mean(), EO_low=np.percentile(b[:, 2], 2.5),
                         EO_high=np.percentile(b[:, 2], 97.5)))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "tables" / "finalists.csv", index=False)
    print(out.set_index("option").T.to_string())


def package(model):
    """CatBoost pipelines are stored with prep = "passthrough" (a string), which the explanation
    service cannot call. An identity transformer in its place gives identical scores."""
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import FunctionTransformer
    if hasattr(model, "members"):
        model.members = {k: package(m) for k, m in model.members.items()}
        return model
    if model.named_steps["prep"] != "passthrough":
        return model
    new = Pipeline([("prep", FunctionTransformer()), ("clf", model.named_steps["clf"])])
    new.features_ = model.features_
    return new


def run_app():
    """Put a finalist in a temporary folder and serve it with the application code as it is."""
    from readmission_fairness import service
    from readmission_fairness.samples import SAMPLE_PATIENTS
    train, val, _ = data.split(data.load())
    done, res = set(), []
    todo = [(n, k, t, True) for n, (k, t) in finalists().items() if n != "active model"]
    for name, key, t, packaged in [(*todo[0][:3], False), *todo]:
        if (key, str(t), packaged) in done:
            continue
        done.add((key, str(t), packaged))
        raw = joblib.load(W.R.CACHE / f"{key}.joblib")["pipe"]
        ref = models.predict_proba(raw, val)
        pipe = package(raw) if packaged else raw
        tmp = OUT / "app_check"
        tmp.mkdir(exist_ok=True)
        feats = list(pipe.features_)
        joblib.dump({"pipeline": pipe, "features": feats, "input_schema": models.input_schema(train, feats),
                     "thresholds": {"threshold": t, "group_attribute": "age_group"}}, tmp / "final_model.joblib")
        sel = json.loads((C.TABLE_DIR / "selected_final_model.json").read_text())
        sel |= {"input_features": feats, "group_thresholds": t}
        (tmp / "selected.json").write_text(json.dumps(sel))
        old = service.SELECTION_FILE, C.MODEL_DIR
        try:
            service.SELECTION_FILE, C.MODEL_DIR = tmp / "selected.json", tmp
            pr = service.Predictor()
        finally:
            service.SELECTION_FILE, C.MODEL_DIR = old
        row = dict(option=name, model=key, identity_step=packaged, same_scores=bool(np.abs(models.predict_proba(pipe, val) - ref).max() < 1e-9))
        try:
            from readmission_fairness.webapp import create_app
            app = create_app(pr)
            app.testing = True
            cl, rec = app.test_client(), val.sample(200, random_state=0)
            expect = R.apply(t, models.predict_proba(pipe, rec), rec)
            asked = ["age"] + pr.numeric + pr.categorical
            got = [cl.post("/api/predict", json={k: (v.item() if hasattr(v, "item") else v) for k, v in r[asked].items()})
                   for _, r in rec.iterrows()]
            bad = [g.status_code for g in got if g.status_code != 200]
            flag = [g.get_json().get("flagged_high_risk") for g in got if g.status_code == 200]
            r = got[0].get_json()
            lo = np.log(r["probability"] / (1 - r["probability"]))
            tot = r["explanation"]["base_value_log_odds"] + sum(f["contribution"] for f in r["explanation"]["all_factors"])
            row |= dict(errors=len(bad), same_decisions=bool(not bad and (np.array(flag) == expect.astype(bool)).all()),
                        shap_adds_up=bool(abs(lo - tot) < 1e-4), form=cl.get("/predict").status_code, about=cl.get("/about").status_code,
                        samples=len(SAMPLE_PATIENTS), extra_inputs=[f for f in pr.numeric if f in C.ENGINEERED],
                        size_MB=round((tmp / "final_model.joblib").stat().st_size / 1e6, 1))
        except Exception as e:  # noqa: BLE001 - the report says why an option does not fit the app
            row |= dict(problem=f"{type(e).__name__}: {e}")
        res.append(row)
    for f in (OUT / "app_check").iterdir():
        f.unlink()
    (OUT / "app_check").rmdir()
    out = pd.DataFrame(res)
    out.to_csv(OUT / "tables" / "app_compatibility.csv", index=False)
    print(out.to_string())


if __name__ == "__main__":
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    {"exact": run_exact, "stability": run_stability, "merge": run_merge, "finalists": run_finalists,
     "app": run_app}[sys.argv[1]](*map(int, sys.argv[2:]))
