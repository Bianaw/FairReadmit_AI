"""Exact threshold search on VALIDATION (no threshold grid).

Why it is exact. Take any thresholds that satisfy the rule and raise each one to the next
positive patient's score: the same positives stay flagged and only negatives drop out, so
accuracy and balanced accuracy cannot fall and every TPR gap is unchanged. Hence the best
combination of positive-score thresholds under accuracy, balanced accuracy and the TPR gaps
alone is an upper bound; when it also satisfies the FPR gaps it is the true optimum
(`proved` = True).
"""
from __future__ import annotations

import numpy as np

from . import config as C
from .metrics import is_stable

AGES = C.GROUP_ORDER["age_group"]


def stable_groups(y, df) -> dict[str, list[str]]:
    """Groups with enough positives and negatives, per audited attribute."""
    y, out = np.asarray(y).astype(int), {}
    for a in C.PROTECTED:
        g = df[a].astype(str).to_numpy()
        out[a] = [v for v in C.GROUP_ORDER[a] if (g == v).any()
                  and is_stable(int(y[g == v].sum()), int((1 - y[g == v]).sum()), v)]
    return out


class Exact:
    """All useful threshold combinations of one score: one threshold, or one per age group."""

    def __init__(self, y, s, df, groups, per_age, amin=C.MIN_ACCURACY, bmin=C.MIN_BALANCED_ACCURACY):
        y, s = np.asarray(y).astype(int), np.asarray(s, float)
        age = df["age_group"].astype(str).to_numpy()
        parts = [age == g for g in AGES] if per_age else [np.ones(len(y), bool)]
        self.per_age, self.P, self.N = per_age, int(y.sum()), int((y == 0).sum())
        cuts, right = [], []
        for m in parts:
            cut = np.r_[np.inf, np.unique(s[m & (y == 1)])[::-1]]
            cuts.append(cut)
            right.append(self.count(s[m & (y == 1)], cut) + (m & (y == 0)).sum()
                         - self.count(s[m & (y == 0)], cut))
        top = sum(c.max() for c in right)
        keep = [top - c.max() + c >= amin * len(y) - 1e-9 for c in right]
        self.cuts = [c[k] for c, k in zip(cuts, keep)]
        self.scores = [np.unique(s[m]) for m in parts]
        mesh = np.meshgrid(*[np.arange(len(c)) for c in self.cuts], indexing="ij")

        def total(mask, cls):
            t = 0
            for m, cut, i in zip(parts, self.cuts, mesh):
                t = t + self.count(s[mask & m & (y == cls)], cut)[i]
            return t
        every = np.ones(len(y), bool)
        tp, fp = total(every, 1), total(every, 0)
        acc, bal = (tp + self.N - fp) / len(y), (tp / self.P + 1 - fp / self.N) / 2
        ok = (acc >= amin - 1e-9) & (bal >= bmin - 1e-9)
        self.examined, self.idx = acc.size, [i[ok] for i in mesh]
        mesh = self.idx
        self.tp, self.fp, self.acc, self.bal = tp[ok], fp[ok], acc[ok], bal[ok]
        gap = {1: np.zeros(len(self.tp)), 0: np.zeros(len(self.tp))}
        for a, gs in groups.items():
            v = df[a].astype(str).to_numpy()
            for cls in gap:
                r = np.stack([total(v == g, cls) / ((v == g) & (y == cls)).sum() for g in gs])
                np.maximum(gap[cls], np.ptp(r, axis=0), out=gap[cls])
        self.tpr_gap, self.eo = gap[1], np.maximum(gap[1], gap[0])

    @staticmethod
    def count(values, cut):
        v = np.sort(values)
        return len(v) - np.searchsorted(v, cut)

    def best(self, bal, eo):
        """(index, proved) of the most accurate option; ties -> higher recall, then lower EO."""
        m = np.flatnonzero((self.bal >= bal - 1e-9) & (self.eo <= eo + 1e-9))
        if not len(m):
            return None, False
        j = m[np.lexsort((self.eo[m], -self.tp[m], -np.round(self.acc[m], 9)))[0]]
        bound = self.acc[(self.bal >= bal - 1e-9) & (self.tpr_gap <= eo + 1e-9)].max()
        return j, bool(abs(bound - self.acc[j]) < 1e-9)

    def thr(self, j):
        """Mid-way to the next lower score of the group: same decisions, not glued to one patient."""
        out = []
        for i, cut, sc in zip(self.idx, self.cuts, self.scores):
            t = cut[i[j]]
            if np.isinf(t):
                out.append(1.01)
                continue
            k = np.searchsorted(sc, t)
            mid = (sc[k - 1] + t) / 2 if k else t
            r = next((round(mid, d) for d in range(3, 9)
                      if (k == 0 or sc[k - 1] < round(mid, d)) and round(mid, d) <= t), mid)
            out.append(float(r))
        return dict(zip(AGES, out)) if self.per_age else out[0]
