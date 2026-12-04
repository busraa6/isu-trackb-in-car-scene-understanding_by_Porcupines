"""Confidence values: calibration measurement (ECE), temperature scaling and the accuracy–coverage curve.

Confidence = probability of the selected class. Temperature scaling (T > 1 lowers confidence) does not change the
argmax, so it does not affect accuracy; it only improves the agreement of confidence with actual accuracy. For the
real domain, T is selected in 5-fold CV on the real photos of the training folds.
"""
import numpy as np

from .official import DEFAULT_IGNORED_FEATURES, comparable_features, normalize

T_GRID = np.round(np.exp(np.linspace(np.log(0.25), np.log(8.0), 61)), 4)


def scaled_confidence(p, temperature=1.0):
    """Probability matrix [N, k] → temperature-scaled maximum probability [N]."""
    if p.shape[1] == 1:
        return np.ones(len(p))
    logp = np.log(np.clip(p, 1e-12, 1)) / temperature
    logp -= logp.max(1, keepdims=True)
    q = np.exp(logp)
    return (q / q.sum(1, keepdims=True)).max(1)


def collect(proba, ids, scenes):
    """Probability row, true class index and feature name for every scored (image, feature) pair."""
    P, Y, F = [], [], []
    exp = {i: comparable_features(scenes[i].label, DEFAULT_IGNORED_FEATURES) for i in ids}
    for f, (classes, p) in proba.items():
        if len(classes) < 2:
            continue
        for k, i in enumerate(ids):
            if f in exp[i] and normalize(exp[i][f]) in classes:
                P.append(p[k])
                Y.append(classes.index(normalize(exp[i][f])))
                F.append(f)
    return P, np.array(Y), np.array(F)


def _nll(P, Y, T):
    tot = 0.0
    for p, y in zip(P, Y):
        lp = np.log(np.clip(p, 1e-12, 1)) / T
        lp -= np.log(np.exp(lp - lp.max()).sum()) + lp.max()
        tot -= lp[y]
    return tot / max(len(Y), 1)


def fit_temperature(P, Y):
    return float(min(T_GRID, key=lambda t: _nll(P, Y, t)))


def conf_and_correct(P, Y, T=1.0):
    conf = np.array([scaled_confidence(p[None], T)[0] for p in P])
    ok = np.array([int(np.argmax(p)) == y for p, y in zip(P, Y)])
    return conf, ok


def ece(conf, ok, n_bins=10):
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for a, b in zip(bins[:-1], bins[1:]):
        m = (conf > a) & (conf <= b)
        if m.any():
            e += m.mean() * abs(conf[m].mean() - ok[m].mean())
    return float(e)


def risk_coverage(conf, ok, thresholds=(0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 0.999)):
    """Share (coverage) and accuracy of the answers above each threshold; below the threshold = the part sent to the cascade."""
    out = []
    for t in thresholds:
        m = conf >= t
        out.append({"threshold": t, "coverage": float(m.mean()),
                    "accuracy_above": float(ok[m].mean()) if m.any() else None,
                    "accuracy_below": float(ok[~m].mean()) if (~m).any() else None})
    return out


def summary(conf, ok):
    return {"n": int(len(ok)), "accuracy": float(ok.mean()), "mean_confidence": float(conf.mean()),
            "ece": ece(conf, ok), "risk_coverage": risk_coverage(conf, ok)}
