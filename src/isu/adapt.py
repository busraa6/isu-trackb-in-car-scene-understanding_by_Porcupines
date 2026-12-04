"""E1-R: domain adaptation for the real-photo gap (30 real photos, 5-fold grouped CV).

All methods run on top of the E1 probe (trained on train_syn only) and apply only to real-domain inputs;
synthetic inputs are unchanged (at test time the domain is told apart by image size: real 1920x1080, synthetic 960x540).

Feature-space alignments (no labels, images only):
- shift_unpaired: (synthetic training mean − real mean) is added to the real crop features
- shift_paired:   the same shift, computed only from paired twins (synthetic twin − real)
- coral_paired:   per-dimension mean + std matching (diagonal CORAL), from paired twins
Label-based:
- calibrate:      real-domain logit shift for binary features, selected on the real labels of the training folds
- reweight:       the probe is retrained on train_syn + the (weighted) real photos of the training folds
- real_prior:     majority class of the real labels (a reference, only to measure the value of the prior)
"""
from collections import Counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .official import DEFAULT_IGNORED_FEATURES, SCORED_FEATURES, comparable_features, normalize
from .probe import design

BIAS_GRID = np.round(np.arange(-6, 6.01, 0.5), 2)


def shift_unpaired(real_tr, sim_pool):
    return sim_pool.mean(0) - real_tr.mean(0)


def shift_paired(real_tr, sim_twin_tr):
    return (sim_twin_tr - real_tr).mean(0)


def coral_paired(real_tr, sim_twin_tr, eps=1e-3):
    mu_r, mu_s = real_tr.mean(0), sim_twin_tr.mean(0)
    sd_r, sd_s = real_tr.std(0) + eps, sim_twin_tr.std(0) + eps
    return lambda x: (x - mu_r) / sd_r * sd_s + mu_s


def _expected(labels):
    return [comparable_features(lab, DEFAULT_IGNORED_FEATURES) for lab in labels]


def predict_with_bias(probe, feats, ids, bias=None):
    """Probe prediction; bias = {feature: value added to the logit of the second class}."""
    bias = bias or {}
    proba = probe.predict_proba(feats)
    preds = {i: {} for i in ids}
    for f, (classes, p) in proba.items():
        if len(classes) == 2 and f in bias:
            logit = np.log(p[:, 1] + 1e-9) - np.log(p[:, 0] + 1e-9) + bias[f]
            idx = (logit > 0).astype(int)
        else:
            idx = p.argmax(1)
        for i, k in zip(ids, idx):
            preds[i][f] = classes[int(k)]
    return preds, proba


def fit_bias(probe, feats, labels):
    """Real-domain logit shift per binary feature (the most correct answers; ties go to the smallest |b|)."""
    proba = probe.predict_proba(feats)
    exp = _expected(labels)
    bias = {}
    for f, (classes, p) in proba.items():
        if len(classes) != 2:
            continue
        m = np.array([f in e for e in exp])
        if not m.any():
            continue
        y = np.array([normalize(e[f]) == classes[1] for e in np.array(exp, dtype=object)[m]])
        logit = np.log(p[m, 1] + 1e-9) - np.log(p[m, 0] + 1e-9)
        scores = [((logit + b > 0) == y).mean() for b in BIAS_GRID]
        best = max(range(len(BIAS_GRID)), key=lambda k: (scores[k], -abs(BIAS_GRID[k])))
        bias[f] = float(BIAS_GRID[best])
    return bias


def real_prior(labels):
    exp = _expected(labels)
    out = {}
    for f in SCORED_FEATURES:
        c = Counter(normalize(e[f]) for e in exp if f in e)
        if c:
            out[f] = min(c, key=lambda v: (-c[v], v))
    return out


def refit_weighted(probe, X_syn, labels_syn, X_real, labels_real, weight):
    """Retrains the probe with the selected C values on train_syn + weighted real photos (returns a new copy)."""
    import copy
    new = copy.copy(probe)
    new.models = dict(probe.models)
    X_all = np.concatenate([X_syn, X_real])
    exp = _expected(list(labels_syn) + list(labels_real))
    w_all = np.r_[np.ones(len(X_syn)), np.full(len(X_real), float(weight))]
    for f, clf_old in probe.models.items():
        m = np.array([f in e for e in exp])
        y = np.array([normalize(e[f]) if f in e else "" for e in exp])
        X = design(X_all, probe.crop_names, f, probe.mode)
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=probe.chosen_c[f], max_iter=3000,
                                                                 random_state=probe.seed))
        new.models[f] = clf.fit(X[m], y[m], logisticregression__sample_weight=w_all[m])
    return new
