"""E1: per-feature linear classifier (linear probe) on frozen crop features.

Each feature is trained on the concatenated features of its relevant crops (mapped) or of all crops (all).
Only training samples with a non-null label are used (null is not scored, so it is masked).
C is selected on a fixed held-out part of train_syn, then the model is retrained on all of train_syn;
the validation sets are never used for selection.
"""
import random

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .official import DEFAULT_IGNORED_FEATURES, SCORED_FEATURES, comparable_features, normalize

_DRIVER = ["driver", "full"]
_CODRIVER = ["codriver", "full"]
FEATURE_CROPS = {
    "driver_gender": _DRIVER, "driver_tshirt_color": _DRIVER, "driver_emotion": _DRIVER,
    "driver_safety_belt": _DRIVER, "driver_phone": ["driver", "driver_phone", "full"],
    "passenger_codriver": _CODRIVER, "passenger_codriver_gender": _CODRIVER,
    "passenger_codriver_tshirt_color": _CODRIVER, "passenger_codriver_emotion": _CODRIVER,
    "codriver_safety_belt": _CODRIVER,
    "baby_seat": _CODRIVER, "baby_seat_orientation": _CODRIVER, "baby": _CODRIVER,
    "phone_codriver_seat": ["front_objects", "codriver", "full"],
    "phone_codriver_seat_color": ["front_objects", "codriver", "full"],
    "colabottle_codriver_seat": ["front_objects", "codriver", "full"],
    "colacan_codriver_seat": ["front_objects", "codriver", "full"],
    "suitcase": ["suitcase", "rear_left", "rear_right", "codriver", "full"],
    "suitcase_color": ["suitcase", "rear_left", "rear_right", "codriver", "full"],
    "suitcase_location": ["suitcase", "rear_left", "rear_right", "codriver", "full"],
    "suitcase_pose": ["suitcase", "rear_left", "rear_right", "codriver", "full"],
}
for _side in ("left", "right"):
    _c = [f"rear_{_side}", "full"]
    FEATURE_CROPS[f"passenger_rear_seat_{_side}"] = _c
    for _f in ("gender", "tshirt_color", "emotion", "safety_belt"):
        FEATURE_CROPS[f"passenger_rear_{_side}_{_f}"] = _c
assert set(FEATURE_CROPS) == set(SCORED_FEATURES)

C_GRID = (0.01, 0.1, 1.0)


def design(feats, crop_names, feature, mode):
    names = crop_names if mode == "all" else FEATURE_CROPS[feature]
    idx = [crop_names.index(n) for n in names]
    return feats[:, idx].reshape(len(feats), -1)


def _fit(X, y, C, seed):
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, random_state=seed))
    return clf.fit(X, y)


class LinearProbe:
    def __init__(self, mode="mapped", c_grid=C_GRID, holdout=0.15, seed=2026):
        self.mode, self.c_grid, self.holdout, self.seed = mode, c_grid, holdout, seed
        self.models, self.constant, self.chosen_c, self.holdout_acc = {}, {}, {}, {}

    def fit(self, feats, crop_names, labels):
        self.crop_names = crop_names
        expected = [comparable_features(lab, DEFAULT_IGNORED_FEATURES) for lab in labels]
        rng = random.Random(self.seed)
        is_hold = np.array([rng.random() < self.holdout for _ in labels])
        for f in SCORED_FEATURES:
            m = np.array([f in e for e in expected])
            y = np.array([normalize(e[f]) if f in e else "" for e in expected])
            classes = sorted(set(y[m]))
            if len(classes) == 1:
                self.constant[f] = classes[0]
                continue
            X = design(feats, crop_names, f, self.mode)
            tr, ho = m & ~is_hold, m & is_hold
            scores = {}
            for C in self.c_grid:
                scores[C] = (_fit(X[tr], y[tr], C, self.seed).predict(X[ho]) == y[ho]).mean()
            best = max(self.c_grid, key=lambda c: (scores[c], -c))
            self.chosen_c[f], self.holdout_acc[f] = best, float(scores[best])
            self.models[f] = _fit(X[m], y[m], best, self.seed)
            print(f"  {f:34s} n={m.sum():5d} C={best:<5} holdout acc={scores[best]:.3f}", flush=True)
        return self

    def predict_proba(self, feats):
        """{feature: (classes, probability matrix [N, k])}"""
        out = {}
        for f in SCORED_FEATURES:
            if f in self.constant:
                out[f] = ([self.constant[f]], np.ones((len(feats), 1)))
            else:
                clf = self.models[f]
                out[f] = ([str(c) for c in clf.classes_], clf.predict_proba(design(feats, self.crop_names, f, self.mode)))
        return out

    def predict(self, feats, ids):
        proba = self.predict_proba(feats)
        preds = {i: {} for i in ids}
        for f, (classes, p) in proba.items():
            for i, row in zip(ids, p):
                preds[i][f] = classes[int(row.argmax())]
        return preds, proba

    def predict_with_confidence(self, feats, ids, temperature=1.0):
        """(predictions, confidences): confidence = probability of the selected class. Temperature changes only the confidence, not the answer.

        Confidence is not part of the challenge JSON; it is kept inside the system for cascade decisions and evaluation reports.
        """
        from .confidence import scaled_confidence
        preds, proba = self.predict(feats, ids)
        conf = {i: {} for i in ids}
        for f, (classes, p) in proba.items():
            c = scaled_confidence(p, temperature)
            for i, v in zip(ids, c):
                conf[i][f] = float(v)
        return preds, conf
