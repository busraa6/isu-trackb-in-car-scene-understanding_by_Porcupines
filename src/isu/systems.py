"""ISUSystem implementations (official interface: predict, name, set_prompt)."""
from collections import Counter

from .official import DEFAULT_IGNORED_FEATURES, ISUSystem, comparable_features, normalize


def majority_values(labels, ignored=DEFAULT_IGNORED_FEATURES):
    """Most frequent value among the non-null labels of each feature (ties go to the alphabetically first)."""
    counts = {}
    for label in labels:
        for k, v in comparable_features(label, ignored).items():
            counts.setdefault(k, Counter())[normalize(v)] += 1
    return {k: min(c, key=lambda v: (-c[v], v)) for k, c in sorted(counts.items())}


class MajorityISUSystem(ISUSystem):
    """E0a: answers every feature with the most frequent training class, without looking at the image."""

    def __init__(self, train_labels, ignored=DEFAULT_IGNORED_FEATURES):
        self.answer = majority_values(train_labels, ignored)
        self.prompt = None

    def set_prompt(self, prompt):
        self.prompt = prompt

    def name(self):
        return "majority-class"

    def predict(self, image):
        return dict(self.answer)
