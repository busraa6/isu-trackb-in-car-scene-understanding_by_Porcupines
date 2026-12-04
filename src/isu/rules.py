"""Rules layer: separate from the model's raw output; every rule can be switched off.

The raw output and the rule-applied output are always reported separately (the runner writes them as two rows).
The rules are derived from the training labels; `check_rules_on_labels` verifies that they hold without
exception on the 5,000 training scenes.

Rules (applied in order):
1. canonicalize: map the value onto the vocabulary (upper case, space → _, True/False/None → YES/NO, single-element list; a multi-option list counts as missing,
   word-level spelling that matches a single candidate). A value that does not map counts as missing.
2. fill_missing: write the most frequent training value for every missing or invalid feature. Since null labels
   are not scored, answering never hurts; a missing answer counts as wrong.
3. baby_seat_excludes_codriver: baby_seat=YES → passenger_codriver=NO (the baby seat is always on the front passenger seat).
4. front_objects_need_empty_seat: if there is a front passenger or a baby seat, phone/colabottle/colacan_codriver_seat=NO.
5. suitcase_codriver_seat_needs_empty_seat: if the front seat is occupied, suitcase_location=CO_DRIVER_SEAT → REAR_SEAT.
6. clear_children_when_absent (OFF by default): if the parent is NO, sets its child features to None. It can never
   raise the score (null labels are not scored) and lowers it when the parent is wrong; only for cleaner product output.
"""
from .official import DEFAULT_IGNORED_FEATURES, comparable_features, normalize
from .systems import majority_values

DEFAULT_CONFIG = {
    "canonicalize": True,
    "fill_missing": True,
    "baby_seat_excludes_codriver": True,
    "front_objects_need_empty_seat": True,
    "suitcase_codriver_seat_needs_empty_seat": True,
    "clear_children_when_absent": False,
}

FRONT_OBJECTS = ("phone_codriver_seat", "colabottle_codriver_seat", "colacan_codriver_seat")
CHILDREN = {
    "passenger_codriver": ("passenger_codriver_gender", "passenger_codriver_tshirt_color",
                           "passenger_codriver_emotion", "codriver_safety_belt"),
    "passenger_rear_seat_left": ("passenger_rear_left_gender", "passenger_rear_left_tshirt_color",
                                 "passenger_rear_left_emotion", "passenger_rear_left_safety_belt"),
    "passenger_rear_seat_right": ("passenger_rear_right_gender", "passenger_rear_right_tshirt_color",
                                  "passenger_rear_right_emotion", "passenger_rear_right_safety_belt"),
    "phone_codriver_seat": ("phone_codriver_seat_color",),
    "suitcase": ("suitcase_color", "suitcase_location", "suitcase_pose"),
    "baby_seat": ("baby_seat_orientation", "baby"),
}
_BOOL = {"TRUE": "YES", "FALSE": "NO", "Y": "YES", "N": "NO", "1": "YES", "0": "NO",
         "NONE": "NO", "ABSENT": "NO", "NOT_PRESENT": "NO", "PRESENT": "YES"}


def label_vocabulary(labels):
    """Same logic as the official build_vocabulary, but takes a list of labels instead of scene triples."""
    vocab = {}
    for label in labels:
        for k, v in comparable_features(label, DEFAULT_IGNORED_FEATURES).items():
            vocab.setdefault(k, set()).add(normalize(v))
    return {k: sorted(v) for k, v in sorted(vocab.items())}


def canonical_value(value, allowed):
    """Maps the value onto an option in the vocabulary; None if it does not map."""
    if isinstance(value, list):
        # Multiple options (the VLM copied the option list) is an undecided answer → count as missing
        value = value[0] if len(value) == 1 else None
    if value is None:
        return None
    if isinstance(value, bool):
        value = "YES" if value else "NO"
    v = normalize(value).replace(" ", "_").replace("-", "_")
    if v in allowed:
        return v
    if v in _BOOL and _BOOL[v] in allowed:
        return _BOOL[v]
    # Word level: "REAR" → REAR_SEAT, "REAR_FACING_SEAT" → REAR_FACING; accepted if there is a single candidate
    tokens = set(v.split("_")) - {""}
    hits = [a for a in allowed if tokens and (tokens <= set(a.split("_")) or set(a.split("_")) <= tokens)]
    return hits[0] if len(hits) == 1 else None


class RuleLayer:
    def __init__(self, vocabulary, fallback, config=None):
        self.vocabulary = vocabulary
        self.fallback = fallback
        self.config = {**DEFAULT_CONFIG, **(config or {})}
        unknown = set(self.config) - set(DEFAULT_CONFIG)
        assert not unknown, f"unknown rule: {unknown}"

    @classmethod
    def from_labels(cls, train_labels, config=None):
        return cls(label_vocabulary(train_labels), majority_values(train_labels), config)

    def apply(self, prediction):
        """Returns (new prediction, {rule: number of features it changed}); the input is not modified."""
        p = dict(prediction) if isinstance(prediction, dict) else {}
        fired = {}

        def setv(rule, key, value):
            if p.get(key) != value:
                p[key] = value
                fired[rule] = fired.get(rule, 0) + 1

        c = self.config
        if c["canonicalize"]:
            for k, allowed in self.vocabulary.items():
                if k in p and p[k] is not None:
                    setv("canonicalize", k, canonical_value(p[k], allowed))
        if c["fill_missing"]:
            for k, v in self.fallback.items():
                if p.get(k) is None or normalize(p[k]) not in self.vocabulary[k]:
                    setv("fill_missing", k, v)
        baby = normalize(p.get("baby_seat")) == "YES"
        if c["baby_seat_excludes_codriver"] and baby:
            setv("baby_seat_excludes_codriver", "passenger_codriver", "NO")
        front_taken = baby or normalize(p.get("passenger_codriver")) == "YES"
        if c["front_objects_need_empty_seat"] and front_taken:
            for k in FRONT_OBJECTS:
                setv("front_objects_need_empty_seat", k, "NO")
        if (c["suitcase_codriver_seat_needs_empty_seat"] and front_taken
                and normalize(p.get("suitcase_location")) == "CO_DRIVER_SEAT"):
            setv("suitcase_codriver_seat_needs_empty_seat", "suitcase_location", "REAR_SEAT")
        if c["clear_children_when_absent"]:
            for parent, kids in CHILDREN.items():
                if normalize(p.get(parent)) == "NO":
                    for k in kids:
                        setv("clear_children_when_absent", k, None)
        return p, fired


def check_rules_on_labels(labels):
    """Counts how often the consistency rules are violated in the labels (all should be 0)."""
    n = lambda lab, k: normalize(lab.get(k))  # noqa: E731
    viol = {"baby_seat_excludes_codriver": 0, "front_objects_need_empty_seat": 0,
            "suitcase_codriver_seat_needs_empty_seat": 0, "children_null_when_parent_no": 0}
    for lab in labels:
        baby = n(lab, "baby_seat") == "YES"
        taken = baby or n(lab, "passenger_codriver") == "YES"
        viol["baby_seat_excludes_codriver"] += baby and n(lab, "passenger_codriver") == "YES"
        viol["front_objects_need_empty_seat"] += taken and any(n(lab, k) == "YES" for k in FRONT_OBJECTS)
        viol["suitcase_codriver_seat_needs_empty_seat"] += taken and n(lab, "suitcase_location") == "CO_DRIVER_SEAT"
        viol["children_null_when_parent_no"] += any(
            n(lab, p) == "NO" and any(lab.get(k) is not None for k in kids) for p, kids in CHILDREN.items())
    return viol


CONSISTENCY_RULES = ("baby_seat_excludes_codriver", "front_objects_need_empty_seat",
                     "suitcase_codriver_seat_needs_empty_seat")


def select_config(train_labels, predictions, scenes, ids):
    """Tries the consistency rules one by one; keeps on those that do not lower the score on the training-scene predictions.

    Only the predictions for training scenes (ids) are used; validation plays no part in the selection.
    canonicalize and fill_missing are always on (a missing/invalid answer counts as wrong anyway).
    """
    from .scoring import evaluate_predictions

    def acc(cfg):
        layer = RuleLayer.from_labels(train_labels, cfg)
        ruled = {i: layer.apply(predictions.get(i, {}))[0] for i in ids}
        return evaluate_predictions(ruled, scenes, ids)[1]["overall"]["accuracy"]

    cfg = {k: False for k in DEFAULT_CONFIG}
    cfg.update(canonicalize=True, fill_missing=True)
    base = acc(cfg)
    gains = {}
    for rule in CONSISTENCY_RULES:
        gains[rule] = acc({**cfg, rule: True}) - base
    cfg.update({rule: gains[rule] >= 0 for rule in CONSISTENCY_RULES})
    return cfg, gains
