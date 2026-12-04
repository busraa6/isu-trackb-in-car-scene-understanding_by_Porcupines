"""ISU Track B evaluation infrastructure (no GPU required).

Modules:
- official: official starter kit functions (track_b_evaluator, evaluator_cli) from a single place
- data:     data loading and excluded-range guard
- splits:   fixed splits (reports/splits_v2.json)
- scoring:  scoring identical to the official score + real/synthetic, per-feature, confusion, estimated test score
- rules:    separate, switchable rules layer
- systems:  ISUSystem implementations (E0a majority class)
- runner:   running systems and the results table (reports/results.csv)
- loaders:  loader for the Kaggle baseline predictions.jsonl
"""
