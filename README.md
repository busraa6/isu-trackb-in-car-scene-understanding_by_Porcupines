# Fixed Crops and a Twin-Consistent DINOv3 for In-Cabin Scene Understanding

Code of team Porcupines (team-21) for Track B of the [ISU-Challenge](https://isu-challenge.github.io/)
(ICSE 2027 Competition Track). Authors: Büşra Şahin, Sude Dilay Tunç, Faik Boray Tek (Istanbul Technical University).

The system reads 31 attributes of the occupants and objects in a car cabin from one image. It cuts the image into
14 fixed crops, encodes them with a DINOv3 ViT-B/16 encoder fine-tuned with LoRA, and answers each attribute with a
linear classifier. Driver emotion is decided zero-shot by SigLIP2, and a small rule layer keeps the answers
consistent.

| Final submission (v11), hidden test set, NVIDIA L4 | |
|---|---|
| Feature accuracy | 100% (10,749 / 10,749 answers; 30 real + 500 synthetic scenes) |
| Scene exact match | 100% |
| Mean `predict()` time | 49.5 ms per image |

![System architecture](docs/img/architecture.png)

![The 14 fixed crops on a public synthetic scene](docs/img/crops.png)

## Submissions

| Version | Change | Accuracy | Real | Synthetic | Exact match | ms / image |
|---|---|---|---|---|---|---|
| v1 | DINOv2-small, 8 seat crops, real photos ×20, sensor augmentation | 98.43% | 96.66% | 98.51% | 72.1% | 53 |
| v2 | DINOv3-base + driver face/torso/lap crops | 98.93% | 97.91% | 98.98% | 80.0% | 91 |
| v3 | v2 + sensor augmentation | 99.08% | 98.54% | 99.10% | 83.0% | 91 |
| v4 | v1 + passenger face crops + more synthetic data | 99.49% | 96.66% | 99.62% | 90.8% | 60 |
| v5 | v3 + passenger face crops + more synthetic data | 99.71% | 98.33% | 99.78% | 94.2% | 108 |
| v6 | v5 + zero-shot SigLIP2 driver emotion | 99.74% | 98.96% | 99.78% | 94.7% | 134 |
| v7 | v6 + DINOv3 fine-tuned with LoRA and twin consistency | 100% | 100% | 100% | 100% | 134 |
| v7f | v7 + exact GPU resize + fp16 DINOv3 | 100% | 100% | 100% | 100% | 57 |
| v9 | v7f + CUDA graphs + `torch.compile` | 100% | 100% | 100% | 100% | 44 |
| v11 | v7f + fp16 weight file + two-stage driver emotion | 100% | 100% | 100% | 100% | 50 |

v9 had the fastest `predict()`, but its compilation at start-up raised the total time per scene (which includes
loading) from 0.076 s to 0.277 s, so v11 is the final version. Every speed version gives the same answers as v7.
Development results and robustness tests: [`reports/submission_log.md`](reports/submission_log.md);
all measured numbers: [`reports/results.csv`](reports/results.csv).

## Repository layout

| Path | Contents |
|---|---|
| `submission/track_b_v11e/` | Final submission: `system.py`, `Dockerfile`, classifier heads, prompt embeddings and configs |
| `submission/track_b_v*/` | Earlier submitted packages (same layout) |
| `src/isu/` | Library: data loading with leak protection, official scoring, splits and CV folds, crops, rules, perturbations |
| `scripts/` | Experiments, CV, LoRA training (`train_lora_b.py`), acceptance gate (`gate_v6.py`), package build and checks, benchmarks |
| `notebooks/` | Kaggle and Colab notebooks for the GPU jobs |
| `experiments/` | Experiments X1–X6 (real-to-synthetic filters, encoders, driver crops, YOLO, garage twins, zero-shot emotion) and the v2/v3/v6 build notes |
| `reports/` | Fixed splits, CV and gate reports, results table, submission log |
| `tests/` | Unit tests of the library |

## Reproducing the final system

1. **Environment.** Python 3.12 and `pip install -r requirements.txt` (`torch`, `transformers>=4.57,<5`,
   `scikit-learn`, `safetensors`, `pillow`, `numpy`, `pandas`, `huggingface_hub`, `joblib`). Run the library tests with
   `python tests/test_isu.py` after fetching the data (step 2). Clone the official [starter kit](https://github.com/isu-challenge/Starterkit-ICSE-2027) into
   `Starterkit-ICSE-2027/`; the scoring code is imported from there unchanged.
2. **Data.** `ISU-Test/isu-challenge-dataset` at revision `e9a8eb3` (`scripts/fetch_data.py`). Revisions published
   before 2026-10-26 still contain the withheld real test scenes and must not be used.
3. **Encoder and heads (v7).** On Kaggle (2× T4): `notebooks/kaggle_s0_data.ipynb` (data), `kaggle_g_cv.ipynb`
   (frozen-encoder 5-fold CV and fold heads), then `kaggle_b_lora.ipynb` with `FOLDS = ["final"]` (about 1 hour).
   The base encoder is `facebook/dinov3-vitb16-pretrain-lvd1689m` (gated on Hugging Face). Seed 2026 everywhere.
   `scripts/assemble_v7.sh <results zip>` puts the merged encoder and heads into a v7 package.
4. **Final package (v11).** Store the merged encoder in float16 in `submission/track_b_v11/weights/dinov3-vitb16/`
   with `scripts/convert_fp16.py`, export the SigLIP2 vision tower `google/siglip2-so400m-patch14-384`
   (revision `e8e48729`) as described in `reports/submission_log.md`, and add the first-stage model with
   `scripts/build_emotion_variant.py --base submission/track_b_v11 --out submission/track_b_v11e --repo
   google/siglip2-so400m-patch16-256 --revision e8708ab72d125807e45b36fb7d4e0aacbb59f379 --as-fast --band 0.25`.
5. **Check.** `scripts/check_submission.py <package>` runs the package without network access and with the
   official pre-check; `scripts/bench_speed.py` and `scripts/bench_robust_v11.py` compare versions answer by answer.

Model weights (`*.safetensors`) are not stored in this repository because of their size and licences
(DINOv3 License, Apache-2.0 for SigLIP2); the steps above rebuild them.

## Data use

Only the published dataset was used: about 5,000 synthetic scenes and the 30 public real photos with their
synthetic twins. Extended scenes that copy or re-render base scenes are excluded from evaluation (`src/isu/data.py`).
No image of a real person is stored in this repository; figures show synthetic scenes only.
