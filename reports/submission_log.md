# Track B submission log

All submissions go to PR [isu-challenge/Starterkit-ICSE-2027#16](https://github.com/isu-challenge/Starterkit-ICSE-2027/pull/16)
(team id `team-21`). Scores are the official evaluation on the hidden test set
(500 synthetic + 30 withheld real photos, NVIDIA L4). Full numbers: `reports/results.csv` (rows `SUB1`–`SUB11_official`).

## Leaderboard history

| Version | System | Accuracy | Real (30) | Synthetic (500) | Scene exact | s/image |
|---|---|---|---|---|---|---|
| v1 | DINOv2-small, 8 seat crops, sensor augmentation, real x20 | 98.43% | 96.66% | 98.51% | 72.1% | 0.053 |
| v2 | DINOv3-base + driver face/torso/lap crops | 98.93% | 97.91% | 98.98% | 80.0% | 0.091 |
| v3 | v2 + sensor augmentation | 99.08% | 98.54% | 99.10% | 83.0% | 0.091 |
| v4 | v1 + passenger face crops + extra synthetic data | 99.49% | 96.66% | 99.62% | 90.8% | 0.060 |
| v5 | v3 + passenger face crops + extra synthetic data | 99.71% | 98.33% | 99.78% | 94.2% | 0.108 |
| v6 | v5 + zero-shot SigLIP2 driver emotion | 99.74% | 98.96% | 99.78% | 94.7% | 0.134 |
| **v7** | **DINOv3 fine-tuned with LoRA + twin consistency, + the v6 driver-emotion module** | **100%** | **100%** | **100%** | **100%** | 0.134 |
| v7f | v7, GPU preprocessing (bit-exact Pillow resize) + fp16 DINOv3 | 100% | 100% | 100% | 100% | 0.057 |
| v9 | v7f + CUDA graphs + torch.compile | 100% | 100% | 100% | 100% | 0.044 |
| v11 | v7f + fp16 weight file + two-stage driver emotion | 100% | 100% | 100% | 100% | 0.049 |

s/image = mean predict() time after loading (`latency_seconds_mean`). The leaderboard column is
`runner_seconds_per_scene`, which also counts loading: v7f 0.076, v9 0.277 (compilation at load), v11 0.072.

The PR branch currently holds **v11** (fork commit `fa5d05f`): all 10,749 answers correct on the hidden set.
v7 was the first 100% (12 Nov); since then only speed has changed, never an answer (each speed version is checked
against v7f on all 5,030 labelled images before submitting). Several other teams also score 100%; the final ranking
breaks ties by time.

Wrong answers on the hidden set (real = 480 answers, synthetic = 10,269 answers):

| Version | Real | Synthetic |
|---|---|---|
| v1 | 16 | 153 |
| v2 | 10 | 105 |
| v3 | 7 | 92 |
| v4 | 16 | 39 |
| v5 | 8 | 23 |
| v6 | 5 | 23 |
| **v7** | **0** | **0** |

## Speed versions after v7 (17–22 Nov)

Every speed version must give exactly the v7f answers; it is benchmarked on a Kaggle T4 with torch 2.6 (the official
image's version) on all 5,030 labelled images (`scripts/bench_speed.py`, `bench_compile.py`, `bench_v10.py`).

- **v7f** (`submission/track_b_v7f/`): image decoding stays on the CPU, resizing and cropping run on the GPU with a
  bit-exact port of Pillow's resize, DINOv3 runs in fp16, one device-to-host copy per image. Same answers as v7.
- **v9** (`submission/track_b_v9/`): v7f + CUDA graphs + `torch.compile`. predict() -23% on the hidden set, but the
  ~2 min compilation at load is counted in the leaderboard time (0.277 s/scene), so it was dropped.
- **v11** (`submission/track_b_v11e/`, built from `submission/track_b_v11/`): the DINOv3 weights are stored in fp16
  (the values the model runs with) and loaded straight onto the GPU; the driver emotion is two-stage. A smaller-input
  SigLIP2 checkpoint (google/siglip2-so400m-patch16-256, same prompts, crop and threshold) scores every image; when
  its score is within 0.25 of the threshold, the v6 SigLIP2-384 module decides. Routing uses only the first model's
  own confidence, never whether an image looks real or synthetic; the band was fixed before the test. On T4: predict
  -30%, 0 answer differences on 5,030 images, 6/30 real photos and 0/5,000 renders reach the second stage. On the
  hidden set (L4) the gain was smaller: predict 0.0571 -> 0.0495 s, and the second vision tower adds ~1.8 s to loading.
- Rebuild v11: `scripts/build_emotion_variant.py --base submission/track_b_v11 --out submission/track_b_v11e
  --repo google/siglip2-so400m-patch16-256 --revision e8708ab72d125807e45b36fb7d4e0aacbb59f379 --as-fast --band 0.25`,
  then `scripts/check_submission.py`. Benchmarks: `notebooks/kaggle_v11_bench.ipynb` (Colab copy:
  `notebooks/colab_v11_bench.ipynb`); robustness of v11 against v7f under 14 perturbations:
  `scripts/bench_robust_v11.py`, `notebooks/kaggle_v11_robust.ipynb`.
- Robustness of v11 vs v7f (Kaggle T4; 30 real photos + 500 renders; clean, downscaled to 960x540, and 14
  perturbations; real photos perturbed at full resolution with scaled shift and blur):
  - **The cascade is never worse than v7f.** Cases where the first stage decided alone and was wrong while v7f was
    right: 0 in all 16 conditions. Driver-emotion errors in total: v11 46, v7f 48. Answers differ only under the 40 px
    shift (2 renders, in v11's favour).
  - The second stage runs more often as the input degrades (67/500 renders under the 40 px shift), as designed.
  - Weak points of both systems: real-photo driver emotion under blur (86.7%), noise (90%), JPEG q20 (93.3%) and
    plain downscaling (93.3%); the 40 px camera shift lowers synthetic accuracy to 98.3% (mostly the suitcase, then
    driver emotion). Light and colour changes have almost no effect.
  - Decision: v11 stays the final submission.

## What changed after v5

### v6: zero-shot driver emotion
The frozen DINOv3 heads missed most smiling real drivers. v6 keeps v5 and replaces only `driver_emotion` with
SigLIP2-so400m (google/siglip2-so400m-patch14-384, Apache-2.0) used zero-shot on a lower driver-face crop
(560,150,760,350 at 960x540, cut from the original resolution): "smiling" vs "neutral serious" prompts, fixed threshold 0.5,
nothing trained on our data. The SigLIP2 vision tower is bundled in fp16 (the first attempt, which downloaded it in the
Docker build, was rejected at build time). Folder: `submission/track_b_v6/`.

### v7: fine-tuned encoder with twin consistency
`scripts/train_lora_b.py`: DINOv3-base with LoRA (rank 16 on q/v/o/up/down of all 12 blocks, about 2.4 M trained
parameters, merged into the weights at export), one linear head per feature on the v5 crops (v5 head format, so
`system.py` is unchanged), heads initialised from the v5 recipe (step 0 reproduces it), real photos x20 with a light
sensor augmentation, synthetic sensor augmentation with p = 0.5, and a twin-consistency loss: each real photo's crop
features are pulled towards those of its synthetic twin (same labels; stop-gradient on the twin). 3 epochs.

5-fold CV on the folds of `src/isu/cvfolds.py`, compared answer by answer with the v5 recipe (`scripts/gate_v6.py`,
`reports/v7_gate_lora_cv.json`): real errors 16 -> 9, synthetic errors (4,970 scenes) 15 -> 1, mean accuracy under
14 perturbations 99.55% -> 99.84% (JPEG q20 97.6% -> 99.4%, 40 px camera shift 97.4% -> 98.4%). The twin distance fell
from about 0.17 to 0.01 in every fold. Adding SigLIP2 features to the frozen heads instead (`scripts/run_c_cv.py`)
gave real 16 -> 11 and synthetic 15 -> 6.

v7 = the final LoRA model (all 5,000 synthetic scenes + 30 real photos) inside the v6 package, so the driver emotion
still comes from the zero-shot SigLIP2 module. Folder: `submission/track_b_v7/` (model weights are not in git).

### Rebuild v7
1. Kaggle (T4 x2): `notebooks/kaggle_s0_data.ipynb` (data, CPU) -> `notebooks/kaggle_g_cv.ipynb` (v5-recipe CV and
   fold heads) -> `notebooks/kaggle_b_lora.ipynb` with `FOLDS = ["final"]` (about 1 h).
2. `scripts/assemble_v7.sh <b_results zip>`: puts the merged DINOv3 weights and heads into the v6 package and runs
   `scripts/check_submission.py` (network off, official pre-check, 70 images, comparison with v6).
3. `scripts/encrypt_v7.sh`: encrypts into the fork and commits (push separately).
The SigLIP2 vision weights of `submission/track_b_v6` and `track_b_v7` are recreated with
`SiglipVisionModel.from_pretrained("google/siglip2-so400m-patch14-384", revision="e8e48729...", config=<its vision_config>,
dtype=torch.float16).save_pretrained(...)` plus the image processor.

## What changed after v3

### 1. Where the synthetic errors were
The 146-image `val_syn` said 99.9% but the hidden synthetic set gave 98.5–99.1%, so `val_syn` was too small to show
the problem. A 5-fold CV over all 4,930 synthetic images (DINOv2-small features) gave 99.66% and showed that
**71% of all synthetic errors were `passenger_rear_right_emotion`** (90% accuracy), followed by the rear-right belt,
rear-left emotion and co-driver emotion. All other 23 features were ~100%.
- Rear-right emotion depends on head angle: 79% at −45°, 94% at 0°, 97% at +30° (face turned away from the camera).
- The rear-right seat crop is tall (316,71)–(460,401), so the face becomes tiny after resizing to 224x224, and the
  co-driver often covers it. HIGHWAY/URBAN backgrounds are harder (83–87%) than NATURE/COUNTRYSIDE (94–95%).
- Scenes with 3 passengers had a 20% scene-error rate, scenes without passengers 0%.

### 2. Passenger face crops
Three fixed crops at 960x540, resized to 224x224, added to the heads of their seat (same idea as the driver crops):

| Crop | Box | Used by |
|---|---|---|
| `rr_face` | (310, 65, 440, 195) | rear-right emotion, gender, safety belt, t-shirt colour |
| `rl_face` | (515, 65, 625, 175) | rear-left emotion, gender, safety belt, t-shirt colour |
| `cd_face` | (170, 110, 350, 290) | co-driver emotion, gender |

Synthetic 5-fold CV: 345 → 32 errors with DINOv2-small; passenger-feature errors 100 → 6 with DINOv3-base.
Real-photo CV is unchanged (the 30 public real photos have no passengers).

### 3. Extra synthetic data (~216 scenes)
- The current Hugging Face revision (`e9a8eb3`) contains `sample_00030–00059` only as **ordinary synthetic records**;
  the withheld real photos are not in this release (dataset card: "Another 30 paired scenes are withheld …
  these names now hold synthetic records again"). Checked: the images are byte-identical to extended `4030–4059`
  (md5 30/30), and the public real scenes are not copies of the synthetic scenes with the same index.
  **Revisions before 2026-10-26 do contain the withheld paired scenes and must never be downloaded.**
- The final models (v4, v5) are therefore trained on train_syn 4,784 + val_syn 146 + paired_syn 30 +
  extended 4030–4059 + extended 0030–0039 (re-renders) = 5,000 synthetic scenes, each clean + one augmented copy,
  plus the 30 real photos (weight 20). Experiments still keep `val_syn` and `paired_syn` held out.

### 4. v5 acceptance gate (Colab T4, `reports/v5_gate.json`: PASS)
H5 = the v5 recipe without `val_syn`/`paired_syn` in training, compared with the submitted v3 heads:

| Test | v3 | H5 |
|---|---|---|
| Passenger features, synthetic CV errors | 100 | 6 |
| val_syn clean | 99.83% | 100.00% |
| paired_syn | 96.86% | 96.86% |
| val_syn, mean of 14 perturbations | 99.15% | 99.55% |
| val_syn, JPEG q20 | 95.30% | 97.49% |

No test got worse.

## Files

| Path | What |
|---|---|
| `scripts/build_submission_v5.py` | Builds v5 on a GPU: 14-crop DINOv3 features (cached, resumable), acceptance gate, final heads, live check of `system.py`. `--quick` is a CPU dry run. |
| `notebooks/colab_build_v5.ipynb` | Colab notebook that runs the script end to end (needs a Hugging Face token with DINOv3 access as the secret `HF_TOKEN`). |
| `scripts/build_submission_v4.py` | Builds v4 on a CPU from the cached DINOv2-small features. |
| `submission/track_b_v5/` | v5 as submitted: `system.py` and `Dockerfile` unchanged from v3; new `heads.npz/heads.json` (14 crops). `model.safetensors` (343 MB) is not in git: `hf download facebook/dinov3-vitb16-pretrain-lvd1689m model.safetensors --local-dir submission/track_b_v5/weights/dinov3-vitb16` |
| `submission/track_b_v4/` | v4 as submitted (DINOv2 model is downloaded in the Docker build). |
| `reports/v5_gate.json` | Acceptance gate report of the v5 Colab run. |

Rebuild v5: run the notebook on a T4 (data ~25 min because of Hugging Face 429 rate limits, features ~45 min,
gate + training ~30–60 min), download `porcupines_v5.zip`, copy `heads.npz/heads.json` into
`submission/track_b_v5/weights/`, add `model.safetensors`, then encrypt with the starter kit's
`tools/encrypt_submission.py`. Lessons from the first run: the free Colab runtime has ~12 GB RAM (the training
step now builds each head's design matrix separately), and a disconnected run continues from `cache/v5` when the
same cell is rerun.
