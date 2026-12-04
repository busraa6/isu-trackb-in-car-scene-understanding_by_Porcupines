experiments/ - experiments X1-X6 and the build of submissions v2, v3 and v6

All experiments use the same pipeline: fixed crops -> frozen encoder -> one logistic regression per feature.
"E1-R" = real photos in training with weight 20, 5-fold grouped CV on the 30 public real photos
(a real photo and its synthetic twin are always in the same fold).

  x1_real2sim.py          X1  make real photos look synthetic (image filters, feature mean shift)  -> not used
  x2_encoders.py          X2  7 frozen encoders                                                    -> DINOv3-base
  x2b_combine.py          X2b two encoders concatenated                                            -> no gain
  x3_driver_crops.py      X3  extra face / torso / lap crops for the driver                        -> +1.2 points E1-R
  x4_yolo.py, x4_eval.py  X4  COCO YOLO11 phone detector                                           -> not used
  x5_garage.py            X5  synthetic twins of the garage photos in training
  x6_real_emotion.py      X6  driver emotion on real photos: expression models and zero-shot SigLIP2
  results/                write-ups (X*_RESULTS.txt) and json numbers; no real-photo images

  Real photos, E1-R CV: DINOv2-small 92.9% -> DINOv3-base 94.4% -> + driver crops 95.6%
  Real photos, synthetic-only training: 72.4% -> 85.4% -> 86.8%

Submissions v2/v3: submission/track_b_dinov3/, submission/track_b_dinov3_aug/
  system.py   11 crops (8 seat crops + face/torso/lap) -> DINOv3 ViT-B/16 -> 31 logistic heads -> rules
  weights/heads.npz + heads.json   built by experiments/submission_build/build_heads.py
  weights/dinov3-vitb16/           config + licence only; model.safetensors (343 MB) is not in git:
                                   hf download facebook/dinov3-vitb16-pretrain-lvd1689m model.safetensors

Run (from the repository root, with the starter kit and data in Starterkit-ICSE-2027/):
  python experiments/download_data.py                                           data
  python experiments/submission_build/build_heads.py --extract --fit --check    heads (CPU ~1.5 h, GPU minutes)
  python experiments/submission_build/local_eval.py <tmp_dir> cpu               official evaluator on val_syn + sample_00000
Feature caches go to experiments/cache/ (ignored by git).

Submission notes: SUBMISSION_V2.txt, SUBMISSION_V3.txt, SUBMISSION_V6.txt.
v7f agreement check: experiments/scripts/agree_v7f.py (v7 and v7f compared answer by answer on 206 images).
