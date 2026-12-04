FROM isu-challenge-base

# torch.compile (TorchInductor/Triton) builds its GPU kernels when the model is loaded and needs a C compiler for
# Triton's launcher; the runtime base image has none. Without it system.py falls back to the uncompiled path.
USER root
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev && rm -rf /var/lib/apt/lists/*

# All weights (DINOv3, SigLIP2 vision tower, classifier heads) are files of this folder (weights/),
# read from /submission at run time, so the evaluation needs no network access.
