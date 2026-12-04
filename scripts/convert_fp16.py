"""Store a DINOv3 weight file in float16, the precision the submission runs it in (used from v10 on).

Usage: python scripts/convert_fp16.py <model.safetensors (float32)> <output model.safetensors>
"""
import sys

import torch
from safetensors.torch import load_file, save_file

src, dst = sys.argv[1], sys.argv[2]
save_file({k: v.to(torch.float16).contiguous() for k, v in load_file(src).items()}, dst, metadata={"format": "pt"})
print(f"{dst}: float16 copy of {src}")
