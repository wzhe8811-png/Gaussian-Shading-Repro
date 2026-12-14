"""把 ModelScope 下载的 safetensors 权重转成 diffusers 0.19.3 能识别的标准 .bin。"""
import json
import torch
from safetensors.torch import load_file

BASE = "D:/信息安全技术/.cache/modelscope/stable-diffusion-2-1-base"

jobs = [
    (BASE + "/unet/diffusion_pytorch_model.fp16.safetensors",
     BASE + "/unet/diffusion_pytorch_model.bin"),
    (BASE + "/text_encoder/model.fp16.safetensors",
     BASE + "/text_encoder/pytorch_model.bin"),
    (BASE + "/vae/diffusion_pytorch_model.fp16.safetensors",
     BASE + "/vae/diffusion_pytorch_model.bin"),
]

for src, dst in jobs:
    sd = load_file(src)
    torch.save(sd, dst)
    import os
    print("CONVERTED", os.path.relpath(dst, BASE),
          round(os.path.getsize(dst) / 1e6, 1), "MB", len(sd), "tensors", flush=True)

# 恢复 model_index 版本（避免旧版本加载逻辑）
idx = BASE + "/model_index.json"
d = json.load(open(idx, encoding="utf-8"))
d["_diffusers_version"] = "0.19.3"
json.dump(d, open(idx, "w", encoding="utf-8"), indent=2)
print("model_index version -> 0.19.3", flush=True)
print("DONE", flush=True)
