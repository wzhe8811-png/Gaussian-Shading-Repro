"""
真阳性率（TPR）对照实验 —— 复现论文正样本 + 提供误报实验的对照组

思路：
  用一组通用英文 prompt（不依赖外部数据集，避免 HF 下载问题）
  调用 Gaussian Shading 的嵌入 + 提取流程：
    1. create_watermark_and_return_w() 生成带水印初始噪声
    2. pipeline 用该噪声生成图片
    3. 对生成图做 DDIM 反演
    4. 用同一个 watermark 对象的密钥解码 -> 正确率
  统计检测率（correct >= tau_onebit）和溯源率（correct >= tau_bits）。

这组结果与 test_fpr_real_photos.py 的误报结果对照：
  带水印图高检出 + 真实照片零误报 = 完整的检测器性能评估。
"""
import os
import json
import argparse
import numpy as np
import torch
from tqdm import tqdm

from inverse_stable_diffusion import InversableStableDiffusionPipeline
from diffusers import DPMSolverMultistepScheduler
from watermark import Gaussian_Shading_chacha
from image_utils import set_random_seed

os.environ.setdefault("HF_HOME", "D:/信息安全技术/.cache/huggingface")

# 通用 prompt（复现论文的标准 text-to-image 设定，不含任何哈工程主题）
PROMPTS = [
    "a photo of a cat sitting on a wooden chair",
    "a beautiful sunset over the ocean",
    "a red sports car on a city street at night",
    "a snowy mountain landscape under blue sky",
    "a cup of coffee on a table near a window",
    "an ancient castle surrounded by green forest",
    "a modern skyscraper in a busy downtown",
    "a yellow flower blooming in a garden",
    "a small boat floating on a calm lake",
    "a person riding a bicycle in a park",
]


def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[info] device={device}")

    scheduler = DPMSolverMultistepScheduler.from_pretrained(
        args.model_path, subfolder="scheduler")
    pipe = InversableStableDiffusionPipeline.from_pretrained(
        args.model_path, scheduler=scheduler, torch_dtype=torch.float16,
        safety_checker=None, feature_extractor=None,
    )
    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)

    text_embeddings = pipe.get_text_embedding("")  # 检测时不知道原 prompt

    results = []
    corrects = []
    tp_onebit = 0
    tp_bits = 0

    n = min(args.num, len(PROMPTS) * 20)
    for i in tqdm(range(n), desc="带水印图检测率测试"):
        prompt = PROMPTS[i % len(PROMPTS)]
        set_random_seed(i)

        wm = Gaussian_Shading_chacha(
            args.channel_copy, args.hw_copy, args.fpr, args.user_number)
        init_latents_w = wm.create_watermark_and_return_w()

        with torch.no_grad():
            out = pipe(
                prompt,
                num_images_per_prompt=1,
                guidance_scale=args.guidance_scale,
                num_inference_steps=args.inference_steps,
                height=512, width=512,
                latents=init_latents_w,
            )
            image_w = out.images[0]

        from torchvision import transforms
        tform = transforms.Compose([
            transforms.Resize(512), transforms.CenterCrop(512),
            transforms.ToTensor()])
        x = tform(image_w.convert("RGB")).unsqueeze(0).to(device).to(torch.float16)
        with torch.no_grad():
            latents = pipe.get_image_latents(x, sample=False)
            reversed_latents = pipe.forward_diffusion(
                latents=latents, text_embeddings=text_embeddings,
                guidance_scale=1, num_inference_steps=args.inversion_steps)

        correct = wm.eval_watermark(reversed_latents.detach().cpu())
        corrects.append(correct)
        hit_one = correct >= wm.tau_onebit
        hit_bits = correct >= wm.tau_bits
        tp_onebit += hit_one
        tp_bits += hit_bits
        results.append({
            "i": i, "prompt": prompt, "correct": round(correct, 5),
            "fp_onebit": bool(hit_one), "fp_bits": bool(hit_bits),
        })

    n = len(corrects)
    summary = {
        "method": "Gaussian Shading (CVPR 2024)",
        "experiment": "真阳性率：论文默认设定生成带水印图（通用prompt，非哈工程主题）",
        "num_images": n,
        "tau_onebit": wm.tau_onebit, "tau_bits": wm.tau_bits,
        "tpr_onebit": tp_onebit / n if n else 0,
        "tpr_bits": tp_bits / n if n else 0,
        "mean_correct": float(np.mean(corrects)) if n else 0,
        "std_correct": float(np.std(corrects)) if n else 0,
        "channel_copy": args.channel_copy, "hw_copy": args.hw_copy,
    }
    os.makedirs(args.output_dir, exist_ok=True)
    json.dump({"summary": summary, "results": results},
              open(os.path.join(args.output_dir, "tpr_results.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    print("\n========== 真阳性率测试结果 ==========")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", default="D:/信息安全技术/.cache/modelscope/stable-diffusion-2-1-base")
    p.add_argument("--output_dir", default="results/tpr")
    p.add_argument("--num", type=int, default=20)
    p.add_argument("--guidance_scale", type=float, default=7.5)
    p.add_argument("--inference_steps", type=int, default=50)
    p.add_argument("--inversion_steps", type=int, default=50)
    p.add_argument("--channel_copy", type=int, default=1)
    p.add_argument("--hw_copy", type=int, default=8)
    p.add_argument("--fpr", type=float, default=1e-6)
    p.add_argument("--user_number", type=int, default=1000000)
    main(p.parse_args())
