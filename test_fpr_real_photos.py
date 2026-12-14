"""
误报率（False Positive Rate）测试 —— 本人在 Gaussian Shading 复现基础上的增量实验

思路：
  论文只在合成高斯噪声下从理论上给出检测阈值 τ（保证随机噪声的误报率 <= 设定 FPR）。
  但真实场景中，检测器面对的是"从未嵌入过水印的真实照片"。
  本实验用哈尔滨工程大学官网公开的真实照片作为负样本，
  检验检测器会不会把普通照片误判为"含水印"，并统计经验误报率。

方法：
  1. 真实照片 -> VAE 编码 -> DDIM 反演（forward diffusion）-> 反演 latent
  2. 用一个随机的水印/密钥去解码（真实照片不含水印，密钥与水印无关）
  3. 计算解码比特与水印的匹配率 correct
  4. correct >= tau_onebit 判为"检出单比特水印"，>= tau_bits 判为"溯源成功"
  5. 统计 N 张照片、M 组随机密钥下的误报次数 / 总次数 = 经验 FPR

注意：
  - 真实照片不是模型生成的，DDIM 反演对其只是近似，但其 latent 符号仍近似随机，
    因此匹配率应服从论文假设的二项分布，误报率应接近设定 FPR（1e-6 量级，即几乎为 0）。
  - 若经验 FPR 显著高于理论值，说明论文阈值在真实图像分布上偏乐观。
"""
import os
import sys
import json
import argparse
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from scipy.stats import binomtest

from inverse_stable_diffusion import InversableStableDiffusionPipeline
from diffusers import DPMSolverMultistepScheduler
from watermark import Gaussian_Shading_chacha
from torchvision import transforms

os.environ.setdefault("HF_HOME", "D:/信息安全技术/.cache/huggingface")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")


def load_photos(manifest_path, max_num, min_size=512):
    manifest = json.load(open(manifest_path, encoding="utf-8"))
    photos = []
    for item in manifest:
        path = os.path.join(os.path.dirname(manifest_path), item["file"])
        w, h = item["size"]
        if min(w, h) < min_size:
            continue
        photos.append((path, item["file"]))
        if len(photos) >= max_num:
            break
    return photos


def preprocess(image, size=512):
    tform = transforms.Compose([
        transforms.Resize(size),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
    ])
    img = tform(image.convert("RGB"))
    return 2.0 * img - 1.0


def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[info] device={device}")

    # 载入生成模型（用其 VAE + DDIM 反演链路）
    scheduler = DPMSolverMultistepScheduler.from_pretrained(
        args.model_path, subfolder="scheduler")
    pipe = InversableStableDiffusionPipeline.from_pretrained(
        args.model_path, scheduler=scheduler, torch_dtype=torch.float16,
        safety_checker=None, feature_extractor=None,
    )
    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)

    photos = load_photos(args.manifest, args.num, args.min_size)
    print(f"[info] 使用真实照片 {len(photos)} 张")

    # 检测用空 prompt 的文本嵌入（论文检测时不知道原 prompt）
    text_embeddings = pipe.get_text_embedding("")

    # 解析阈值：构造一个临时 watermark 对象拿 tau
    probe = Gaussian_Shading_chacha(args.channel_copy, args.hw_copy, args.fpr, args.user_number)
    print(f"[info] 阈值 tau_onebit={probe.tau_onebit:.4f}  tau_bits={probe.tau_bits:.4f}")
    print(f"[info] 设定 FPR={args.fpr}  user_number={args.user_number}  "
          f"水印长度={probe.marklength}")

    # 预生成 M 组随机水印+密钥。
    # 注意：create_watermark_and_return_w() 内的 truncSampling 是逐元素循环，
    # 非常慢；而误报解码只需要随机的 key/nonce，与具体水印内容无关。
    # 因此这里只调用一次拿到 watermark 基准，随后用 stream_key_encrypt
    # 生成多组随机密钥（它只做一次 ChaCha20 加密，很快）。
    def make_random_detector():
        wm = Gaussian_Shading_chacha(
            args.channel_copy, args.hw_copy, args.fpr, args.user_number)
        wm.watermark = torch.randint(
            0, 2, [1, 4 // args.channel_copy,
                   64 // args.hw_copy, 64 // args.hw_copy]).cuda()
        sd = wm.watermark.repeat(1, args.channel_copy, args.hw_copy, args.hw_copy)
        wm.stream_key_encrypt(sd.flatten().cpu().numpy())  # 生成随机 key/nonce
        return wm

    detectors = [make_random_detector() for _ in range(args.trials)]

    # 结果记录
    results = []
    fp_onebit = 0
    fp_bits = 0
    total = 0

    for path, name in tqdm(photos, desc="真实照片误报测试"):
        image = Image.open(path)
        x = preprocess(image).unsqueeze(0).to(device).to(torch.float16)

        # VAE 编码 -> latent
        with torch.no_grad():
            latents = pipe.get_image_latents(x, sample=False)

            # DDIM 反演回初始噪声
            reversed_latents = pipe.forward_diffusion(
                latents=latents,
                text_embeddings=text_embeddings,
                guidance_scale=1,
                num_inference_steps=args.inversion_steps,
            )

        reversed_latents = reversed_latents.detach().cpu()

        # 用 M 组随机水印/密钥解码（真实照片不携带任何水印）
        for k, wm in enumerate(detectors):
            correct = wm.eval_watermark(reversed_latents)
            total += 1
            hit_onebit = correct >= wm.tau_onebit
            hit_bits = correct >= wm.tau_bits
            fp_onebit += hit_onebit
            fp_bits += hit_bits
            results.append({
                "photo": name, "trial": k, "correct": round(correct, 5),
                "tau_onebit": round(wm.tau_onebit, 5),
                "tau_bits": round(wm.tau_bits, 5),
                "fp_onebit": bool(hit_onebit), "fp_bits": bool(hit_bits),
            })

    emp_fpr_onebit = fp_onebit / total if total else 0
    emp_fpr_bits = fp_bits / total if total else 0

    # 二项检验：观测误报数是否显著偏离理论 FPR
    def binom_pvalue(fp, n, p):
        if n == 0:
            return None
        p = min(max(p, 1e-12), 1 - 1e-12)
        try:
            return binomtest(fp, n, p, alternative="greater").pvalue
        except Exception:
            return None

    summary = {
        "method": "Gaussian Shading (CVPR 2024)",
        "experiment": "误报率测试：哈工程真实照片作为无水印负样本",
        "num_photos": len(photos), "trials_per_photo": args.trials,
        "total_tests": total,
        "target_fpr": args.fpr,
        "tau_onebit": probe.tau_onebit, "tau_bits": probe.tau_bits,
        "fp_onebit": fp_onebit, "fp_bits": fp_bits,
        "empirical_fpr_onebit": emp_fpr_onebit,
        "empirical_fpr_bits": emp_fpr_bits,
        "binom_pvalue_onebit": binom_pvalue(fp_onebit, total, args.fpr),
        "binom_pvalue_bits": binom_pvalue(fp_bits, total, args.fpr),
        "marklength": probe.marklength,
        "channel_copy": args.channel_copy, "hw_copy": args.hw_copy,
        "inversion_steps": args.inversion_steps,
        "model_path": args.model_path,
    }

    os.makedirs(args.output_dir, exist_ok=True)
    json.dump({"summary": summary, "results": results},
              open(os.path.join(args.output_dir, "fpr_results.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    print("\n========== 误报率测试结果 ==========")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    # 匹配率分布统计
    corrects = np.array([r["correct"] for r in results])
    print("\n匹配率分布: mean=%.4f std=%.4f min=%.4f max=%.4f" %
          (corrects.mean(), corrects.std(), corrects.min(), corrects.max()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", default="D:/信息安全技术/.cache/modelscope/stable-diffusion-2-1-base")
    p.add_argument("--manifest", default="data/heu_photos/manifest.json")
    p.add_argument("--output_dir", default="results/fpr")
    p.add_argument("--num", type=int, default=40)
    p.add_argument("--min_size", type=int, default=512)
    p.add_argument("--trials", type=int, default=3, help="每张照片用几组随机密钥测试")
    p.add_argument("--inversion_steps", type=int, default=50)
    p.add_argument("--channel_copy", type=int, default=1)
    p.add_argument("--hw_copy", type=int, default=8)
    p.add_argument("--fpr", type=float, default=1e-6)
    p.add_argument("--user_number", type=int, default=1000000)
    main(p.parse_args())
