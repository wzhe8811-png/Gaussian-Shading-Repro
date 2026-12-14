# Gaussian Shading 论文复现 + 误报率增量实验

> 信息安全技术课程论文研讨复现项目
> 原论文：*Gaussian Shading: Provable Performance-Lossless Image Watermarking for Diffusion Models* (CVPR 2024)

## 本项目做了什么

1. **复现论文核心流程**：在 Stable Diffusion 2.1-base 上复现 Gaussian Shading 的水印嵌入与提取，验证检测率（TPR）与比特准确率。
2. **增量工作：真实照片误报率（FPR）测试**（论文未做）：
   - 论文只从理论上给出检测阈值 τ，假设反演 latent 近似随机；
   - 本实验用 **哈尔滨工程大学官网公开的真实照片** 作为无水印负样本，实证检验检测器会不会把普通照片误判为含水印；
   - 用二项检验判断经验误报率是否偏离理论值。

## 实验设计

| 实验 | 输入图片 | 目的 | 脚本 |
|---|---|---|---|
| 真阳性率 TPR | 通用 prompt 生成的带水印图（**非哈工程主题**，纯复现论文设定） | 验证带水印图能被正确检出 | `test_tpr_baseline.py` |
| 误报率 FPR | **哈工程官网真实照片**（无水印负样本） | 验证真实照片不会被误报 | `test_fpr_real_photos.py` |

正负样本对照，完整评估检测器性能：**带水印高检出 + 真实照片零误报**。

## 环境

- Python 3.9.25 / PyTorch 2.7.1+cu118 / RTX 3060 (6GB)
- diffusers 0.19.3 / transformers 4.34.0 / numpy 1.23.5
- 模型：Stable Diffusion 2.1-base（经 ModelScope 下载，避免 HF 直连问题）

详细的版本坑与解决方案见 [REPRODUCTION_LOG.md](REPRODUCTION_LOG.md)，实验理论背景见 [FPR_EXPERIMENT_DESIGN.md](FPR_EXPERIMENT_DESIGN.md)。

## 运行

```bash
# 环境（示例）
conda create -n gs python=3.9
pip install torch==2.7.1+cu118 --index-url https://download.pytorch.org/whl/cu118
pip install diffusers==0.19.3 transformers==4.34.0 huggingface_hub==0.17.3 numpy==1.23.5 ...

# 真阳性率（需要 sd-2-1-base 模型在本地）
python test_tpr_baseline.py --num 20 --model_path /path/to/stable-diffusion-2-1-base

# 误报率（需要 data/heu_photos/manifest.json）
python test_fpr_real_photos.py --num 40 --trials 3 --model_path /path/to/stable-diffusion-2-1-base
```

## 数据来源与版权

哈工程照片来自哈尔滨工程大学官网 `https://www.hrbeu.edu.cn`，仅用于课程实验的负样本测试，每张图片的原始 URL 记录在 `data/heu_photos/manifest.json`。
