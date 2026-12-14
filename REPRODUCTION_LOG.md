# Gaussian Shading 复现记录

## 环境（已验证）

| 项目 | 配置 |
|---|---|
| GPU | NVIDIA RTX 3060 笔记本，6GB 显存，CUDA UMD 13.5 |
| Python | 3.9.25（基于 conda `d2l` 环境克隆的独立 venv：`.venv`） |
| PyTorch | 2.7.1+cu118，CUDA 可用 |
| diffusers | 0.19.3（旧式 pipeline API，与论文代码兼容） |
| transformers | 4.34.0 |
| huggingface_hub | 0.17.3 |
| numpy | 1.23.5（d2l 生态兼容版） |
| 其他 | omegaconf / einops / timm / kornia / pycryptodome / ftfy / datasets / pytorch_lightning / scikit-image / opencv 等 |

**venv 位置**：`D:\信息安全技术\Gaussian-Shading\.venv`
**解释器**：`D:\信息安全技术\Gaussian-Shading\.venv\Scripts\python.exe`

## 关键坑与解决

1. **不能用 base 环境**（`D:\Jupyter notebook`）：numpy 2.2.6 导致 scipy/matplotlib/pytorch_lightning 崩溃。
2. **不能照搬 paper 的 requirements.txt**：钉死 torch 1.13 / numpy 1.24，会破坏现有 CUDA。保留 torch 2.7.1，只补其他包。
3. **diffusers 版本**：paper 钉 0.11.1 但代码 import 了 0.14 才有的 DPMSolverMultistepScheduler；自定义 pipeline 用旧式位置参数，0.20+ 不兼容。选 0.19.3。
4. **huggingface_hub 版本冲突**：tokenizers 0.14.1 要求 hub<0.18，装 0.17.3。
5. **numpy 被 opencv 升级到 2.0.2** 导致二进制不兼容，已强制降级回 1.23.5。
6. **HuggingFace 直连被网络策略拦截**：改用 ModelScope（魔搭）下载模型 `AI-ModelScope/stable-diffusion-2-1-base`。
7. **Wikimedia 图片服务器不通**：改用哈工程官网 `hrbeu.edu.cn`（可直连）抓取真实照片。

所有缓存、模型、依赖均写入 D 盘，未在系统 C 盘创建交付文件。

## 目录结构

```
D:\信息安全技术\Gaussian-Shading\
├── .venv/                      独立 Python 环境
├── data/heu_photos/            哈工程官网真实照片（67 张）+ manifest.json
├── results/fpr/                误报率测试结果输出
├── test_fpr_real_photos.py     本人编写的误报率测试脚本（增量工作）
├── run_gaussian_shading.py     原论文测试脚本
├── watermark.py / *.py          原论文实现
└── REPRODUCTION_LOG.md         本记录
```

## 模型

- 来源：ModelScope `AI-ModelScope/stable-diffusion-2-1-base`
- 本地路径：`D:\信息安全技术\.cache\modelscope\stable-diffusion-2-1-base`
- 用其 `from_pretrained(..., torch_dtype=float16)` 加载；论文默认 `stabilityai/stable-diffusion-2-1-base` 的 fp16 revision 等价。

## 待办

- [ ] 模型下载完成后跑通基线（--num 20 快速验证）
- [ ] 运行误报率测试脚本
- [ ] 整理结果图表 + 增量说明文档
