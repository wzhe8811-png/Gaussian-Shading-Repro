"""把实验结果画成图表（中文标签，用于课程研讨）。"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

# 中文字体
for fp in ["C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf"]:
    if os.path.exists(fp):
        font_manager.fontManager.addfont(fp)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=fp).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False

ROOT = "D:/信息安全技术/Gaussian-Shading"
os.makedirs(ROOT + "/results/figures", exist_ok=True)


def plot_fpr():
    path = ROOT + "/results/fpr/fpr_results.json"
    if not os.path.exists(path):
        print("FPR 结果不存在，跳过")
        return
    data = json.load(open(path, encoding="utf-8"))
    s, rs = data["summary"], data["results"]
    corrects = np.array([r["correct"] for r in rs])

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(corrects, bins=30, color="#4C78A8", edgecolor="white", alpha=0.85)
    ax.axvline(0.5, color="#555555", linestyle="--", linewidth=1.5,
               label="随机水平 0.5")
    ax.axvline(s["tau_onebit"], color="#E45756", linewidth=2,
               label=f"单比特检测阈值 τ={s['tau_onebit']:.3f}")
    ax.axvline(s["tau_bits"], color="#F58518", linewidth=2,
               label=f"溯源阈值 τ={s['tau_bits']:.3f}")
    ax.set_xlabel("解码比特与水印的匹配率")
    ax.set_ylabel("频次")
    ax.set_title("真实照片（无水印）的解码匹配率分布\n哈工程官网真实照片，%d 次测试" % s["total_tests"])
    ax.legend(loc="upper right", fontsize=9)
    ax.text(0.02, 0.95,
            f"均值={corrects.mean():.4f}  标准差={corrects.std():.4f}\n"
            f"误报={s['fp_onebit']}/{s['total_tests']}  经验FPR={s['empirical_fpr_onebit']:.2e}",
            transform=ax.transAxes, va="top", fontsize=10,
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#CCCCCC"))
    plt.tight_layout()
    out = ROOT + "/results/figures/fpr_distribution.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print("SAVED", out)


def plot_tpr():
    path = ROOT + "/results/tpr/tpr_results.json"
    if not os.path.exists(path):
        print("TPR 结果不存在，跳过（待补充）")
        return
    data = json.load(open(path, encoding="utf-8"))
    s = data["summary"]
    corrects = np.array([r["correct"] for r in data["results"]])

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(corrects, bins=20, color="#54A24B", edgecolor="white", alpha=0.85)
    ax.axvline(s["tau_onebit"], color="#E45756", linewidth=2,
               label=f"单比特检测阈值 τ={s['tau_onebit']:.3f}")
    ax.set_xlabel("解码比特与水印的匹配率")
    ax.set_ylabel("频次")
    ax.set_title("带水印生成图的解码匹配率分布\n（通用 prompt，复现论文设定）")
    ax.legend()
    ax.text(0.02, 0.95,
            f"检测率={s['tpr_onebit']:.4f}  均值={corrects.mean():.4f}",
            transform=ax.transAxes, va="top", fontsize=10,
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#CCCCCC"))
    plt.tight_layout()
    out = ROOT + "/results/figures/tpr_distribution.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print("SAVED", out)


def plot_comparison():
    """正负样本对照柱状图"""
    fp = ROOT + "/results/fpr/fpr_results.json"
    tp = ROOT + "/results/tpr/tpr_results.json"
    if not (os.path.exists(fp) and os.path.exists(tp)):
        print("对照图需要两个实验结果，跳过")
        return
    fs = json.load(open(fp, encoding="utf-8"))["summary"]
    ts = json.load(open(tp, encoding="utf-8"))["summary"]
    labels = ["带水印图\n(真阳性率)", "真实照片\n(误报率)"]
    vals = [ts["tpr_onebit"] * 100, fs["empirical_fpr_onebit"] * 100]
    fig, ax = plt.subplots(figsize=(6, 5))
    bars = ax.bar(labels, vals, color=["#54A24B", "#E45756"], width=0.5)
    for b, v in zip(bars, vals):
        ax.text(b.get_x()+b.get_width()/2, v+1, f"{v:.1f}%",
                ha="center", va="bottom", fontsize=12, fontweight="bold")
    ax.set_ylabel("百分比 (%)")
    ax.set_title("检测器性能对照")
    ax.set_ylim(0, 115)
    plt.tight_layout()
    out = ROOT + "/results/figures/comparison.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print("SAVED", out)


if __name__ == "__main__":
    plot_fpr()
    plot_tpr()
    plot_comparison()
