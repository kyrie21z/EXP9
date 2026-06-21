#!/usr/bin/env python3
"""修正第4章图4-1和图4-2，使其更适合Word报告插入。"""

import csv
import numpy as np
from pathlib import Path
from PIL import Image

OUT = Path("outputs/exp9_fruit/batch4b_final_review/final_chapter4_figures")
OUT.mkdir(parents=True, exist_ok=True)
TRAIN = Path("train")

# matplotlib 中文字体
import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

_FS = ["Microsoft YaHei","Noto Sans CJK JP","Noto Sans CJK SC","DejaVu Sans"]
_AVAIL = {f.name for f in fm.fontManager.ttflist}
_FONT = "Microsoft YaHei" if "Microsoft YaHei" in _AVAIL else _FS[-1]
matplotlib.rcParams["font.family"] = _FONT
print(f"字体: {_FONT}")

# ============================================================
# 读取数据
# ============================================================
with open("outputs/exp9_fruit/batch0_data_check/class_distribution.csv") as f:
    dist_rows = list(csv.DictReader(f))
class_counts = {r["class"]: int(r["count"]) for r in dist_rows}
all_classes = sorted(class_counts.keys())
sorted_by_count = sorted(class_counts.items(), key=lambda x: x[1], reverse=True)

# ============================================================
# 图4-1 修正版：40个代表类别，5行×8列
# ============================================================
print("生成图4-1 修正版...")

TARGET_CLASSES = [
    "apple", "pear", "tomato", "cherry", "pepper", "cucumber", "peach", "grape",
    "plum", "orange", "banana", "strawberry", "pineapple", "watermelon",
    "lemon", "mango", "avocado", "carrot", "onion", "potato",
    "blueberry", "blackberry", "raspberry", "kiwi", "corn", "cabbage",
    "eggplant", "apricot", "pomegranate", "walnut", "almonds", "peanut_shell",
    "cactus_fruit", "pitahaya_red", "physalis", "zucchini", "grapefruit", "mandarine",
    "papaya", "lychee",
]

# 取每个类别的第一张图像
sample_paths = {}
for cls in TARGET_CLASSES:
    cls_dir = TRAIN / cls
    imgs = sorted([p for p in cls_dir.iterdir() if p.suffix.lower() == ".webp"])
    if imgs:
        sample_paths[cls] = imgs[0]
    else:
        print(f"  ⚠️ {cls} 无图像!")

# 5行 × 8列 = 40
n_rows, n_cols = 5, 8
fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 10))
axes = axes.flatten()

for i, cls in enumerate(TARGET_CLASSES):
    if i >= len(axes):
        break
    ax = axes[i]
    if cls in sample_paths:
        img = Image.open(sample_paths[cls])
        ax.imshow(img)
    ax.set_title(cls, fontsize=9, pad=2)
    ax.axis("off")

# 隐藏多余的子图
for j in range(len(TARGET_CLASSES), len(axes)):
    axes[j].set_visible(False)

fig.suptitle("图4-1 水果图像样例展示（部分代表类别）", fontsize=16, fontweight="bold", y=1.01)
plt.subplots_adjust(left=0.02, right=0.98, top=0.95, bottom=0.02, wspace=0.15, hspace=0.35)
fig.savefig(OUT / "figure_4_1_fruit_samples_revised.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("  已保存: figure_4_1_fruit_samples_revised.png")

# ============================================================
# 图4-2 修正版：Top 20 + Bottom 20 双面板
# ============================================================
print("生成图4-2 修正版...")

top20 = sorted_by_count[:20]
bottom20 = sorted_by_count[-20:]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 8))

# 左：Top 20
names1 = [x[0] for x in top20]
counts1 = [x[1] for x in top20]
colors1 = plt.cm.Blues(np.linspace(0.3, 0.85, 20))
bars1 = ax1.barh(range(20), counts1, color=colors1, edgecolor="#333", linewidth=0.5)
ax1.set_yticks(range(20))
ax1.set_yticklabels(names1, fontsize=9)
ax1.invert_yaxis()
ax1.set_xlabel("样本数量", fontsize=11)
ax1.set_title("样本数最多的20类", fontsize=12, fontweight="bold")
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
for bar, cnt in zip(bars1, counts1):
    ax1.text(bar.get_width() + 100, bar.get_y() + bar.get_height()/2,
             str(cnt), va="center", fontsize=7.5, color="#333")

# 右：Bottom 20
names2 = [x[0] for x in bottom20]
counts2 = [x[1] for x in bottom20]
colors2 = plt.cm.Oranges(np.linspace(0.3, 0.85, 20))
bars2 = ax2.barh(range(20), counts2, color=colors2, edgecolor="#333", linewidth=0.5)
ax2.set_yticks(range(20))
ax2.set_yticklabels(names2, fontsize=9)
ax2.invert_yaxis()
ax2.set_xlabel("样本数量", fontsize=11)
ax2.set_title("样本数最少的20类", fontsize=12, fontweight="bold")
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
for bar, cnt in zip(bars2, counts2):
    ax2.text(bar.get_width() + 3, bar.get_y() + bar.get_height()/2,
             str(cnt), va="center", fontsize=7.5, color="#333")

fig.suptitle("图4-2 训练集类别分布概览", fontsize=16, fontweight="bold", y=1.02)
plt.tight_layout()
fig.savefig(OUT / "figure_4_2_train_class_distribution_revised.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("  已保存: figure_4_2_train_class_distribution_revised.png")

# ============================================================
# 分布汇总 CSV
# ============================================================
counts_list = sorted(class_counts.values())
total_images = sum(counts_list)
max_cls, max_cnt = sorted_by_count[0]
min_cls, min_cnt = sorted_by_count[-1]
median_cnt = np.median(counts_list)
mean_cnt = np.mean(counts_list)

with open(OUT / "figure_4_2_distribution_summary.csv", "w") as f:
    f.write("total_classes,total_images,max_class,max_count,min_class,min_count,median_count,mean_count\n")
    f.write(f"{len(all_classes)},{total_images},{max_cls},{max_cnt},{min_cls},{min_cnt},{median_cnt:.1f},{mean_cnt:.1f}\n")
print(f"  已保存: figure_4_2_distribution_summary.csv")

print("\n完成! 新图表已生成:")
print(f"  {OUT / 'figure_4_1_fruit_samples_revised.png'}")
print(f"  {OUT / 'figure_4_2_train_class_distribution_revised.png'}")
