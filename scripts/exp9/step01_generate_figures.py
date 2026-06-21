#!/usr/bin/env python3
"""仅生成 Batch 1 图表（4-3 到 4-7），不需要重新训练。"""

import numpy as np
import csv
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt

_FONT_CANDIDATES = [
    "Microsoft YaHei", "Noto Sans CJK JP", "Noto Serif CJK JP",
    "Noto Sans CJK SC", "WenQuanYi Micro Hei", "SimHei", "DejaVu Sans",
]
_AVAILABLE_FONTS = {f.name for f in fm.fontManager.ttflist}
_SELECTED_FONT = "Microsoft YaHei" if "Microsoft YaHei" in _AVAILABLE_FONTS else _FONT_CANDIDATES[1]
matplotlib.rcParams["font.family"] = _SELECTED_FONT
print(f"[Font] {_SELECTED_FONT}")

warnings.filterwarnings("ignore")

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix
from skimage.feature import hog
import joblib

OUTPUT_DIR = Path("outputs/exp9_fruit/batch1_traditional_baseline")
MODEL_DIR = Path("models/exp9")

# 加载结果
results = []
with open(OUTPUT_DIR / "traditional_baseline_results.csv") as f:
    reader = csv.DictReader(f)
    for row in reader:
        row["验证集accuracy"] = float(row["验证集accuracy"])
        row["macro_f1"] = float(row["macro_f1"])
        row["weighted_f1"] = float(row["weighted_f1"])
        row["训练耗时(s)"] = float(row["训练耗时(s)"])
        row["预测耗时(s)"] = float(row["预测耗时(s)"])
        results.append(row)

# 图4-3
def make_fig_4_3():
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.axis("off")
    ax.text(5, 5.7, "图4-3 实验9整体技术路线", ha="center", va="top", fontsize=14, fontweight="bold")
    routes = [
        {"title": "传统机器学习", "steps": ["手工特征工程\n(RGB展平/HSV直方图/HOG/融合)", "sklearn分类器\n(KNN/RF/ExtraTrees)"], "x": 1.5, "color": "#4285F4"},
        {"title": "ResNet CNN", "steps": ["残差块层级特征学习\n(Conv→BN→ReLU→残差连接)", "全局平均池化\n+ 全连接分类头"], "x": 5, "color": "#EA4335"},
        {"title": "Vision Transformer (ViT)", "steps": ["Patch Token化\n(图像分块 + 位置编码)", "Transformer编码器\n(多头自注意力 + MLP)"], "x": 8.5, "color": "#34A853"},
    ]
    for route in routes:
        cx, c = route["x"], route["color"]
        ax.text(cx, 5.0, route["title"], ha="center", va="center", fontsize=11, fontweight="bold", color=c,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=c, linewidth=2))
        for i, step in enumerate(route["steps"]):
            y = 4.1 - i * 1.7
            ax.text(cx, y, step, ha="center", va="center", fontsize=8, color="#333333",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8F9FA", edgecolor=c, linewidth=1))
            if i == 0: ax.annotate("", xy=(cx, y-0.7), xytext=(cx, y+0.7), arrowprops=dict(arrowstyle="->", color="#999999", lw=1.5))
    ax.text(5, 0.3, "↓ 迁移学习（ImageNet 预训练权重微调）", ha="center", va="center", fontsize=10, fontweight="bold", color="#FF6D01",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#FFF3E0", edgecolor="#FF6D01", linewidth=2))
    for cx in [1.5, 5, 8.5]: ax.plot([cx, cx], [1.4, 0.9], color="#CCCCCC", ls="--", lw=1)
    plt.tight_layout(); fig.savefig(OUTPUT_DIR / "figure_4_3_exp9_overall_pipeline.png", dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig)
    print("图4-3 OK")

def make_fig_4_4():
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.axis("off")
    ax.text(5, 5.7, "图4-4 传统图像特征提取流程", ha="center", va="top", fontsize=14, fontweight="bold")
    ax.text(5, 5.0, "48×48 RGB 输入图像", ha="center", va="center", fontsize=10, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#E8F5E9", edgecolor="#4CAF50"))
    feats = [
        ("A: RGB像素展平", "展平为 6912 维向量\n→ 除以 255 归一化", 1.25, "#4285F4"),
        ("B: HSV颜色直方图", "RGB→HSV\n每通道 32 bins ≈ 96 维", 3.75, "#EA4335"),
        ("C: HOG形状特征", "RGB→灰度\norientation=9, cell=8×8\nblock=2×2, L2-Hys", 6.25, "#34A853"),
        ("D: 融合特征", "HSV直方图 + HOG\n+ RGB/HSV均值标准差\n→ StandardScaler标准化", 8.75, "#FF6D01"),
    ]
    for title, desc, cx, c in feats:
        ax.text(cx, 3.5, title, ha="center", va="center", fontsize=9, fontweight="bold", color=c,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=c, lw=1.5))
        ax.text(cx, 2.2, desc, ha="center", va="center", fontsize=7, color="#555555",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8F9FA", edgecolor="#DDDDDD"))
        ax.plot([5, cx], [4.6, 4.0], color=c, lw=1.2); ax.plot(cx, 4.0, cx, 3.9, color=c, lw=1.2, marker="v", markersize=6)
    ax.text(5, 0.5, "sklearn 分类器 → 预测类别标签", ha="center", va="center", fontsize=10,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#E3F2FD", edgecolor="#1976D2"))
    for cx in [1.25, 3.75, 6.25, 8.75]: ax.plot([cx, cx], [1.7, 1.0], color="#BBBBBB", ls="--", lw=1)
    plt.tight_layout(); fig.savefig(OUTPUT_DIR / "figure_4_4_traditional_feature_pipeline.png", dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig)
    print("图4-4 OK")

def make_fig_4_5():
    sorted_r = sorted(results, key=lambda x: x["验证集accuracy"], reverse=True)
    top12 = sorted_r[:12]
    names = [f"{r['特征方案']}\n{r['模型名称']}" for r in top12]
    accs = [r["验证集accuracy"] for r in top12]
    fig, ax = plt.subplots(figsize=(12, 7))
    cols = plt.cm.Reds(np.linspace(0.4, 0.9, 12))
    bars = ax.barh(range(12), accs, color=cols, edgecolor="#333333", linewidth=0.5)
    ax.set_yticks(range(12)); ax.set_yticklabels(names, fontsize=8); ax.invert_yaxis()
    ax.set_xlabel("验证集 Accuracy", fontsize=11)
    ax.set_title("图4-5 传统机器学习 baseline 准确率对比（Top 12）", fontsize=14, fontweight="bold")
    for bar, acc in zip(bars, accs): ax.text(bar.get_width()+0.002, bar.get_y()+bar.get_height()/2, f"{acc:.4f}", va="center", fontsize=8, color="#333333")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False); ax.set_xlim(0, max(accs)*1.15)
    plt.tight_layout(); fig.savefig(OUTPUT_DIR / "figure_4_5_traditional_baseline_accuracy.png", dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig)
    print("图4-5 OK")

def make_fig_4_6():
    best_by = {}
    for r in results:
        if r["特征方案"] not in best_by or r["验证集accuracy"] > best_by[r["特征方案"]]["验证集accuracy"]: best_by[r["特征方案"]] = r
    items = [best_by[k] for k in sorted(best_by.keys())]
    names = [r["特征方案"] for r in items]; accs = [r["验证集accuracy"] for r in items]; models = [r["模型名称"] for r in items]
    fig, ax = plt.subplots(figsize=(10, 6))
    cols = ["#4285F4", "#EA4335", "#34A853", "#FF6D01"]
    bars = ax.bar(range(len(names)), accs, color=cols[:len(names)], edgecolor="#333333", linewidth=0.5, width=0.5)
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, fontsize=10)
    ax.set_ylabel("最佳验证 Accuracy", fontsize=11)
    ax.set_title("图4-6 不同特征方案最佳准确率对比", fontsize=14, fontweight="bold")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    for bar, acc, model in zip(bars, accs, models): ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.002, f"{acc:.4f}\n({model})", ha="center", va="bottom", fontsize=8, color="#333333")
    ax.set_ylim(0, max(accs)*1.15)
    plt.tight_layout(); fig.savefig(OUTPUT_DIR / "figure_4_6_feature_scheme_accuracy.png", dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig)
    print("图4-6 OK")

def make_fig_4_7():
    from PIL import Image

    # 加载最优模型（从 joblib）
    clf = joblib.load(MODEL_DIR / "best_traditional_model.joblib")
    # 最优特征是 A_RGB展平
    feat_name = "A_RGB展平"

    # 加载验证集数据
    train_dir = Path("train")
    classes = sorted(p.name for p in train_dir.iterdir() if p.is_dir())
    # 收集所有路径和标签
    all_paths, all_labels = [], []
    for cls in classes:
        cls_dir = train_dir / cls
        for fp in sorted(cls_dir.iterdir()):
            if fp.suffix.lower() == ".webp": all_paths.append(fp); all_labels.append(cls)

    from sklearn.preprocessing import LabelEncoder
    from sklearn.model_selection import train_test_split
    le = LabelEncoder()
    y_enc = le.fit_transform(all_labels)
    train_idx, val_idx = train_test_split(np.arange(len(all_paths)), test_size=0.2, random_state=42, stratify=y_enc)

    # 提取验证集特征
    print(f"  提取验证集特征 (A_RGB展平, {len(val_idx)} 张)...")
    val_feats = []
    for i, idx in enumerate(val_idx):
        img = np.array(Image.open(all_paths[idx]), dtype=np.uint8)
        val_feats.append(img.astype(np.float32).ravel() / 255.0)
        if (i+1) % 5000 == 0: print(f"    {i+1}/{len(val_idx)}")
    X_val = np.array(val_feats, dtype=np.float32)
    y_val = y_enc[val_idx]
    print(f"  X_val: {X_val.shape}")

    y_pred = clf.predict(X_val)
    cm = confusion_matrix(y_val, y_pred)
    n = len(classes)
    sz = max(18, n * 0.25)
    fig, ax = plt.subplots(figsize=(sz, sz))
    ax.imshow(cm, cmap="Blues", aspect="auto")
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(le.classes_, rotation=90, fontsize=5)
    ax.set_yticklabels(le.classes_, fontsize=5)
    ax.set_xlabel("预测类别", fontsize=10); ax.set_ylabel("真实类别", fontsize=10)
    ax.set_title(f"图4-7 最优传统模型混淆矩阵 ({feat_name} + ExtraTrees_n500)", fontsize=12, fontweight="bold")
    fs = 3 if n > 40 else 5
    for i in range(n):
        for j in range(n):
            v = cm[i, j]
            if v > 0: ax.text(j, i, str(v), ha="center", va="center", fontsize=fs, color="white" if v > cm.max()/2 else "#333333")
    plt.tight_layout(); fig.savefig(OUTPUT_DIR / "figure_4_7_best_traditional_confusion_matrix.png", dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig)
    print("图4-7 OK")

if __name__ == "__main__":
    make_fig_4_3()
    make_fig_4_4()
    make_fig_4_5()
    make_fig_4_6()
    make_fig_4_7()
    print("全部图表生成完成!")
