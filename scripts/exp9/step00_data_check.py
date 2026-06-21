#!/usr/bin/env python3
"""
实验9 Batch 0：数据扫描与样例图生成
扫描 train/ 和 test/ 目录，检查数据完整性，生成统计报告和图表。
"""

import sys
from pathlib import Path
from collections import Counter, defaultdict
import warnings
import traceback
import csv

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.font_manager as fm

# 配置中文字体
_font_candidates = [
    "Microsoft YaHei", "Noto Sans CJK JP", "Noto Serif CJK JP",
    "Noto Sans CJK SC", "WenQuanYi Micro Hei", "SimHei", "DejaVu Sans"
]
_available = {f.name for f in fm.fontManager.ttflist}
_selected_font = None
for _f in _font_candidates:
    if _f in _available:
        _selected_font = _f
        break
if _selected_font:
    matplotlib.rcParams["font.family"] = _selected_font
    print(f"[Font] 已选择字体: {_selected_font}")
else:
    print("[Font] 未找到中文字体，使用默认字体")

# ============================================================
# 配置
# ============================================================
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

OUTPUT_DIR = Path("outputs/exp9_fruit/batch0_data_check")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# 工具函数
# ============================================================

def find_data_dir(target_name: str, search_roots: list = None) -> Path:
    """自动搜索数据目录，最多搜索两级。"""
    if search_roots is None:
        search_roots = [Path(".")]
    for root in search_roots:
        root = Path(root).resolve()
        # 当前目录直接查找
        candidate = root / target_name
        if candidate.is_dir():
            return candidate
        # 一级子目录
        for sub in root.iterdir():
            if sub.is_dir():
                candidate = sub / target_name
                if candidate.is_dir():
                    return candidate
    raise FileNotFoundError(f"找不到数据目录: {target_name}")


def is_webp(path: Path) -> bool:
    """检查文件是否为 webp 格式。"""
    return path.suffix.lower() == ".webp"


def check_image(path: Path) -> dict:
    """检查单个图像文件，返回图像信息字典。"""
    info = {
        "path": str(path),
        "filename": path.name,
        "width": None,
        "height": None,
        "mode": None,
        "format": None,
        "is_valid": False,
        "error": None,
    }
    try:
        with Image.open(path) as img:
            info["width"] = img.width
            info["height"] = img.height
            info["mode"] = img.mode
            info["format"] = img.format
            img.verify()  # 验证图像完整性
        # reopen after verify
        with Image.open(path) as img:
            img.load()
        info["is_valid"] = True
    except Exception as e:
        info["error"] = str(e)
        info["is_valid"] = False
    return info


# ============================================================
# 主流程
# ============================================================

def main():
    print("=" * 60)
    print("实验9 Batch 0：数据扫描与样例图生成")
    print("=" * 60)

    # ---- 1. 定位数据目录 ----
    print("\n[1] 定位数据目录...")
    train_dir = find_data_dir("train")
    test_dir = find_data_dir("test")
    print(f"  train/ : {train_dir}")
    print(f"  test/  : {test_dir}")

    # ---- 2. 扫描 train 类别 ----
    print("\n[2] 扫描训练集类别...")
    classes = sorted(p.name for p in train_dir.iterdir() if p.is_dir())
    n_classes = len(classes)
    print(f"  类别数量: {n_classes}")
    print(f"  类别列表: {classes[:10]}... (共 {n_classes} 个)")

    # ---- 3. 逐类扫描图像 ----
    print("\n[3] 扫描每类图像...")
    class_counts = {}
    all_train_info = []
    corrupt_images = []
    size_issues = []
    mode_issues = []
    format_issues = []
    total_images = 0

    for cls in classes:
        cls_dir = train_dir / cls
        images = sorted(cls_dir.iterdir())
        n = len(images)
        class_counts[cls] = n
        total_images += n

        for img_path in images:
            info = check_image(img_path)
            info["class"] = cls
            all_train_info.append(info)

            if not info["is_valid"]:
                corrupt_images.append(img_path)
                continue

            # 检查尺寸
            if info["width"] != 48 or info["height"] != 48:
                size_issues.append(str(img_path))

            # 检查模式
            if info["mode"] != "RGB":
                mode_issues.append((str(img_path), info["mode"]))

            # 检查格式
            if not is_webp(img_path):
                format_issues.append(str(img_path))

    print(f"  训练图像总数: {total_images}")
    print(f"  损坏图像: {len(corrupt_images)}")
    print(f"  尺寸异常: {len(size_issues)}")
    print(f"  模式异常: {len(mode_issues)}")
    print(f"  格式异常: {len(format_issues)}")

    # ---- 4. 扫描 test ----
    print("\n[4] 扫描测试集...")
    test_files = sorted(test_dir.iterdir())
    # 只保留图像文件
    test_files = [f for f in test_files if f.suffix.lower() == ".webp"]
    test_files = sorted(test_files, key=lambda x: x.name)  # 确保文件名排序
    n_test = len(test_files)
    print(f"  测试图像数量: {n_test}")

    test_info = []
    for fp in test_files:
        info = check_image(fp)
        all_train_info.append(info)  # 不，这是 test
        test_info.append(info)

    test_corrupt = [info for info in test_info if not info["is_valid"]]

    print(f"  测试损坏图像: {len(test_corrupt)}")

    # ---- 5. 保存 CSV ----
    print("\n[5] 保存数据索引 CSV...")

    # Train index
    train_csv = OUTPUT_DIR / "train_image_index.csv"
    train_fields = ["path", "filename", "class", "width", "height", "mode", "format", "is_valid", "error"]
    with open(train_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=train_fields)
        writer.writeheader()
        for info in all_train_info:
            writer.writerow({k: info.get(k, "") for k in train_fields})
    print(f"  已保存: {train_csv}")

    # Test index
    test_csv = OUTPUT_DIR / "test_image_index.csv"
    test_fields = ["path", "filename", "width", "height", "mode", "format", "is_valid", "error"]
    with open(test_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=test_fields)
        writer.writeheader()
        for info in test_info:
            writer.writerow({k: info.get(k, "") for k in test_fields})
    print(f"  已保存: {test_csv}")

    # Class distribution
    dist_csv = OUTPUT_DIR / "class_distribution.csv"
    with open(dist_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["class", "count"])
        writer.writeheader()
        for cls in classes:
            writer.writerow({"class": cls, "count": class_counts[cls]})
    print(f"  已保存: {dist_csv}")

    # ---- 6. 生成数据集检查报告 ----
    print("\n[6] 生成数据集检查报告...")
    report_path = OUTPUT_DIR / "dataset_check_report.txt"
    all_48x48 = len(size_issues) == 0
    all_rgb = len(mode_issues) == 0
    all_webp = len(format_issues) == 0
    has_corrupt = len(corrupt_images) > 0
    test_count_ok = n_test == 1000

    report_lines = [
        "=" * 60,
        "实验9 数据集检查报告",
        "=" * 60,
        "",
        f"训练集路径: {train_dir}",
        f"测试集路径: {test_dir}",
        "",
        f"类别数量: {n_classes}",
        f"训练图像总数: {total_images}",
        f"测试图像数量: {n_test}",
        "",
        f"全部 48×48: {'是' if all_48x48 else '否 (有' + str(len(size_issues)) + '张尺寸异常)'}",
        f"全部 RGB: {'是' if all_rgb else '否 (有' + str(len(mode_issues)) + '张模式异常)'}",
        f"全部 webp: {'是' if all_webp else '否 (有' + str(len(format_issues)) + '张格式异常)'}",
        f"测试集是否为1000张: {'是' if test_count_ok else '否!!! 实际数量: ' + str(n_test)}",
        f"损坏图像数量: {len(corrupt_images)}",
        "",
    ]

    if not test_count_ok:
        report_lines.append("⚠️  警告: 测试集图像数量不是 1000！请检查数据！")
        report_lines.append("")

    if corrupt_images:
        report_lines.append("损坏图像列表:")
        for cp in corrupt_images:
            report_lines.append(f"  - {cp}")
        report_lines.append("")

    if size_issues:
        report_lines.append("尺寸异常图像:")
        for sp in size_issues:
            report_lines.append(f"  - {sp}")
        report_lines.append("")

    if mode_issues:
        report_lines.append("模式异常图像:")
        for mp, mode in mode_issues:
            report_lines.append(f"  - {mp}: mode={mode}")
        report_lines.append("")

    if format_issues:
        report_lines.append("格式异常图像:")
        for fp in format_issues:
            report_lines.append(f"  - {fp}")
        report_lines.append("")

    # 类别分布概要
    report_lines.append("-" * 60)
    report_lines.append("类别分布 Top 10 (样本数最多):")
    sorted_counts = sorted(class_counts.items(), key=lambda x: x[1], reverse=True)
    for i, (cls, cnt) in enumerate(sorted_counts[:10], 1):
        report_lines.append(f"  {i:2d}. {cls:30s} {cnt:6d}")
    report_lines.append("")
    report_lines.append("类别分布 Bottom 10 (样本数最少):")
    for i, (cls, cnt) in enumerate(sorted_counts[-10:], 1):
        report_lines.append(f"  {i:2d}. {cls:30s} {cnt:6d}")
    report_lines.append("")

    report_text = "\n".join(report_lines)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_text)
    print(f"  已保存: {report_path}")

    # ---- 7. 生成图4-1: 水果图像样例展示 ----
    print("\n[7] 生成图4-1: 水果图像样例展示...")
    make_figure_4_1(train_dir, classes, class_counts)

    # ---- 8. 生成图4-2: 训练集类别分布 ----
    print("\n[8] 生成图4-2: 训练集类别分布...")
    make_figure_4_2(classes, class_counts)

    # ---- 9. 输出总结 ----
    print("\n" + "=" * 60)
    print("Batch 0 完成！")
    print("=" * 60)
    print(f"  - train/ : {train_dir}")
    print(f"  - test/  : {test_dir}")
    print(f"  - 类别数: {n_classes}")
    print(f"  - 训练图像: {total_images}")
    print(f"  - 测试图像: {n_test}")
    print(f"  - 全部 48×48 RGB webp: {all_48x48 and all_rgb and all_webp and (not has_corrupt)}")
    print(f"  - 损坏图像: {len(corrupt_images)}")
    print(f"  - 输出目录: {OUTPUT_DIR}")


# ============================================================
# 图表生成
# ============================================================

def make_figure_4_1(train_dir: Path, classes: list, class_counts: dict):
    """图4-1 水果图像样例展示。每类展示2~3张样例。"""
    n_classes = len(classes)
    # 每个类别展示 min(3, count) 张
    samples_per_class = {cls: min(3, cnt) for cls, cnt in class_counts.items()}

    # 布局：每行 6 张图，自动计算行数
    max_per_row = 6
    total_samples = sum(samples_per_class.values())

    # 由于 81 类太多，采用紧凑布局：每类只取1张代表图，排成网格
    # 81 类 x 1 张 = 81 张图，排成 14 行 x 6 列
    n_cols = 9
    n_rows = (n_classes + n_cols - 1) // n_cols  # 正好 9 行 for 81 classes

    # 为每个类别选择一张样例图
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 1.8, n_rows * 1.8))
    axes = axes.flatten()

    for i, cls in enumerate(classes):
        cls_dir = train_dir / cls
        images = sorted([p for p in cls_dir.iterdir() if p.suffix.lower() == ".webp"])
        # 取第一张
        img = Image.open(images[0])
        axes[i].imshow(img)
        axes[i].set_title(cls, fontsize=6)
        axes[i].axis("off")

    # 隐藏多余的子图
    for j in range(n_classes, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("图4-1 水果图像样例展示（每类1张）", fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout()
    fig_path = OUTPUT_DIR / "figure_4_1_fruit_samples.png"
    fig.savefig(fig_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  已保存: {fig_path}")


def make_figure_4_2(classes: list, class_counts: dict):
    """图4-2 训练集类别分布（横向柱状图，按数量降序）。"""
    sorted_items = sorted(class_counts.items(), key=lambda x: x[1], reverse=True)
    names = [item[0] for item in sorted_items]
    counts = [item[1] for item in sorted_items]

    fig, ax = plt.subplots(figsize=(12, 18))
    y_pos = range(len(names))
    # 颜色映射：数量多的深色，少的浅色
    colors = plt.cm.Blues(np.linspace(0.3, 0.9, len(names)))

    ax.barh(y_pos, counts, color=colors, edgecolor="#333333", linewidth=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=7)
    ax.invert_yaxis()  # 最多的在上面
    ax.set_xlabel("样本数量", fontsize=11)
    ax.set_ylabel("类别", fontsize=11)
    ax.set_title("图4-2 训练集类别分布", fontsize=14, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # 标注数值在柱状图末端
    for i, (name, cnt) in enumerate(zip(names, counts)):
        ax.text(cnt + 10, i, str(cnt), va="center", fontsize=6, color="#333333")

    plt.tight_layout()
    fig_path = OUTPUT_DIR / "figure_4_2_train_class_distribution.png"
    fig.savefig(fig_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  已保存: {fig_path}")


# ============================================================
# 入口
# ============================================================

if __name__ == "__main__":
    main()
