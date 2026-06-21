#!/usr/bin/env python3
"""
实验9 Batch 1：传统特征工程 + sklearn baseline (v2)
改进：日志文件、增量保存、内存优化、单个连续图像数组。
"""

import sys
import time
import csv
import os
import gc
import warnings
from pathlib import Path
from datetime import datetime

import numpy as np
from PIL import Image

# ============================================================
# matplotlib 配置
# ============================================================
import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt

_FONT_CANDIDATES = [
    "Microsoft YaHei", "Noto Sans CJK JP", "Noto Serif CJK JP",
    "Noto Sans CJK SC", "WenQuanYi Micro Hei", "SimHei", "DejaVu Sans",
]
_AVAILABLE_FONTS = {f.name for f in fm.fontManager.ttflist}
_SELECTED_FONT = None
for _f in _FONT_CANDIDATES:
    if _f in _AVAILABLE_FONTS:
        _SELECTED_FONT = _f
        break
if _SELECTED_FONT:
    matplotlib.rcParams["font.family"] = _SELECTED_FONT
else:
    print("[Font] 未找到中文字体")

warnings.filterwarnings("ignore")

# ============================================================
# sklearn imports
# ============================================================
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.svm import LinearSVC, SVC
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix,
)
from skimage.feature import hog
import joblib

# ============================================================
# 路径配置
# ============================================================
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

OUTPUT_DIR = Path("outputs/exp9_fruit/batch1_traditional_baseline")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR = Path("models/exp9")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# 日志文件
LOG_PATH = OUTPUT_DIR / "run.log"
log_fh = open(LOG_PATH, "w", encoding="utf-8", buffering=1)  # 行缓冲


def log(msg: str):
    """同时输出到 stdout 和日志文件。"""
    now = datetime.now().strftime("%H:%M:%S")
    line = f"[{now}] {msg}"
    print(line, flush=True)
    log_fh.write(line + "\n")
    log_fh.flush()


# 增量 CSV 写入
RESULTS_CSV = OUTPUT_DIR / "traditional_baseline_results.csv"
CSV_FIELDNAMES = [
    "特征方案", "模型名称", "验证集accuracy",
    "macro_precision", "macro_recall", "macro_f1", "weighted_f1",
    "训练耗时(s)", "预测耗时(s)",
]
_csv_initialized = False


def save_result_row(result: dict):
    """增量追加一行结果到 CSV。"""
    global _csv_initialized
    if not _csv_initialized:
        with open(RESULTS_CSV, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
            writer.writeheader()
        _csv_initialized = True
    with open(RESULTS_CSV, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        writer.writerow(result)


# ============================================================
# 工具函数
# ============================================================

def find_data_dir(target: str) -> Path:
    for root in [Path("."), Path.cwd()]:
        cand = root / target
        if cand.is_dir():
            return cand.resolve()
        for sub in root.iterdir():
            if sub.is_dir():
                cand = sub / target
                if cand.is_dir():
                    return cand.resolve()
    raise FileNotFoundError(f"找不到: {target}")


def mem_usage() -> str:
    """返回当前进程 RSS（MB）。"""
    try:
        with open(f"/proc/{os.getpid()}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return f"{int(line.split()[1]) // 1024} MB"
    except Exception:
        pass
    return "N/A"


# ============================================================
# 特征提取函数
# ============================================================

def extract_feature_a_rgb_flatten(img: np.ndarray) -> np.ndarray:
    """Feature-A: RGB 像素展平，归一化后 48×48×3 = 6912 维。"""
    return img.astype(np.float32).ravel() / 255.0


def extract_feature_b_hsv_histogram(img: np.ndarray, bins: int = 32) -> np.ndarray:
    """Feature-B: HSV 颜色直方图，共 bins*3 维。"""
    from skimage.color import rgb2hsv
    hsv_img = rgb2hsv(img)
    hists = []
    for c in range(3):
        hist, _ = np.histogram(hsv_img[:, :, c], bins=bins, range=(0, 1))
        hists.append(hist.astype(np.float32) / (img.shape[0] * img.shape[1]))
    return np.concatenate(hists)


def extract_feature_c_hog(img: np.ndarray) -> np.ndarray:
    """Feature-C: HOG 形状特征。"""
    from skimage.color import rgb2gray
    gray = rgb2gray(img)
    f = hog(gray, orientations=9, pixels_per_cell=(8, 8),
            cells_per_block=(2, 2), block_norm="L2-Hys", feature_vector=True)
    return f.astype(np.float32)


def extract_feature_d_fusion(img: np.ndarray) -> np.ndarray:
    """Feature-D: 融合特征 = HSV直方图 + HOG + 统计量。"""
    from skimage.color import rgb2hsv
    hsv_hist = extract_feature_b_hsv_histogram(img, bins=32)
    hog_feat = extract_feature_c_hog(img)

    r_mean, r_std = img[:, :, 0].mean().item(), img[:, :, 0].std().item()
    g_mean, g_std = img[:, :, 1].mean().item(), img[:, :, 1].std().item()
    b_mean, b_std = img[:, :, 2].mean().item(), img[:, :, 2].std().item()

    hsv = rgb2hsv(img)
    h_mean, h_std = hsv[:, :, 0].mean().item(), hsv[:, :, 0].std().item()
    s_mean, s_std = hsv[:, :, 1].mean().item(), hsv[:, :, 1].std().item()
    v_mean, v_std = hsv[:, :, 2].mean().item(), hsv[:, :, 2].std().item()

    stats = np.array([
        r_mean, r_std, g_mean, g_std, b_mean, b_std,
        h_mean, h_std, s_mean, s_std, v_mean, v_std,
    ], dtype=np.float32)
    return np.concatenate([hsv_hist, hog_feat, stats])


FEATURE_EXTRACTORS = {
    "A_RGB展平": extract_feature_a_rgb_flatten,
    "B_HSV直方图": extract_feature_b_hsv_histogram,
    "C_HOG": extract_feature_c_hog,
    "D_融合特征": extract_feature_d_fusion,
}


# ============================================================
# 数据加载（优化版：单个连续数组）
# ============================================================

def load_data_contiguous(train_dir: Path):
    """
    加载全部训练图像到单个连续 uint8 数组 (N, 48, 48, 3)。
    大幅减少 Python 对象开销。
    """
    log("[数据加载] 扫描图像路径...")
    classes = sorted(p.name for p in train_dir.iterdir() if p.is_dir())
    log(f"  类别数: {len(classes)}")

    # 收集所有路径和标签
    all_paths = []
    all_labels = []
    for cls in classes:
        cls_dir = train_dir / cls
        paths = sorted([p for p in cls_dir.iterdir() if p.suffix.lower() == ".webp"])
        all_paths.extend(paths)
        all_labels.extend([cls] * len(paths))

    n = len(all_paths)
    log(f"  图像总数: {n}")

    # 预分配单个连续数组
    log(f"  预分配内存: {n}×48×48×3 uint8 ≈ {n * 48 * 48 * 3 // (1024*1024)} MB")
    images_arr = np.empty((n, 48, 48, 3), dtype=np.uint8)

    log("  开始加载图像到连续数组...")
    t0 = time.time()
    for i, fp in enumerate(all_paths):
        img = Image.open(fp)
        images_arr[i] = np.array(img, dtype=np.uint8)
        if (i + 1) % 20000 == 0:
            log(f"    已加载: {i+1}/{n}  ({mem_usage()})")
    elapsed = time.time() - t0
    log(f"  加载完成! 耗时: {elapsed:.1f}s  RSS: {mem_usage()}")

    labels_arr = np.array(all_labels, dtype=object)
    return images_arr, labels_arr, classes


# ============================================================
# 分类器列表
# ============================================================

def get_classifiers():
    return [
        ("DummyClassifier", DummyClassifier(strategy="most_frequent")),
        ("KNN_k5", KNeighborsClassifier(n_neighbors=5)),
        ("RandomForest_n300", RandomForestClassifier(
            n_estimators=300, random_state=RANDOM_SEED, n_jobs=-1)),
        ("ExtraTrees_n500", ExtraTreesClassifier(
            n_estimators=500, random_state=RANDOM_SEED, n_jobs=-1)),
    ]


# ============================================================
# 主程序
# ============================================================

def main():
    log("=" * 60)
    log("实验9 Batch 1：传统特征工程 + sklearn baseline (v2)")
    log(f"RSS 启动: {mem_usage()}")
    log("=" * 60)

    # ---- 1. 定位数据 ----
    train_dir = find_data_dir("train")
    test_dir = find_data_dir("test")
    log(f"train/: {train_dir}")
    log(f"test/:  {test_dir}")

    # ---- 2. 加载数据（优化为连续数组） ----
    X_images, y_str, class_names = load_data_contiguous(train_dir)
    n_total = len(X_images)
    n_classes = len(class_names)
    log(f"X_images shape: {X_images.shape}  dtype: {X_images.dtype}  RSS: {mem_usage()}")

    # ---- 3. 标签编码 ----
    log("[标签编码]")
    label_encoder = LabelEncoder()
    y_enc = label_encoder.fit_transform(y_str)
    log(f"  编码范围: 0 ~ {y_enc.max()}")

    # 保存 label_classes.txt
    labels_path = OUTPUT_DIR / "label_classes.txt"
    with open(labels_path, "w", encoding="utf-8") as f:
        for i, name in enumerate(label_encoder.classes_):
            f.write(f"{i}\t{name}\n")
    log(f"  已保存: {labels_path}")

    # ---- 4. 划分训练/验证集（在索引层面） ----
    log("[数据划分] stratify=train_test_split, test_size=0.2")
    train_idx, val_idx = train_test_split(
        np.arange(n_total), test_size=0.2, random_state=RANDOM_SEED, stratify=y_enc,
    )
    # 提取子集（numpy 视图，共享内存；但为安全使用 copy）
    X_train = X_images[train_idx]  # 这是视图(view)
    X_val = X_images[val_idx]      # 视图
    y_train = y_enc[train_idx]
    y_val = y_enc[val_idx]
    log(f"  训练子集: {len(X_train)} 张")
    log(f"  验证集:   {len(X_val)} 张")
    log(f"  RSS 划分后: {mem_usage()}")

    # ---- 5. 遍历特征方案 × 模型 ----
    clf_list = get_classifiers()
    all_results = []  # 内存中保留全部结果用于最终报告和图
    best_model_info = None
    best_accuracy = -1.0

    for feat_name, feat_fn in FEATURE_EXTRACTORS.items():
        log(f"\n{'='*60}")
        log(f"[特征提取] {feat_name}")
        log(f"{'='*60}")

        # ---- 5a. 提取特征 ----
        t0 = time.time()

        # 批量提取训练特征
        log(f"  提取训练子集特征 ({len(X_train)} 张)...")
        train_feat_list = []
        for i in range(len(X_train)):
            train_feat_list.append(feat_fn(X_train[i]))
            if (i + 1) % 20000 == 0:
                log(f"    训练特征: {i+1}/{len(X_train)}  RSS: {mem_usage()}")
        X_train_feat = np.array(train_feat_list, dtype=np.float32)
        del train_feat_list
        gc.collect()
        log(f"  训练特征形状: {X_train_feat.shape}  RSS: {mem_usage()}")

        # 批量提取验证特征
        log(f"  提取验证集特征 ({len(X_val)} 张)...")
        val_feat_list = []
        for i in range(len(X_val)):
            val_feat_list.append(feat_fn(X_val[i]))
            if (i + 1) % 5000 == 0:
                log(f"    验证特征: {i+1}/{len(X_val)}  RSS: {mem_usage()}")
        X_val_feat = np.array(val_feat_list, dtype=np.float32)
        del val_feat_list
        gc.collect()

        feat_time = time.time() - t0
        log(f"  验证特征形状: {X_val_feat.shape}")
        log(f"  特征提取耗时: {feat_time:.1f}s  RSS: {mem_usage()}")

        # Feature-D 标准化
        scaler = None
        if feat_name == "D_融合特征":
            log("  应用 StandardScaler 标准化...")
            scaler = StandardScaler()
            X_train_feat = scaler.fit_transform(X_train_feat)
            X_val_feat = scaler.transform(X_val_feat)
            log(f"  标准化完成  RSS: {mem_usage()}")

        # ---- 5b. 训练各模型 ----
        for clf_name, clf in clf_list:
            log(f"  [{clf_name}] 训练中...")
            t0 = time.time()
            try:
                clf.fit(X_train_feat, y_train)
                train_time = time.time() - t0

                t0 = time.time()
                y_pred = clf.predict(X_val_feat)
                pred_time = time.time() - t0

                acc = accuracy_score(y_val, y_pred)
                macro_p = precision_score(y_val, y_pred, average="macro", zero_division=0)
                macro_r = recall_score(y_val, y_pred, average="macro", zero_division=0)
                macro_f1 = f1_score(y_val, y_pred, average="macro", zero_division=0)
                w_f1 = f1_score(y_val, y_pred, average="weighted", zero_division=0)

                result = {
                    "特征方案": feat_name,
                    "模型名称": clf_name,
                    "验证集accuracy": round(acc, 6),
                    "macro_precision": round(macro_p, 6),
                    "macro_recall": round(macro_r, 6),
                    "macro_f1": round(macro_f1, 6),
                    "weighted_f1": round(w_f1, 6),
                    "训练耗时(s)": round(train_time, 2),
                    "预测耗时(s)": round(pred_time, 2),
                }
                all_results.append(result)

                # 增量保存到 CSV
                save_result_row(result)

                log(f"    Acc={acc:.4f}  Macro_F1={macro_f1:.4f}  "
                    f"Weighted_F1={w_f1:.4f}  Train={train_time:.1f}s  Pred={pred_time:.1f}s")

                # 增量保存最优模型
                if acc > best_accuracy:
                    best_accuracy = acc
                    best_model_info = {
                        "特征方案": feat_name,
                        "模型名称": clf_name,
                        "accuracy": acc,
                        "macro_f1": macro_f1,
                        "weighted_f1": w_f1,
                        "classifier": clf,
                        "encoder": label_encoder,
                    }
                    model_path = MODEL_DIR / "best_traditional_model.joblib"
                    joblib.dump(clf, model_path)
                    log(f"    ★ 新的最优模型! 已保存: {model_path}")

            except Exception as e:
                log(f"    ⚠️ 失败: {e}")
                continue

        # ---- 5c. 释放本特征方案的内存 ----
        del X_train_feat, X_val_feat
        if scaler is not None:
            del scaler
        gc.collect()
        log(f"  已释放 '{feat_name}' 特征矩阵, RSS: {mem_usage()}")

    # ---- 6. 最终保存 ----
    log(f"\n{'='*60}")
    log("[最终保存]")
    log(f"{'='*60}")

    # 最优配置
    if best_model_info:
        best_config_path = OUTPUT_DIR / "best_traditional_config.txt"
        with open(best_config_path, "w", encoding="utf-8") as f:
            f.write("实验9 传统机器学习 baseline 最优配置\n" + "=" * 50 + "\n\n")
            f.write(f"特征方案: {best_model_info['特征方案']}\n")
            f.write(f"模型名称: {best_model_info['模型名称']}\n")
            f.write(f"验证集 Accuracy: {best_model_info['accuracy']:.6f}\n")
            f.write(f"验证集 Macro_F1: {best_model_info['macro_f1']:.6f}\n")
            f.write(f"验证集 Weighted_F1: {best_model_info['weighted_f1']:.6f}\n")
        log(f"  已保存: {best_config_path}")

    # 报告
    report_path = OUTPUT_DIR / "traditional_baseline_report.txt"
    report_lines = [
        "=" * 60,
        "实验9 传统机器学习 baseline 报告",
        "=" * 60,
        "",
        f"训练集路径: {train_dir}",
        f"测试集路径: {test_dir}",
        f"类别数: {n_classes}",
        f"训练总图像: {n_total}",
        f"训练子集大小: {len(X_train)}",
        f"验证集大小: {len(X_val)}",
        f"随机种子: {RANDOM_SEED}",
        f"特征方案数: {len(FEATURE_EXTRACTORS)}",
        f"分类器候选数: {len(clf_list)}",
        "",
        "--- 最优配置 ---",
    ]
    if best_model_info:
        report_lines += [
            f"最优特征方案: {best_model_info['特征方案']}",
            f"最优模型: {best_model_info['模型名称']}",
            f"最优验证 Accuracy: {best_model_info['accuracy']:.6f}",
            f"最优验证 Macro_F1: {best_model_info['macro_f1']:.6f}",
            f"最优验证 Weighted_F1: {best_model_info['weighted_f1']:.6f}",
        ]
    report_lines.append("\n--- 全部结果 (按准确率降序) ---")
    for r in sorted(all_results, key=lambda x: x["验证集accuracy"], reverse=True):
        report_lines.append(
            f"  {r['特征方案']:20s} {r['模型名称']:25s} "
            f"Acc={r['验证集accuracy']:.4f}  Macro_F1={r['macro_f1']:.4f}  "
            f"Weighted_F1={r['weighted_f1']:.4f}  "
            f"Train={r['训练耗时(s)']:.1f}s  Pred={r['预测耗时(s)']:.1f}s"
        )
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))
    log(f"  已保存: {report_path}")

    # ---- 7. 生成图表 ----
    log(f"\n[图表生成]")
    make_figure_4_3()
    make_figure_4_4()
    make_figure_4_5(all_results)
    make_figure_4_6(all_results)
    if best_model_info:
        log("  生成混淆矩阵...")
        make_figure_4_7(best_model_info, X_val, y_val, label_encoder)
    else:
        log("  跳过图4-7: 无最优模型")

    # ---- 8. 完成 ----
    log(f"\n{'='*60}")
    log("Batch 1 全部完成！")
    log(f"{'='*60}")
    if best_model_info:
        log(f"  最优特征方案: {best_model_info['特征方案']}")
        log(f"  最优模型: {best_model_info['模型名称']}")
        log(f"  最优验证 Accuracy: {best_model_info['accuracy']:.4f}")
        log(f"  最优验证 Macro_F1: {best_model_info['macro_f1']:.4f}")

    log_fh.close()


# ============================================================
# 图表函数（与 v1 相同，微调输出消息）
# ============================================================

def make_figure_4_3():
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")
    ax.text(5, 5.7, "图4-3 实验9整体技术路线", ha="center", va="top",
            fontsize=14, fontweight="bold")
    routes = [
        {"title": "传统机器学习",
         "steps": ["手工特征工程\n(RGB展平/HSV直方图/HOG/融合)", "sklearn分类器\n(KNN/LR/SVM/RF/ExtraTrees)"],
         "x": 1.5, "color": "#4285F4"},
        {"title": "ResNet CNN",
         "steps": ["残差块层级特征学习\n(Conv→BN→ReLU→残差连接)", "全局平均池化\n+ 全连接分类头"],
         "x": 5, "color": "#EA4335"},
        {"title": "Vision Transformer (ViT)",
         "steps": ["Patch Token化\n(图像分块 + 位置编码)", "Transformer编码器\n(多头自注意力 + MLP)"],
         "x": 8.5, "color": "#34A853"},
    ]
    for route in routes:
        cx, color = route["x"], route["color"]
        ax.text(cx, 5.0, route["title"], ha="center", va="center",
                fontsize=11, fontweight="bold", color=color,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=color, linewidth=2))
        ax.annotate("", xy=(cx, 4.4), xytext=(cx, 4.7),
                    arrowprops=dict(arrowstyle="->", color=color, lw=2))
        for i, step in enumerate(route["steps"]):
            y = 4.1 - i * 1.7
            ax.text(cx, y, step, ha="center", va="center", fontsize=8, color="#333333",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8F9FA", edgecolor=color, linewidth=1))
            if i == 0:
                ax.annotate("", xy=(cx, y - 0.7), xytext=(cx, y + 0.7),
                            arrowprops=dict(arrowstyle="->", color="#999999", lw=1.5))
    ax.text(5, 0.3, "↓ 迁移学习（ImageNet 预训练权重微调）",
            ha="center", va="center", fontsize=10, fontweight="bold", color="#FF6D01",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#FFF3E0", edgecolor="#FF6D01", linewidth=2))
    for cx in [1.5, 5, 8.5]:
        ax.plot([cx, cx], [1.4, 0.9], color="#CCCCCC", ls="--", lw=1)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "figure_4_3_exp9_overall_pipeline.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log("  已保存: figure_4_3_exp9_overall_pipeline.png")


def make_figure_4_4():
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.axis("off")
    ax.text(5, 5.7, "图4-4 传统图像特征提取流程", ha="center", va="top",
            fontsize=14, fontweight="bold")
    ax.text(5, 5.0, "48×48 RGB 输入图像", ha="center", va="center",
            fontsize=10, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#E8F5E9", edgecolor="#4CAF50"))
    features = [
        ("A: RGB像素展平", "展平为 6912 维向量\n→ 除以 255 归一化", 1.25, "#4285F4"),
        ("B: HSV颜色直方图", "RGB→HSV\n每通道 32 bins ≈ 96 维", 3.75, "#EA4335"),
        ("C: HOG形状特征", "RGB→灰度\norientation=9, cell=8×8\nblock=2×2, L2-Hys", 6.25, "#34A853"),
        ("D: 融合特征", "HSV直方图 + HOG\n+ RGB/HSV均值标准差\n→ StandardScaler标准化", 8.75, "#FF6D01"),
    ]
    for title, desc, cx, color in features:
        ax.text(cx, 3.5, title, ha="center", va="center", fontsize=9, fontweight="bold", color=color,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=color, lw=1.5))
        ax.text(cx, 2.2, desc, ha="center", va="center", fontsize=7, color="#555555",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8F9FA", edgecolor="#DDDDDD"))
        ax.plot([5, cx], [4.6, 4.0], color=color, lw=1.2)
        ax.plot(cx, 4.0, cx, 3.9, color=color, lw=1.2, marker="v", markersize=6)
    ax.text(5, 0.5, "sklearn 分类器 → 预测类别标签",
            ha="center", va="center", fontsize=10,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#E3F2FD", edgecolor="#1976D2"))
    for cx in [1.25, 3.75, 6.25, 8.75]:
        ax.plot([cx, cx], [1.7, 1.0], color="#BBBBBB", ls="--", lw=1)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "figure_4_4_traditional_feature_pipeline.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log("  已保存: figure_4_4_traditional_feature_pipeline.png")


def make_figure_4_5(all_results):
    sorted_r = sorted(all_results, key=lambda x: x["验证集accuracy"], reverse=True)
    top12 = sorted_r[:12]
    names = [f"{r['特征方案']}\n{r['模型名称']}" for r in top12]
    accs = [r["验证集accuracy"] for r in top12]
    fig, ax = plt.subplots(figsize=(12, 7))
    cols = plt.cm.Reds(np.linspace(0.4, 0.9, len(names)))
    bars = ax.barh(range(len(names)), accs, color=cols, edgecolor="#333333", linewidth=0.5)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("验证集 Accuracy", fontsize=11)
    ax.set_title("图4-5 传统机器学习 baseline 准确率对比（Top 12）", fontsize=14, fontweight="bold")
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height() / 2,
                f"{acc:.4f}", va="center", fontsize=8, color="#333333")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.set_xlim(0, max(accs) * 1.15)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "figure_4_5_traditional_baseline_accuracy.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log("  已保存: figure_4_5_traditional_baseline_accuracy.png")


def make_figure_4_6(all_results):
    best_by_feat = {}
    for r in all_results:
        if r["特征方案"] not in best_by_feat or r["验证集accuracy"] > best_by_feat[r["特征方案"]]["验证集accuracy"]:
            best_by_feat[r["特征方案"]] = r
    items = [best_by_feat[k] for k in sorted(best_by_feat.keys())]
    names = [r["特征方案"] for r in items]
    accs = [r["验证集accuracy"] for r in items]
    models = [r["模型名称"] for r in items]
    fig, ax = plt.subplots(figsize=(10, 6))
    cols = ["#4285F4", "#EA4335", "#34A853", "#FF6D01"]
    bars = ax.bar(range(len(names)), accs, color=cols[:len(names)], edgecolor="#333333", linewidth=0.5, width=0.5)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=10)
    ax.set_ylabel("最佳验证 Accuracy", fontsize=11)
    ax.set_title("图4-6 不同特征方案最佳准确率对比", fontsize=14, fontweight="bold")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    for bar, acc, model in zip(bars, accs, models):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{acc:.4f}\n({model})", ha="center", va="bottom", fontsize=8, color="#333333")
    ax.set_ylim(0, max(accs) * 1.2)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "figure_4_6_feature_scheme_accuracy.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log("  已保存: figure_4_6_feature_scheme_accuracy.png")


def make_figure_4_7(best_model_info, X_val, y_val, label_encoder):
    feat_name = best_model_info["特征方案"]
    # 从 joblib 文件重载模型（避免 in-memory 引用被后续训练覆盖）
    clf = joblib.load(MODEL_DIR / "best_traditional_model.joblib")
    feat_fn = FEATURE_EXTRACTORS[feat_name]
    log(f"  为混淆矩阵重新提取 '{feat_name}' 验证集特征...")
    feats = np.array([feat_fn(X_val[i]) for i in range(len(X_val))], dtype=np.float32)
    if feat_name == "D_融合特征":
        scaler = StandardScaler()
        feats = scaler.fit_transform(feats)
    y_pred = clf.predict(feats)
    cm = confusion_matrix(y_val, y_pred)
    n = len(label_encoder.classes_)
    sz = max(18, n * 0.25)
    fig, ax = plt.subplots(figsize=(sz, sz))
    ax.imshow(cm, cmap="Blues", aspect="auto")
    cnames = label_encoder.classes_
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(cnames, rotation=90, fontsize=5)
    ax.set_yticklabels(cnames, fontsize=5)
    ax.set_xlabel("预测类别", fontsize=10)
    ax.set_ylabel("真实类别", fontsize=10)
    ax.set_title(f"图4-7 最优传统模型混淆矩阵 ({feat_name} + {best_model_info['模型名称']})",
                 fontsize=12, fontweight="bold")
    fs = 3 if n > 40 else 5
    for i in range(n):
        for j in range(n):
            v = cm[i, j]
            if v > 0:
                ax.text(j, i, str(v), ha="center", va="center", fontsize=fs,
                        color="white" if v > cm.max() / 2 else "#333333")
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "figure_4_7_best_traditional_confusion_matrix.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log("  已保存: figure_4_7_best_traditional_confusion_matrix.png")


if __name__ == "__main__":
    main()
