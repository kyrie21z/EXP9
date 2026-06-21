#!/usr/bin/env python3
"""
实验9 Batch 2：ResNet 实验 (ResNet18-small 从零训练 + ImageNet 预训练微调)
"""

import sys
import time
import csv
import json
import warnings
from pathlib import Path
from datetime import datetime

import numpy as np
from PIL import Image

# ============================================================
# 配置
# ============================================================
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms, models
from torchvision.models import ResNet18_Weights
import torch.nn.functional as F

torch.manual_seed(RANDOM_SEED)
torch.cuda.manual_seed_all(RANDOM_SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 512  # 102GB VRAM 足够
NUM_WORKERS = 8

# 输出目录
OUTPUT_DIR = Path("outputs/exp9_fruit/batch2_resnet")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR = Path("models/exp9/resnet")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# 日志
LOG_PATH = OUTPUT_DIR / "run.log"
log_fh = open(LOG_PATH, "w", encoding="utf-8", buffering=1)

def log(msg: str):
    now = datetime.now().strftime("%H:%M:%S")
    line = f"[{now}] {msg}"
    print(line, flush=True)
    log_fh.write(line + "\n")
    log_fh.flush()

log(f"设备: {DEVICE}")
log(f"Batch Size: {BATCH_SIZE}")
log(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

# ============================================================
# Dataset
# ============================================================

class FruitDataset(Dataset):
    """水果分类 Dataset：按路径列表加载图像。"""
    def __init__(self, img_paths, labels, transform=None):
        self.img_paths = img_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img = Image.open(self.img_paths[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx]


def build_data():
    """构建训练/验证集，复用 Batch 1 的分割索引。"""
    train_dir = Path("train")
    classes = sorted(p.name for p in train_dir.iterdir() if p.is_dir())
    log(f"类别数: {len(classes)}")

    # 收集路径和标签
    all_paths, all_labels = [], []
    for cls_idx, cls in enumerate(classes):
        cls_dir = train_dir / cls
        for fp in sorted(cls_dir.iterdir()):
            if fp.suffix.lower() == ".webp":
                all_paths.append(str(fp))
                all_labels.append(cls_idx)

    n_total = len(all_paths)
    log(f"总图像数: {n_total}")

    # 使用与 Batch 1 相同的 split
    from sklearn.model_selection import train_test_split
    indices = np.arange(n_total)
    train_idx, val_idx = train_test_split(
        indices, test_size=0.2, random_state=RANDOM_SEED, stratify=all_labels,
    )
    log(f"训练: {len(train_idx)}  验证: {len(val_idx)}")

    # 保存 split CSV
    for name, idx_list in [("train", train_idx), ("val", val_idx)]:
        csv_path = OUTPUT_DIR / f"resnet_{name}_split.csv"
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["path", "label_idx", "label_name"])
            for i in idx_list:
                w.writerow([all_paths[i], all_labels[i], classes[all_labels[i]]])
        log(f"  已保存: {csv_path}")

    # 保存 label classes
    labels_path = OUTPUT_DIR / "resnet_label_classes.txt"
    with open(labels_path, "w") as f:
        for i, cls in enumerate(classes):
            f.write(f"{i}\t{cls}\n")

    # 还原为原始列表
    train_paths = [all_paths[i] for i in train_idx]
    train_labels = [all_labels[i] for i in train_idx]
    val_paths = [all_paths[i] for i in val_idx]
    val_labels = [all_labels[i] for i in val_idx]

    return classes, train_paths, train_labels, val_paths, val_labels


def estimate_mean_std(paths, sample_size=10000):
    """从训练集抽样估计 RGB mean/std（48×48 图像）。"""
    log("估计数据集 mean/std...")
    if len(paths) > sample_size:
        rng = np.random.default_rng(RANDOM_SEED)
        sampled = rng.choice(paths, sample_size, replace=False)
    else:
        sampled = paths
    pixels = []
    for fp in sampled:
        img = np.array(Image.open(fp), dtype=np.float32) / 255.0
        pixels.append(img.reshape(-1, 3))
    pixels = np.concatenate(pixels, axis=0)
    mean = pixels.mean(axis=0).tolist()
    std = pixels.std(axis=0).tolist()
    log(f"  Mean: [{mean[0]:.4f}, {mean[1]:.4f}, {mean[2]:.4f}]")
    log(f"  Std:  [{std[0]:.4f}, {std[1]:.4f}, {std[2]:.4f}]")
    # 保存
    with open(OUTPUT_DIR / "resnet_dataset_mean_std.txt", "w") as f:
        f.write(f"mean: {mean}\nstd: {std}\n")
    return mean, std


# ImageNet 标准值
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transforms(mean, std, img_size=48, use_imagenet_norm=False):
    """构建 train/val transforms。"""
    if use_imagenet_norm:
        m, s = IMAGENET_MEAN, IMAGENET_STD
    else:
        m, s = mean, std

    train_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
        transforms.ToTensor(),
        transforms.Normalize(mean=m, std=s),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=m, std=s),
    ])
    return train_tf, val_tf


# ============================================================
# 模型构建
# ============================================================

def build_resnet18_small_scratch(n_classes=81):
    """ResNet18-small：修改首层适配 48×48 输入，从头训练。"""
    model = models.resnet18(weights=None)
    # 修改 conv1: kernel 7→3, stride 2→1, padding 3→1
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    # 去掉 maxpool
    model.maxpool = nn.Identity()
    # 修改 fc
    model.fc = nn.Linear(model.fc.in_features, n_classes)
    return model


def build_resnet18_imagenet_finetune(n_classes=81):
    """ResNet18 ImageNet 预训练微调，输入 224×224。"""
    try:
        model = models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        log("  ImageNet V1 权重加载成功")
        pretrained_ok = True
    except Exception as e:
        log(f"  ⚠️ ImageNet 权重加载失败: {e}，使用 DEFAULT")
        try:
            model = models.resnet18(weights=ResNet18_Weights.DEFAULT)
            pretrained_ok = True
        except Exception as e2:
            log(f"  ⚠️ DEFAULT 权重也失败: {e2}，回退到随机初始化")
            model = models.resnet18(weights=None)
            pretrained_ok = False
    model.fc = nn.Linear(model.fc.in_features, n_classes)
    return model, pretrained_ok


# ============================================================
# 训练/评估工具
# ============================================================

def train_one_epoch(model, loader, optimizer, criterion, scaler=None):
    model.train()
    total_loss = 0.0
    for inputs, targets in loader:
        inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
        optimizer.zero_grad()
        if scaler is not None:
            with torch.amp.autocast("cuda"):
                outputs = model(inputs)
                loss = criterion(outputs, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
        total_loss += loss.item() * inputs.size(0)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    all_preds, all_targets = [], []
    for inputs, targets in loader:
        inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        total_loss += loss.item() * inputs.size(0)
        all_preds.append(outputs.argmax(dim=1).cpu())
        all_targets.append(targets.cpu())
    all_preds = torch.cat(all_preds)
    all_targets = torch.cat(all_targets)
    return (total_loss / len(loader.dataset), all_preds, all_targets)


def compute_metrics(preds, targets, n_classes=81):
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    acc = accuracy_score(targets, preds)
    mp = precision_score(targets, preds, average="macro", zero_division=0)
    mr = recall_score(targets, preds, average="macro", zero_division=0)
    mf1 = f1_score(targets, preds, average="macro", zero_division=0)
    wf1 = f1_score(targets, preds, average="weighted", zero_division=0)
    return {"accuracy": acc, "macro_precision": mp, "macro_recall": mr,
            "macro_f1": mf1, "weighted_f1": wf1}


# ============================================================
# 训练主循环
# ============================================================

def train_model(model, train_loader, val_loader, config, model_save_path, history_csv_path):
    """
    通用训练循环。
    config keys: epochs, lr, optimizer_name, weight_decay, scheduler_name,
                 early_stopping_patience, use_amp
    支持分阶段训练（config 的 stages 列表）。
    """
    stages = config.get("stages", [{
        "epochs": config["epochs"],
        "lr": config["lr"],
        "freeze_except": None,
    }])
    use_amp = config.get("use_amp", True)

    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda") if (use_amp and DEVICE.type == "cuda") else None

    history = []
    best_val_acc = -1.0
    best_epoch = -1
    patience_counter = 0
    global_epoch = 1

    # 打开 CSV
    csv_fh = open(history_csv_path, "w", newline="")
    csv_writer = csv.writer(csv_fh)
    csv_writer.writerow(["epoch", "stage", "train_loss", "val_loss", "val_accuracy",
                         "val_macro_f1", "val_weighted_f1", "lr", "epoch_time_s"])

    for stage_idx, stage in enumerate(stages):
        log(f"\n{'='*50}")
        log(f"阶段 {stage_idx+1}/{len(stages)}: epochs={stage['epochs']}, lr={stage['lr']}")
        if stage.get("freeze_except"):
            # 冻结除指定层外的所有参数
            freeze_except = stage["freeze_except"]
            for name, param in model.named_parameters():
                if name.startswith(freeze_except):
                    param.requires_grad = True
                else:
                    param.requires_grad = False
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            log(f"  冻结除 '{freeze_except}' 外的参数，可训练参数: {trainable:,}")
        elif stage.get("unfreeze_layers"):
            for name, param in model.named_parameters():
                param.requires_grad = True
            log(f"  解冻全部参数")

        optimizer = optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=stage["lr"], weight_decay=config.get("weight_decay", 1e-4),
        )

        scheduler = None
        sched_name = config.get("scheduler_name", "cosine")
        if sched_name == "cosine":
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=stage["epochs"])
        elif sched_name == "plateau":
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="max", factor=0.5, patience=3)

        for ep in range(stage["epochs"]):
            t0 = time.time()
            train_loss = train_one_epoch(model, train_loader, optimizer, criterion, scaler)
            val_loss, val_preds, val_targets = evaluate(model, val_loader, criterion)
            metrics = compute_metrics(val_preds.numpy(), val_targets.numpy())
            epoch_time = time.time() - t0

            current_lr = optimizer.param_groups[0]["lr"]

            row = [
                global_epoch, stage_idx + 1,
                round(train_loss, 6), round(val_loss, 6),
                round(metrics["accuracy"], 6), round(metrics["macro_f1"], 6),
                round(metrics["weighted_f1"], 6), current_lr, round(epoch_time, 1),
            ]
            history.append(row)
            csv_writer.writerow(row)
            csv_fh.flush()

            log(f"  Epoch {global_epoch:3d} | TrainLoss={train_loss:.4f} "
                f"ValLoss={val_loss:.4f} Acc={metrics['accuracy']:.4f} "
                f"MacroF1={metrics['macro_f1']:.4f} WtF1={metrics['weighted_f1']:.4f} "
                f"LR={current_lr:.2e} Time={epoch_time:.1f}s")

            # 更新 scheduler
            if scheduler:
                if sched_name == "plateau":
                    scheduler.step(metrics["accuracy"])
                else:
                    scheduler.step()

            # 最优模型保存
            if metrics["accuracy"] > best_val_acc:
                best_val_acc = metrics["accuracy"]
                best_epoch = global_epoch
                torch.save({
                    "epoch": global_epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_accuracy": best_val_acc,
                    "metrics": metrics,
                }, model_save_path)
                patience_counter = 0
                log(f"    ★ 最优模型已保存 (Acc={best_val_acc:.4f})")
            else:
                patience_counter += 1

            # Early stopping
            early_patience = config.get("early_stopping_patience", 5)
            if patience_counter >= early_patience:
                log(f"  Early stopping: {early_patience} epochs 无提升")
                break

            global_epoch += 1

        if patience_counter >= config.get("early_stopping_patience", 5):
            break

    csv_fh.close()
    return history, best_val_acc, best_epoch


# ============================================================
# 图表生成
# ============================================================

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt

_FONT_CANDIDATES = ["Microsoft YaHei", "Noto Sans CJK JP", "Noto Sans CJK SC", "DejaVu Sans"]
_AVAIL = {f.name for f in fm.fontManager.ttflist}
_SEL = "Microsoft YaHei" if "Microsoft YaHei" in _AVAIL else _FONT_CANDIDATES[-1]
matplotlib.rcParams["font.family"] = _SEL


def plot_training_curve(history, title, save_path, stages_info=None):
    """绘制训练曲线：上图 loss，下图 accuracy。"""
    epochs = [r[0] for r in history]
    train_loss = [r[2] for r in history]
    val_loss = [r[3] for r in history]
    val_acc = [r[4] for r in history]
    val_f1 = [r[5] for r in history]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

    ax1.plot(epochs, train_loss, "b-", label="训练 Loss", linewidth=1.5)
    ax1.plot(epochs, val_loss, "r-", label="验证 Loss", linewidth=1.5)
    ax1.set_ylabel("Loss", fontsize=12)
    ax1.legend(loc="upper right", fontsize=9)
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, val_acc, "g-", label="验证 Accuracy", linewidth=1.5)
    ax2.plot(epochs, val_f1, "orange", label="验证 Macro F1", linewidth=1.5)
    ax2.set_xlabel("Epoch", fontsize=12)
    ax2.set_ylabel("分数", fontsize=12)
    ax2.legend(loc="lower right", fontsize=9)
    ax2.grid(True, alpha=0.3)

    # 标注最优 epoch
    best_idx = val_acc.index(max(val_acc))
    best_ep = epochs[best_idx]
    ax2.axvline(x=best_ep, color="red", linestyle="--", alpha=0.5)
    ax2.annotate(f"最佳 Epoch {best_ep}\nAcc={val_acc[best_idx]:.4f}",
                 xy=(best_ep, val_acc[best_idx]),
                 xytext=(best_ep + 1, val_acc[best_idx] - 0.05),
                 arrowprops=dict(arrowstyle="->", color="red"), fontsize=9, color="red")

    # 阶段边界
    if stages_info:
        for stage_start_ep, label in stages_info:
            ax1.axvline(x=stage_start_ep - 0.5, color="gray", linestyle=":", alpha=0.7)
            ax1.text(stage_start_ep - 0.3, ax1.get_ylim()[1] * 0.95, label, fontsize=8, color="gray")

    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log(f"  图表已保存: {save_path}")


def plot_comparison(traditional_acc, scratch_acc, finetune_acc, save_path):
    """图4-8: ResNet vs 传统基线对比柱状图。"""
    models = ["ExtraTrees\nRGB展平", "ResNet18-small\n从零训练", "ResNet18\nImageNet微调"]
    accs = [traditional_acc, scratch_acc, finetune_acc]
    colors = ["#4285F4", "#EA4335", "#34A853"]

    fig, ax = plt.subplots(figsize=(8, 6))
    bars = ax.bar(range(3), accs, color=colors, edgecolor="#333333", linewidth=0.5, width=0.5)
    ax.set_xticks(range(3))
    ax.set_xticklabels(models, fontsize=10)
    ax.set_ylabel("验证集 Accuracy", fontsize=12)
    ax.set_title("图4-8 ResNet 与传统机器学习模型准确率对比", fontsize=14, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # 局部放大标注
    y_min = min(accs) * 0.999
    y_max = max(accs) * 1.001
    ax.set_ylim(y_min, y_max)

    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + (y_max - y_min) * 0.002,
                f"{acc:.4f}", ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.text(0.5, y_max - (y_max - y_min) * 0.05, "※ y轴局部放大", fontsize=8, color="gray",
            transform=ax.get_xaxis_transform())

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log(f"  图表已保存: {save_path}")


def plot_confusion_matrix(model, loader, class_names, title, save_path):
    """最优模型混淆矩阵。"""
    log("  生成混淆矩阵...")
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(DEVICE)
            outputs = model(inputs)
            all_preds.append(outputs.argmax(dim=1).cpu())
            all_targets.append(targets)
    all_preds = torch.cat(all_preds).numpy()
    all_targets = torch.cat(all_targets).numpy()

    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(all_targets, all_preds)
    n = len(class_names)
    sz = max(18, n * 0.25)
    fig, ax = plt.subplots(figsize=(sz, sz))
    ax.imshow(cm, cmap="Blues", aspect="auto")
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(class_names, rotation=90, fontsize=5)
    ax.set_yticklabels(class_names, fontsize=5)
    ax.set_xlabel("预测类别", fontsize=10)
    ax.set_ylabel("真实类别", fontsize=10)
    ax.set_title(title, fontsize=12, fontweight="bold")
    fs = 3 if n > 40 else 5
    for i in range(n):
        for j in range(n):
            v = cm[i, j]
            if v > 0:
                ax.text(j, i, str(v), ha="center", va="center", fontsize=fs,
                        color="white" if v > cm.max() / 2 else "#333333")
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log(f"  图表已保存: {save_path}")


# ============================================================
# 主程序
# ============================================================

def main():
    log("=" * 60)
    log("实验9 Batch 2：ResNet 实验")
    log("=" * 60)

    # ---- 数据准备 ----
    classes, train_paths, train_labels, val_paths, val_labels = build_data()
    n_classes = len(classes)

    mean, std = estimate_mean_std(train_paths)

    # ================================================================
    # 模型一：ResNet18-small 从零训练 (48×48)
    # ================================================================
    log(f"\n{'='*60}")
    log("模型一: ResNet18-small 从零训练 (48×48)")
    log(f"{'='*60}")

    train_tf_48, val_tf_48 = get_transforms(mean, std, img_size=48, use_imagenet_norm=False)
    train_ds = FruitDataset(train_paths, train_labels, transform=train_tf_48)
    val_ds = FruitDataset(val_paths, val_labels, transform=val_tf_48)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=True, prefetch_factor=2)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=NUM_WORKERS, pin_memory=True, prefetch_factor=2)

    model_scratch = build_resnet18_small_scratch(n_classes).to(DEVICE)
    n_params = sum(p.numel() for p in model_scratch.parameters())
    log(f"参数数量: {n_params:,}")

    config_scratch = {
        "stages": [{"epochs": 20, "lr": 1e-3, "freeze_except": None, "unfreeze_layers": True}],
        "epochs": 20,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "scheduler_name": "cosine",
        "early_stopping_patience": 5,
        "use_amp": True,
    }

    log("开始训练...")
    t_start = time.time()
    hist_scratch, best_acc_scratch, best_ep_scratch = train_model(
        model_scratch, train_loader, val_loader, config_scratch,
        str(MODEL_DIR / "resnet18_small_scratch_best.pt"),
        str(OUTPUT_DIR / "resnet18_small_scratch_history.csv"),
    )
    train_time_scratch = time.time() - t_start
    log(f"训练完成! 耗时: {train_time_scratch:.0f}s, 最优 Epoch: {best_ep_scratch}, Best Acc: {best_acc_scratch:.6f}")

    # 生成图表和报告
    plot_training_curve(hist_scratch,
                        "图4-6 ResNet18-small 从零训练过程曲线",
                        OUTPUT_DIR / "figure_4_6_resnet_scratch_training_curve.png")

    # 重载最优模型
    ckpt = torch.load(MODEL_DIR / "resnet18_small_scratch_best.pt", map_location=DEVICE)
    model_scratch.load_state_dict(ckpt["model_state_dict"])
    _, val_preds, val_targets = evaluate(model_scratch, val_loader, nn.CrossEntropyLoss())
    metrics_scratch = compute_metrics(val_preds.numpy(), val_targets.numpy())

    # 生成分类报告
    from sklearn.metrics import classification_report
    report = classification_report(val_targets.numpy(), val_preds.numpy(),
                                   target_names=classes, zero_division=0)
    with open(OUTPUT_DIR / "resnet18_small_scratch_classification_report.txt", "w") as f:
        f.write(report)

    # 报告
    with open(OUTPUT_DIR / "resnet18_small_scratch_report.txt", "w") as f:
        f.write("ResNet18-small 从零训练报告\n" + "=" * 40 + "\n\n")
        f.write(f"参数数量: {n_params:,}\n")
        f.write(f"训练时间: {train_time_scratch:.0f}s\n")
        f.write(f"最优 Epoch: {best_ep_scratch}\n")
        for k, v in metrics_scratch.items():
            f.write(f"{k}: {v:.6f}\n")

    plot_confusion_matrix(model_scratch, val_loader, classes,
                          "图4-9 最优 ResNet 模型混淆矩阵 (ResNet18-small 从零训练)",
                          OUTPUT_DIR / "figure_4_9_best_resnet_confusion_matrix.png")

    # ================================================================
    # 模型二：ResNet18 ImageNet 预训练微调 (224×224)
    # ================================================================
    log(f"\n{'='*60}")
    log("模型二: ResNet18 ImageNet 预训练微调 (224×224)")
    log(f"{'='*60}")

    train_tf_224, val_tf_224 = get_transforms(mean, std, img_size=224, use_imagenet_norm=True)
    train_ds_224 = FruitDataset(train_paths, train_labels, transform=train_tf_224)
    val_ds_224 = FruitDataset(val_paths, val_labels, transform=val_tf_224)
    train_loader_224 = DataLoader(train_ds_224, batch_size=BATCH_SIZE, shuffle=True,
                                  num_workers=NUM_WORKERS, pin_memory=True, prefetch_factor=2)
    val_loader_224 = DataLoader(val_ds_224, batch_size=BATCH_SIZE, shuffle=False,
                                num_workers=NUM_WORKERS, pin_memory=True, prefetch_factor=2)

    model_ft, pretrained_ok = build_resnet18_imagenet_finetune(n_classes)
    model_ft = model_ft.to(DEVICE)

    if pretrained_ok:
        config_ft = {
            "stages": [
                {"epochs": 3, "lr": 1e-3, "freeze_except": "fc"},
                {"epochs": 5, "lr": 1e-4, "freeze_except": None, "unfreeze_layers": True},
            ],
            "epochs": 8,
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "scheduler_name": "cosine",
            "early_stopping_patience": 5,
            "use_amp": True,
        }
    else:
        log("  预训练权重不可用，改为从零训练 (224×224)")
        config_ft = {
            "stages": [{"epochs": 15, "lr": 1e-3, "freeze_except": None, "unfreeze_layers": True}],
            "epochs": 15,
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "scheduler_name": "cosine",
            "early_stopping_patience": 5,
            "use_amp": True,
        }

    log("开始训练...")
    t_start = time.time()
    hist_ft, best_acc_ft, best_ep_ft = train_model(
        model_ft, train_loader_224, val_loader_224, config_ft,
        str(MODEL_DIR / "resnet18_imagenet_finetune_best.pt"),
        str(OUTPUT_DIR / "resnet18_imagenet_finetune_history.csv"),
    )
    train_time_ft = time.time() - t_start
    log(f"训练完成! 耗时: {train_time_ft:.0f}s, 最优 Epoch: {best_ep_ft}, Best Acc: {best_acc_ft:.6f}")

    # 重载最优
    ckpt_ft = torch.load(MODEL_DIR / "resnet18_imagenet_finetune_best.pt", map_location=DEVICE)
    model_ft.load_state_dict(ckpt_ft["model_state_dict"])
    _, val_preds_ft, val_targets_ft = evaluate(model_ft, val_loader_224, nn.CrossEntropyLoss())
    metrics_ft = compute_metrics(val_preds_ft.numpy(), val_targets_ft.numpy())

    # 训练曲线
    stages_info = None
    if pretrained_ok and config_ft.get("stages"):
        stages_info = [(1, "阶段1\n冻结"), (4, "阶段2\n解冻")]
    plot_training_curve(hist_ft,
                        "图4-7 ResNet18 ImageNet 预训练微调训练过程曲线",
                        OUTPUT_DIR / "figure_4_7_resnet_imagenet_finetune_training_curve.png",
                        stages_info)

    report2 = classification_report(val_targets_ft.numpy(), val_preds_ft.numpy(),
                                    target_names=classes, zero_division=0)
    with open(OUTPUT_DIR / "resnet18_imagenet_finetune_classification_report.txt", "w") as f:
        f.write(report2)

    with open(OUTPUT_DIR / "resnet18_imagenet_finetune_report.txt", "w") as f:
        f.write("ResNet18 ImageNet 预训练微调报告\n" + "=" * 40 + "\n\n")
        f.write(f"预训练权重可用: {'是' if pretrained_ok else '否'}\n")
        f.write(f"训练时间: {train_time_ft:.0f}s\n")
        f.write(f"最优 Epoch: {best_ep_ft}\n")
        for k, v in metrics_ft.items():
            f.write(f"{k}: {v:.6f}\n")

    # ================================================================
    # 对比汇总
    # ================================================================
    log(f"\n{'='*60}")
    log("与传统 baseline 对比")
    log(f"{'='*60}")

    traditional_acc = 0.999667  # Batch 1 最优
    traditional_f1 = 0.999323

    summary_path = OUTPUT_DIR / "resnet_vs_traditional_summary.csv"
    with open(summary_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method_group", "model_name", "input_or_feature", "pretrained",
                     "val_accuracy", "val_macro_f1", "val_weighted_f1",
                     "train_time_s", "best_epoch", "model_path", "notes"])
        w.writerow(["传统ML", "ExtraTrees_n500", "RGB展平6912维", "N/A",
                     traditional_acc, traditional_f1, 0.999666, 126,
                     1, "models/exp9/best_traditional_model.joblib",
                     "Batch 1 baseline"])
        w.writerow(["ResNet", "ResNet18-small", "48×48", "No",
                     round(metrics_scratch["accuracy"], 6),
                     round(metrics_scratch["macro_f1"], 6),
                     round(metrics_scratch["weighted_f1"], 6),
                     round(train_time_scratch), best_ep_scratch,
                     "models/exp9/resnet/resnet18_small_scratch_best.pt",
                     "修改conv1+去掉maxpool"])
        w.writerow(["ResNet", "ResNet18", "224×224",
                     "ImageNet" if pretrained_ok else "No",
                     round(metrics_ft["accuracy"], 6),
                     round(metrics_ft["macro_f1"], 6),
                     round(metrics_ft["weighted_f1"], 6),
                     round(train_time_ft), best_ep_ft,
                     "models/exp9/resnet/resnet18_imagenet_finetune_best.pt",
                     "分阶段微调" if pretrained_ok else "无预训练"])
    log(f"  已保存: {summary_path}")

    # 图4-8 对比
    plot_comparison(
        traditional_acc,
        metrics_scratch["accuracy"],
        metrics_ft["accuracy"],
        OUTPUT_DIR / "figure_4_8_resnet_vs_traditional_accuracy.png",
    )

    # ================================================================
    # 总报告
    # ================================================================
    report = [
        "=" * 60,
        "实验9 Batch 2 ResNet 实验总报告",
        "=" * 60, "",
        f"训练设备: {DEVICE}",
        f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}",
        f"Batch Size: {BATCH_SIZE}",
        f"类别数: {n_classes}",
        f"训练图像: {len(train_paths)}",
        f"验证图像: {len(val_paths)}",
        f"随机种子: {RANDOM_SEED}", "",
        "--- ResNet18-small 从零训练 ---",
        f"结构修改: conv1: 7×7→3×3, stride2→1, 去掉 maxpool",
        f"输入尺寸: 48×48",
        f"参数数量: {n_params:,}",
        f"训练时间: {train_time_scratch:.0f}s",
        f"最优 Epoch: {best_ep_scratch}",
        f"Val Accuracy: {metrics_scratch['accuracy']:.6f}",
        f"Val Macro_F1: {metrics_scratch['macro_f1']:.6f}",
        f"Val Weighted_F1: {metrics_scratch['weighted_f1']:.6f}", "",
        "--- ResNet18 ImageNet 预训练微调 ---",
        f"预训练权重加载: {'成功' if pretrained_ok else '失败'}",
        f"输入尺寸: 224×224",
        f"训练时间: {train_time_ft:.0f}s",
        f"最优 Epoch: {best_ep_ft}",
        f"Val Accuracy: {metrics_ft['accuracy']:.6f}",
        f"Val Macro_F1: {metrics_ft['macro_f1']:.6f}",
        f"Val Weighted_F1: {metrics_ft['weighted_f1']:.6f}", "",
        "--- 与传统 ExtraTrees baseline 对比 ---",
        f"传统 ExtraTrees Acc: {traditional_acc:.6f}",
        f"ResNet18-small Acc: {metrics_scratch['accuracy']:.6f}",
        f"ResNet18 ImageNet微调 Acc: {metrics_ft['accuracy']:.6f}",
    ]

    exceeds = metrics_scratch["accuracy"] > traditional_acc
    report.append(f"ResNet18-small 超过传统baseline: {'是 ★' if exceeds else '否'}")
    exceeds_ft = metrics_ft["accuracy"] > traditional_acc
    report.append(f"ResNet18 ImageNet微调 超过传统baseline: {'是 ★' if exceeds_ft else '否'}")
    report.append(f"\n最优 ResNet 模型路径: models/exp9/resnet/")

    report_text = "\n".join(report)
    with open(OUTPUT_DIR / "resnet_experiment_report.txt", "w") as f:
        f.write(report_text)
    log(f"  已保存: {OUTPUT_DIR / 'resnet_experiment_report.txt'}")

    # ================================================================
    # 完成
    # ================================================================
    log(f"\n{'='*60}")
    log("Batch 2 完成!")
    log(f"{'='*60}")
    log(f"  ResNet18-small 最优 Acc: {metrics_scratch['accuracy']:.4f}")
    log(f"  ResNet18 ImageNet微调 最优 Acc: {metrics_ft['accuracy']:.4f}")
    log(f"  传统 ExtraTrees Acc: {traditional_acc:.4f}")

    log_fh.close()


if __name__ == "__main__":
    main()
