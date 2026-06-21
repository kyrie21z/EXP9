#!/usr/bin/env python3
"""
实验9 Batch 3：ViT 实验 (Small-ViT 从零训练 + ImageNet 预训练微调)
"""

import sys, time, csv, warnings, copy
from pathlib import Path
from datetime import datetime

import numpy as np
from PIL import Image

RANDOM_SEED = 42
torch_seed_set = False

# 输出目录
OUTPUT_DIR = Path("outputs/exp9_fruit/batch3_vit")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR = Path("models/exp9/vit")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

LOG_PATH = OUTPUT_DIR / "run.log"
log_fh = open(LOG_PATH, "w", encoding="utf-8", buffering=1)

def log(msg: str):
    now = datetime.now().strftime("%H:%M:%S")
    line = f"[{now}] {msg}"
    print(line, flush=True)
    log_fh.write(line + "\n")
    log_fh.flush()

# ============================================================
# PyTorch & timm imports
# ============================================================
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torch.nn.functional as F

torch.manual_seed(RANDOM_SEED)
torch.cuda.manual_seed_all(RANDOM_SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 512
NUM_WORKERS = 8

import timm

log(f"设备: {DEVICE}")
log(f"Batch Size: {BATCH_SIZE}")
log(f"PyTorch: {torch.__version__}, timm: {timm.__version__}")
log(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# ============================================================
# Data loading — 复用 Batch 2 split
# ============================================================

def load_split_from_csv(csv_path):
    paths, labels = [], []
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            paths.append(row["path"])
            labels.append(int(row["label_idx"]))
    return paths, labels

# 尝试复用 Batch 2 split
B2_TRAIN_CSV = Path("outputs/exp9_fruit/batch2_resnet/resnet_train_split.csv")
B2_VAL_CSV   = Path("outputs/exp9_fruit/batch2_resnet/resnet_val_split.csv")
B2_MEAN_STD  = Path("outputs/exp9_fruit/batch2_resnet/resnet_dataset_mean_std.txt")

if B2_TRAIN_CSV.exists() and B2_VAL_CSV.exists():
    log("复用 Batch 2 数据分割")
    train_paths, train_labels = load_split_from_csv(B2_TRAIN_CSV)
    val_paths, val_labels = load_split_from_csv(B2_VAL_CSV)
    # 复制到本批目录
    import shutil
    shutil.copy(B2_TRAIN_CSV, OUTPUT_DIR / "vit_train_split.csv")
    shutil.copy(B2_VAL_CSV, OUTPUT_DIR / "vit_val_split.csv")
else:
    log("重新生成数据分割...")
    train_dir = Path("train")
    classes = sorted(p.name for p in train_dir.iterdir() if p.is_dir())
    all_paths, all_labels_int = [], []
    for ci, cls in enumerate(classes):
        for fp in sorted((train_dir / cls).iterdir()):
            if fp.suffix.lower() == ".webp":
                all_paths.append(str(fp))
                all_labels_int.append(ci)
    from sklearn.model_selection import train_test_split
    indices = np.arange(len(all_paths))
    tr_idx, vl_idx = train_test_split(indices, test_size=0.2, random_state=42, stratify=all_labels_int)
    train_paths = [all_paths[i] for i in tr_idx]
    train_labels = [all_labels_int[i] for i in tr_idx]
    val_paths   = [all_paths[i] for i in vl_idx]
    val_labels   = [all_labels_int[i] for i in vl_idx]
    for name, ps, ls in [("train", train_paths, train_labels), ("val", val_paths, val_labels)]:
        with open(OUTPUT_DIR / f"vit_{name}_split.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["path", "label_idx"])
            for p, l in zip(ps, ls): w.writerow([p, l])

log(f"训练: {len(train_paths)}  验证: {len(val_paths)}")

# 复用或估计 mean/std
if B2_MEAN_STD.exists():
    log("复用 Batch 2 mean/std")
    with open(B2_MEAN_STD) as f:
        txt = f.read()
    import ast
    mean = ast.literal_eval(txt.split("\n")[0].replace("mean: ", ""))
    std  = ast.literal_eval(txt.split("\n")[1].replace("std: ", ""))
    shutil.copy(B2_MEAN_STD, OUTPUT_DIR / "vit_dataset_mean_std.txt")
else:
    # 简单估计
    log("估计 mean/std (抽样10000)...")
    rng = np.random.default_rng(RANDOM_SEED)
    sample_n = min(10000, len(train_paths))
    sampled = rng.choice(train_paths, sample_n, replace=False)
    pixels = []
    for fp in sampled:
        arr = np.array(Image.open(fp), dtype=np.float32) / 255.0
        pixels.append(arr.reshape(-1, 3))
    pixels = np.concatenate(pixels, axis=0)
    mean = pixels.mean(axis=0).tolist()
    std  = pixels.std(axis=0).tolist()
    with open(OUTPUT_DIR / "vit_dataset_mean_std.txt", "w") as f:
        f.write(f"mean: {mean}\nstd: {std}\n")
log(f"Mean: [{mean[0]:.4f}, {mean[1]:.4f}, {mean[2]:.4f}]  Std: [{std[0]:.4f}, {std[1]:.4f}, {std[2]:.4f}]")

# 保存 label classes
classes = sorted(p.name for p in Path("train").iterdir() if p.is_dir())
N_CLASSES = len(classes)
with open(OUTPUT_DIR / "vit_label_classes.txt", "w") as f:
    for i, c in enumerate(classes):
        f.write(f"{i}\t{c}\n")
log(f"类别数: {N_CLASSES}")

# ============================================================
# Dataset
# ============================================================

class FruitDataset(Dataset):
    def __init__(self, img_paths, labels, transform=None):
        self.img_paths = img_paths
        self.labels = labels
        self.transform = transform
    def __len__(self): return len(self.img_paths)
    def __getitem__(self, idx):
        img = Image.open(self.img_paths[idx]).convert("RGB")
        if self.transform: img = self.transform(img)
        return img, self.labels[idx]

def get_transforms(mean, std, img_size=48, use_imagenet_norm=False):
    m, s = (IMAGENET_MEAN, IMAGENET_STD) if use_imagenet_norm else (mean, std)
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
# Small-ViT (自定义)
# ============================================================

class PatchEmbed(nn.Module):
    def __init__(self, img_size=48, patch_size=4, in_chans=3, embed_dim=192):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.n_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
    def forward(self, x):
        x = self.proj(x)  # B, E, H/P, W/P
        x = x.flatten(2).transpose(1, 2)  # B, N, E
        return x

class SmallViT(nn.Module):
    def __init__(self, img_size=48, patch_size=4, n_classes=81,
                 embed_dim=192, depth=6, num_heads=6, mlp_ratio=4, dropout=0.1):
        super().__init__()
        self.patch_embed = PatchEmbed(img_size, patch_size, 3, embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.patch_embed.n_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=embed_dim * mlp_ratio,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, n_classes)

        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None: nn.init.zeros_(m.bias)

    def forward(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)                          # B, N, E
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)           # B, N+1, E
        x = x + self.pos_embed
        x = self.pos_drop(x)
        x = self.encoder(x)
        x = self.norm(x[:, 0])                           # cls token
        return self.head(x)

# ============================================================
# Training utils
# ============================================================

def train_one_epoch(model, loader, optimizer, criterion, scaler):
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
    return total_loss / len(loader.dataset), all_preds, all_targets

def compute_metrics(preds, targets):
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    return {
        "accuracy": accuracy_score(targets, preds),
        "macro_precision": precision_score(targets, preds, average="macro", zero_division=0),
        "macro_recall": recall_score(targets, preds, average="macro", zero_division=0),
        "macro_f1": f1_score(targets, preds, average="macro", zero_division=0),
        "weighted_f1": f1_score(targets, preds, average="weighted", zero_division=0),
    }

def train_model(model, train_loader, val_loader, config, save_path, history_csv_path):
    stages = config.get("stages", [{"epochs": config["epochs"], "lr": config["lr"]}])
    use_amp = config.get("use_amp", True)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda") if (use_amp and DEVICE.type == "cuda") else None

    history = []
    best_val_acc = -1.0
    best_epoch = -1
    patience_counter = 0
    global_epoch = 1

    csv_fh = open(history_csv_path, "w", newline="")
    cw = csv.writer(csv_fh)
    cw.writerow(["epoch", "stage", "train_loss", "val_loss", "val_accuracy",
                 "val_macro_f1", "val_weighted_f1", "lr", "epoch_time_s"])

    for stage_idx, stage in enumerate(stages):
        log(f"  阶段 {stage_idx+1}/{len(stages)}: epochs={stage['epochs']}, lr={stage['lr']}")
        # 参数解冻策略
        freeze_except = stage.get("freeze_except")
        unfreeze_last_n = stage.get("unfreeze_last_n_blocks")
        unfreeze_all_except = stage.get("unfreeze_all_except")

        if freeze_except:
            # 冻结除指定前缀外的所有参数
            for name, param in model.named_parameters():
                if name.startswith(freeze_except):
                    param.requires_grad = True
                else:
                    param.requires_grad = False
        elif unfreeze_last_n is not None:
            # 解冻最后 n 个 Transformer blocks (encoder.layers)
            blocks_total = len(model.encoder.layers) if hasattr(model, 'encoder') else 0
            to_unfreeze = set()
            if blocks_total > 0:
                for bi in range(blocks_total - unfreeze_last_n, blocks_total):
                    to_unfreeze.add(f"encoder.layers.{bi}")
            for name, param in model.named_parameters():
                param.requires_grad = any(name.startswith(prefix) for prefix in to_unfreeze)
            # head/classifier 总是可训练
            for name, param in model.named_parameters():
                if "head" in name or name.startswith("head"):
                    param.requires_grad = True
        elif unfreeze_all_except:
            for name, param in model.named_parameters():
                param.requires_grad = not name.startswith(unfreeze_all_except)
        else:
            for param in model.parameters():
                param.requires_grad = True

        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        log(f"    可训练参数: {trainable:,} / {sum(p.numel() for p in model.parameters()):,}")

        optimizer = optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=stage["lr"], weight_decay=config.get("weight_decay", 0.05))
        sched_name = config.get("scheduler_name", "cosine")
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=stage["epochs"]) \
            if sched_name == "cosine" else None

        for ep in range(stage["epochs"]):
            t0 = time.time()
            train_loss = train_one_epoch(model, train_loader, optimizer, criterion, scaler)
            val_loss, val_preds, val_targets = evaluate(model, val_loader, criterion)
            metrics = compute_metrics(val_preds.numpy(), val_targets.numpy())
            dt = time.time() - t0
            lr = optimizer.param_groups[0]["lr"]

            row = [global_epoch, stage_idx+1, round(train_loss,6), round(val_loss,6),
                   round(metrics["accuracy"],6), round(metrics["macro_f1"],6),
                   round(metrics["weighted_f1"],6), lr, round(dt,1)]
            history.append(row)
            cw.writerow(row)
            csv_fh.flush()

            log(f"    Epoch {global_epoch:3d} | TL={train_loss:.4f} VL={val_loss:.4f} "
                f"Acc={metrics['accuracy']:.4f} MF1={metrics['macro_f1']:.4f} "
                f"WF1={metrics['weighted_f1']:.4f} LR={lr:.2e} T={dt:.1f}s")

            if scheduler: scheduler.step()

            if metrics["accuracy"] > best_val_acc:
                best_val_acc = metrics["accuracy"]
                best_epoch = global_epoch
                torch.save({"epoch": global_epoch, "model_state_dict": model.state_dict(),
                            "val_accuracy": best_val_acc, "metrics": metrics}, save_path)
                patience_counter = 0
                log(f"      ★ 最优 (Acc={best_val_acc:.6f})")
            else:
                patience_counter += 1

            if patience_counter >= config.get("early_stopping_patience", 6):
                log(f"    Early stopping ({config.get('early_stopping_patience',6)} epochs 无提升)")
                break
            global_epoch += 1

        if patience_counter >= config.get("early_stopping_patience", 6):
            break

    csv_fh.close()
    return history, best_val_acc, best_epoch

# ============================================================
# 图表 (matplotlib)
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
    epochs = [r[0] for r in history]
    train_loss = [r[2] for r in history]
    val_loss = [r[3] for r in history]
    val_acc = [r[4] for r in history]
    val_f1 = [r[5] for r in history]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
    ax1.plot(epochs, train_loss, "b-", label="训练 Loss", linewidth=1.5)
    ax1.plot(epochs, val_loss, "r-", label="验证 Loss", linewidth=1.5)
    ax1.set_ylabel("Loss", fontsize=12); ax1.legend(loc="upper right", fontsize=9); ax1.grid(True, alpha=0.3)
    ax2.plot(epochs, val_acc, "g-", label="验证 Accuracy", linewidth=1.5)
    ax2.plot(epochs, val_f1, "orange", label="验证 Macro F1", linewidth=1.5)
    ax2.set_xlabel("Epoch", fontsize=12); ax2.set_ylabel("分数", fontsize=12)
    ax2.legend(loc="lower right", fontsize=9); ax2.grid(True, alpha=0.3)
    best_idx = val_acc.index(max(val_acc))
    best_ep = epochs[best_idx]
    ax2.axvline(x=best_ep, color="red", linestyle="--", alpha=0.5)
    ax2.annotate(f"最佳 Epoch {best_ep}\nAcc={val_acc[best_idx]:.4f}",
                 xy=(best_ep, val_acc[best_idx]),
                 xytext=(best_ep+1, val_acc[best_idx]-0.05),
                 arrowprops=dict(arrowstyle="->", color="red"), fontsize=9, color="red")
    if stages_info:
        for sep_ep, label in stages_info:
            ax1.axvline(x=sep_ep-0.5, color="gray", linestyle=":", alpha=0.7)
            ax1.text(sep_ep-0.3, ax1.get_ylim()[1]*0.95, label, fontsize=8, color="gray")
    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout(); fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig)
    log(f"  图表: {save_path.name}")

def plot_comparison_5way(results_dict, save_path):
    """5-way 对比柱状图"""
    names = list(results_dict.keys())
    accs = list(results_dict.values())
    colors = ["#4285F4", "#EA4335", "#34A853", "#FF6D01", "#9C27B0"]
    fig, ax = plt.subplots(figsize=(12, 7))
    bars = ax.bar(range(len(names)), accs, color=colors[:len(names)], edgecolor="#333333", linewidth=0.5, width=0.5)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=8, rotation=15)
    ax.set_ylabel("验证集 Accuracy", fontsize=12)
    ax.set_title("图4-12 传统机器学习、ResNet 与 ViT 准确率对比", fontsize=14, fontweight="bold")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    y_min = min(accs) * 0.999
    y_max = max(accs) * 1.001
    ax.set_ylim(y_min, y_max)
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+(y_max-y_min)*0.002,
                f"{acc:.6f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.text(0.5, 0.01, "※ y轴局部放大", transform=ax.transAxes, fontsize=8, color="gray", ha="center")
    plt.tight_layout(); fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig)
    log(f"  图表: {save_path.name}")

def plot_paradigm_comparison(save_path):
    """图4-13: CNN vs ViT 建模对比"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    # CNN
    ax1.set_xlim(0,10); ax1.set_ylim(0,10); ax1.axis("off")
    ax1.set_title("ResNet / CNN", fontsize=14, fontweight="bold", color="#EA4335")
    steps_cnn = [
        (5, 9, "输入图像", "#E8F5E9"),
        (5, 7.5, "卷积层\n(局部感受野)", "#FFEBEE"),
        (5, 5.5, "残差块\n(跳跃连接)", "#FFEBEE"),
        (5, 3.5, "全局平均池化", "#FFEBEE"),
        (5, 1.5, "全连接 → 分类", "#E3F2FD"),
    ]
    for x, y, text, fc in steps_cnn:
        ax1.text(x, y, text, ha="center", va="center", fontsize=9,
                 bbox=dict(boxstyle="round,pad=0.3", facecolor=fc, edgecolor="#CCCCCC"))
    for i in range(len(steps_cnn)-1):
        ax1.annotate("", xy=(5, steps_cnn[i+1][1]+0.5), xytext=(5, steps_cnn[i][1]-0.5),
                     arrowprops=dict(arrowstyle="->", color="#999999", lw=1.5))
    ax1.text(5, 0.3, "← 局部归纳偏置 →\n(平移不变性、局部连接)", ha="center", fontsize=8, color="#EA4335",
             bbox=dict(boxstyle="round,pad=0.2", facecolor="#FFF3E0", edgecolor="#EA4335", lw=1))

    # ViT
    ax2.set_xlim(0,10); ax2.set_ylim(0,10); ax2.axis("off")
    ax2.set_title("Vision Transformer / ViT", fontsize=14, fontweight="bold", color="#34A853")
    steps_vit = [
        (5, 9, "输入图像", "#E8F5E9"),
        (5, 7.5, "Patch 切分\n+ 位置编码", "#E8F5E9"),
        (5, 5.5, "Multi-Head\nSelf-Attention", "#E8F5E9"),
        (5, 3.5, "Transformer Block\n(LN + MLP)", "#E8F5E9"),
        (5, 1.5, "CLS Token → 分类", "#E3F2FD"),
    ]
    for x, y, text, fc in steps_vit:
        ax2.text(x, y, text, ha="center", va="center", fontsize=9,
                 bbox=dict(boxstyle="round,pad=0.3", facecolor=fc, edgecolor="#CCCCCC"))
    for i in range(len(steps_vit)-1):
        ax2.annotate("", xy=(5, steps_vit[i+1][1]+0.5), xytext=(5, steps_vit[i][1]-0.5),
                     arrowprops=dict(arrowstyle="->", color="#999999", lw=1.5))
    ax2.text(5, 0.3, "← 全局自注意力 →\n(长程依赖、动态权重)", ha="center", fontsize=8, color="#34A853",
             bbox=dict(boxstyle="round,pad=0.2", facecolor="#E8F5E9", edgecolor="#34A853", lw=1))

    fig.suptitle("图4-13 CNN 与 Transformer 建模方式对比", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout(); fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig)
    log(f"  图表: {save_path.name}")

def plot_confusion_matrix_vit(model, loader, class_names, title, save_path):
    log("  生成混淆矩阵...")
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for inputs, targets in loader:
            outputs = model(inputs.to(DEVICE))
            all_preds.append(outputs.argmax(dim=1).cpu())
            all_targets.append(targets)
    all_preds = torch.cat(all_preds).numpy()
    all_targets = torch.cat(all_targets).numpy()
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(all_targets, all_preds)
    n = len(class_names); sz = max(18, n*0.25)
    fig, ax = plt.subplots(figsize=(sz, sz))
    ax.imshow(cm, cmap="Blues", aspect="auto")
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(class_names, rotation=90, fontsize=5)
    ax.set_yticklabels(class_names, fontsize=5)
    ax.set_xlabel("预测类别", fontsize=10); ax.set_ylabel("真实类别", fontsize=10)
    ax.set_title(title, fontsize=12, fontweight="bold")
    fs = 3 if n > 40 else 5
    for i in range(n):
        for j in range(n):
            v = cm[i,j]
            if v>0: ax.text(j, i, str(v), ha="center", va="center", fontsize=fs,
                            color="white" if v>cm.max()/2 else "#333333")
    plt.tight_layout(); fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig)
    log(f"  图表: {save_path.name}")

# ============================================================
# 主程序
# ============================================================

def main():
    log("="*60)
    log("实验9 Batch 3：ViT 实验")
    log("="*60)

    # ---- 模型一：Small-ViT 从零训练 (48×48) ----
    log("\n" + "="*60)
    log("模型一: Small-ViT 从零训练 (48×48, patch=4)")
    log("="*60)

    train_tf_48, val_tf_48 = get_transforms(mean, std, img_size=48, use_imagenet_norm=False)
    train_ds = FruitDataset(train_paths, train_labels, transform=train_tf_48)
    val_ds   = FruitDataset(val_paths,   val_labels,   transform=val_tf_48)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=True, prefetch_factor=2)
    val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=NUM_WORKERS, pin_memory=True, prefetch_factor=2)

    model_scratch = SmallViT(img_size=48, patch_size=4, n_classes=N_CLASSES,
                             embed_dim=192, depth=6, num_heads=6, mlp_ratio=4, dropout=0.1).to(DEVICE)
    n_params = sum(p.numel() for p in model_scratch.parameters())
    log(f"参数量: {n_params:,}")

    config_scratch = {
        "stages": [{"epochs": 30, "lr": 3e-4}],
        "epochs": 30, "lr": 3e-4, "weight_decay": 0.05,
        "scheduler_name": "cosine", "early_stopping_patience": 8, "use_amp": True,
    }

    log("  开始训练 (max 30 epochs, early_stop=8)...")
    t_start = time.time()
    hist_s, best_acc_s, best_ep_s = train_model(
        model_scratch, train_loader, val_loader, config_scratch,
        str(MODEL_DIR / "small_vit_scratch_best.pt"),
        str(OUTPUT_DIR / "small_vit_scratch_history.csv"))
    train_time_s = time.time() - t_start
    log(f"  训练完成!  {train_time_s:.0f}s, 最优Epoch={best_ep_s}, Acc={best_acc_s:.6f}")

    # 重载最优
    ckpt_s = torch.load(MODEL_DIR / "small_vit_scratch_best.pt", map_location=DEVICE)
    model_scratch.load_state_dict(ckpt_s["model_state_dict"])
    _, preds_s, targets_s = evaluate(model_scratch, val_loader, nn.CrossEntropyLoss())
    metrics_s = compute_metrics(preds_s.numpy(), targets_s.numpy())

    from sklearn.metrics import classification_report
    with open(OUTPUT_DIR / "small_vit_scratch_classification_report.txt", "w") as f:
        f.write(classification_report(targets_s.numpy(), preds_s.numpy(), target_names=classes, zero_division=0))
    with open(OUTPUT_DIR / "small_vit_scratch_report.txt", "w") as f:
        f.write(f"Small-ViT 从零训练报告\n{'='*40}\n\n")
        f.write(f"结构: patch=4, embed_dim=192, depth=6, heads=6\n")
        f.write(f"参数量: {n_params:,}\n训练时间: {train_time_s:.0f}s\n最优Epoch: {best_ep_s}\n")
        for k,v in metrics_s.items(): f.write(f"{k}: {v:.6f}\n")

    plot_training_curve(hist_s, "图4-10 Small-ViT 从零训练过程曲线",
                        OUTPUT_DIR / "figure_4_10_small_vit_scratch_training_curve.png")
    plot_confusion_matrix_vit(model_scratch, val_loader, classes,
                              f"图4-14 最优 ViT 模型混淆矩阵 (Small-ViT scratch, Acc={metrics_s['accuracy']:.6f})",
                              OUTPUT_DIR / "figure_4_14_best_vit_confusion_matrix.png")

    # ---- 模型二：ViT ImageNet 预训练微调 (224×224) ----
    log("\n" + "="*60)
    log("模型二: ViT ImageNet 预训练微调 (224×224)")
    log("="*60)

    train_tf_224, val_tf_224 = get_transforms(mean, std, img_size=224, use_imagenet_norm=True)
    train_ds_224 = FruitDataset(train_paths, train_labels, transform=train_tf_224)
    val_ds_224   = FruitDataset(val_paths,   val_labels,   transform=val_tf_224)
    train_loader_224 = DataLoader(train_ds_224, batch_size=BATCH_SIZE, shuffle=True,
                                   num_workers=NUM_WORKERS, pin_memory=True, prefetch_factor=2)
    val_loader_224   = DataLoader(val_ds_224, batch_size=BATCH_SIZE, shuffle=False,
                                   num_workers=NUM_WORKERS, pin_memory=True, prefetch_factor=2)

    # 尝试加载预训练 ViT
    pretrained_ok = False
    vit_model_name = ""
    model_ft = None
    for mname in ["deit_tiny_patch16_224", "vit_tiny_patch16_224", "vit_small_patch16_224"]:
        try:
            log(f"  尝试加载: {mname} (pretrained=True)...")
            model_ft = timm.create_model(mname, pretrained=True, num_classes=N_CLASSES)
            pretrained_ok = True
            vit_model_name = mname
            log(f"  ✓ {mname} 预训练权重加载成功")
            break
        except Exception as e:
            log(f"  ✗ {mname}: {e}")

    if not pretrained_ok:
        log("  ⚠️ 所有预训练模型均失败，使用 deit_tiny 随机初始化")
        model_ft = timm.create_model("deit_tiny_patch16_224", pretrained=False, num_classes=N_CLASSES)
        vit_model_name = "deit_tiny_patch16_224 (random init)"

    model_ft = model_ft.to(DEVICE)
    n_params_ft = sum(p.numel() for p in model_ft.parameters())
    log(f"  模型: {vit_model_name}, 参数量: {n_params_ft:,}")

    if pretrained_ok:
        # 分阶段训练: 冻结→解冻
        config_ft = {
            "stages": [
                {"epochs": 3, "lr": 1e-3, "freeze_except": "head"},
                {"epochs": 5, "lr": 1e-4, "unfreeze_last_n_blocks": 2},
            ],
            "epochs": 8, "lr": 1e-3, "weight_decay": 0.05,
            "scheduler_name": "cosine", "early_stopping_patience": 6, "use_amp": True,
        }
    else:
        config_ft = {
            "stages": [{"epochs": 20, "lr": 3e-4}],
            "epochs": 20, "lr": 3e-4, "weight_decay": 0.05,
            "scheduler_name": "cosine", "early_stopping_patience": 6, "use_amp": True,
        }

    log("  开始训练...")
    t_start = time.time()
    hist_ft, best_acc_ft, best_ep_ft = train_model(
        model_ft, train_loader_224, val_loader_224, config_ft,
        str(MODEL_DIR / "vit_imagenet_finetune_best.pt"),
        str(OUTPUT_DIR / "vit_imagenet_finetune_history.csv"))
    train_time_ft = time.time() - t_start
    log(f"  训练完成!  {train_time_ft:.0f}s, 最优Epoch={best_ep_ft}, Acc={best_acc_ft:.6f}")

    ckpt_ft = torch.load(MODEL_DIR / "vit_imagenet_finetune_best.pt", map_location=DEVICE)
    model_ft.load_state_dict(ckpt_ft["model_state_dict"])
    _, preds_ft, targets_ft = evaluate(model_ft, val_loader_224, nn.CrossEntropyLoss())
    metrics_ft = compute_metrics(preds_ft.numpy(), targets_ft.numpy())

    with open(OUTPUT_DIR / "vit_imagenet_finetune_classification_report.txt", "w") as f:
        f.write(classification_report(targets_ft.numpy(), preds_ft.numpy(), target_names=classes, zero_division=0))
    with open(OUTPUT_DIR / "vit_imagenet_finetune_report.txt", "w") as f:
        f.write(f"ViT ImageNet 微调报告\n{'='*40}\n\n")
        f.write(f"模型: {vit_model_name}\n预训练: {'成功' if pretrained_ok else '失败'}\n")
        f.write(f"参数量: {n_params_ft:,}\n训练时间: {train_time_ft:.0f}s\n最优Epoch: {best_ep_ft}\n")
        for k,v in metrics_ft.items(): f.write(f"{k}: {v:.6f}\n")

    stages_info = [(1, "S1\n冻结"), (4, "S2\n解冻")] if pretrained_ok and "stages" in config_ft else None
    plot_training_curve(hist_ft, "图4-11 ViT ImageNet 预训练微调训练过程曲线",
                        OUTPUT_DIR / "figure_4_11_vit_imagenet_finetune_training_curve.png",
                        stages_info)

    # ---- 综合对比 ----
    log("\n" + "="*60)
    log("综合对比")
    log("="*60)

    # 已知结果
    trad_acc, trad_f1 = 0.999667, 0.999323
    rn_scratch_acc, rn_scratch_f1 = 0.999963, 0.999933
    rn_ft_acc, rn_ft_f1 = 0.999926, 0.999913

    # 汇总表
    summary_path = OUTPUT_DIR / "vit_vs_resnet_traditional_summary.csv"
    with open(summary_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method_group","model_name","input_or_feature","pretrained",
                     "val_accuracy","val_macro_f1","val_weighted_f1",
                     "train_time_s","best_epoch","model_path","notes"])
        for row in [
            ["传统ML","ExtraTrees_n500","RGB展平6912维","N/A",trad_acc,trad_f1,0.999666,126,1,
             "models/exp9/best_traditional_model.joblib",""],
            ["ResNet","ResNet18-small","48×48","No",rn_scratch_acc,rn_scratch_f1,0.999933,680,18,
             "models/exp9/resnet/resnet18_small_scratch_best.pt","修改conv1"],
            ["ResNet","ResNet18","224×224","ImageNet",rn_ft_acc,rn_ft_f1,0.999913,279,6,
             "models/exp9/resnet/resnet18_imagenet_finetune_best.pt","分阶段微调"],
            ["ViT","Small-ViT","48×48,patch4","No",
             round(metrics_s["accuracy"],6),round(metrics_s["macro_f1"],6),
             round(metrics_s["weighted_f1"],6),round(train_time_s),best_ep_s,
             "models/exp9/vit/small_vit_scratch_best.pt",f"{n_params:,} params"],
            ["ViT",vit_model_name,"224×224","ImageNet" if pretrained_ok else "No",
             round(metrics_ft["accuracy"],6),round(metrics_ft["macro_f1"],6),
             round(metrics_ft["weighted_f1"],6),round(train_time_ft),best_ep_ft,
             "models/exp9/vit/vit_imagenet_finetune_best.pt","分阶段" if pretrained_ok else ""],
        ]: w.writerow(row)
    log(f"  已保存: {summary_path}")

    # 5-way 对比图
    plot_comparison_5way({
        "ExtraTrees\nRGB展平": trad_acc,
        "ResNet18-small\n从零训练": rn_scratch_acc,
        "ResNet18\nImageNet微调": rn_ft_acc,
        "Small-ViT\n从零训练": metrics_s["accuracy"],
        "ViT\nImageNet微调": metrics_ft["accuracy"],
    }, OUTPUT_DIR / "figure_4_12_traditional_resnet_vit_accuracy.png")

    # CNN vs ViT 范式对比图
    plot_paradigm_comparison(OUTPUT_DIR / "figure_4_13_resnet_vit_paradigm_comparison.png")

    # ---- 总报告 ----
    report = [
        "="*60, "实验9 Batch 3 ViT 实验总报告", "="*60, "",
        f"训练设备: {DEVICE}",
        f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}",
        f"Batch Size: {BATCH_SIZE}",
        f"类别数: {N_CLASSES}",
        f"训练: {len(train_paths)}  验证: {len(val_paths)}", "",
        "--- Small-ViT 从零训练 ---",
        f"结构: patch_size=4, embed_dim=192, depth=6, heads=6, mlp_ratio=4",
        f"参数量: {n_params:,}",
        f"训练时间: {train_time_s:.0f}s  最优Epoch: {best_ep_s}",
        f"Val Acc: {metrics_s['accuracy']:.6f}",
        f"Val Macro_F1: {metrics_s['macro_f1']:.6f}",
        f"Val Weighted_F1: {metrics_s['weighted_f1']:.6f}", "",
        "--- ViT ImageNet 预训练微调 ---",
        f"模型: {vit_model_name}  预训练加载: {'成功' if pretrained_ok else '失败'}",
        f"参数量: {n_params_ft:,}",
        f"训练时间: {train_time_ft:.0f}s  最优Epoch: {best_ep_ft}",
        f"Val Acc: {metrics_ft['accuracy']:.6f}",
        f"Val Macro_F1: {metrics_ft['macro_f1']:.6f}",
        f"Val Weighted_F1: {metrics_ft['weighted_f1']:.6f}", "",
        "--- 对比 ---",
        f"传统 ExtraTrees:  {trad_acc:.6f}",
        f"ResNet18-small:   {rn_scratch_acc:.6f}",
        f"ResNet18 finetune:{rn_ft_acc:.6f}",
        f"Small-ViT:        {metrics_s['accuracy']:.6f}",
        f"ViT finetune:     {metrics_ft['accuracy']:.6f}",
        "",
        f"ViT 是否超过传统baseline: {'是' if metrics_s['accuracy']>trad_acc or metrics_ft['accuracy']>trad_acc else '否'}",
        f"ViT 是否超过ResNet18-small: {'是' if metrics_s['accuracy']>rn_scratch_acc or metrics_ft['accuracy']>rn_scratch_acc else '否'}",
        "",
        f"最优 ViT 权重: models/exp9/vit/",
        "建议进入 Batch 4: 综合对比与最终提交",
    ]
    with open(OUTPUT_DIR / "vit_experiment_report.txt", "w") as f:
        f.write("\n".join(report))
    log(f"  已保存: vit_experiment_report.txt")

    log(f"\n{'='*60}")
    log("Batch 3 完成!")
    log(f"{'='*60}")
    log(f"  Small-ViT scratch Acc: {metrics_s['accuracy']:.6f}")
    log(f"  ViT ImageNet微调 Acc:  {metrics_ft['accuracy']:.6f}")
    log_fh.close()

if __name__ == "__main__":
    main()
