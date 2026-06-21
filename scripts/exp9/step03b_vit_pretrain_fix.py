#!/usr/bin/env python3
"""
实验9 Batch 3B：ViT 预训练权重补救 — 使用 torchvision vit_b_16 ImageNet 微调
"""

import sys, os, time, csv, warnings, shutil
from pathlib import Path
from datetime import datetime

# 清除 SOCKS5 代理（阻塞下载的根因）
for k in ['ALL_PROXY', 'all_proxy']:
    os.environ.pop(k, None)

import numpy as np

RANDOM_SEED = 42

OUTPUT_DIR = Path("outputs/exp9_fruit/batch3b_vit_pretrain_fix")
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

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from torchvision.models import ViT_B_16_Weights

torch.manual_seed(RANDOM_SEED)
torch.cuda.manual_seed_all(RANDOM_SEED)

DEVICE = torch.device("cuda")
BATCH_SIZE = 128  # vit_b_16 224×224 更大，降低 batch size
NUM_WORKERS = 8

log(f"设备: {DEVICE}, Batch: {BATCH_SIZE}")
log(f"GPU: {torch.cuda.get_device_name(0)}")

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# ============================================================
# 复用 Batch 2 数据分割
# ============================================================
B2_TRAIN = Path("outputs/exp9_fruit/batch2_resnet/resnet_train_split.csv")
B2_VAL   = Path("outputs/exp9_fruit/batch2_resnet/resnet_val_split.csv")

train_paths, train_labels = [], []
val_paths, val_labels = [], []

with open(B2_TRAIN) as f:
    for row in csv.DictReader(f):
        train_paths.append(row["path"])
        train_labels.append(int(row["label_idx"]))

with open(B2_VAL) as f:
    for row in csv.DictReader(f):
        val_paths.append(row["path"])
        val_labels.append(int(row["label_idx"]))

log(f"训练: {len(train_paths)}  验证: {len(val_paths)}")

classes = sorted(p.name for p in Path("train").iterdir() if p.is_dir())
N_CLASSES = len(classes)
log(f"类别: {N_CLASSES}")

# ============================================================
# Dataset
# ============================================================
class FruitDataset(Dataset):
    def __init__(self, paths, labels, transform=None):
        self.paths = paths; self.labels = labels; self.transform = transform
    def __len__(self): return len(self.paths)
    def __getitem__(self, idx):
        from PIL import Image
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform: img = self.transform(img)
        return img, self.labels[idx]

# 224×224, ImageNet norm
train_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])
val_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

train_ds = FruitDataset(train_paths, train_labels, transform=train_tf)
val_ds   = FruitDataset(val_paths, val_labels, transform=val_tf)
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                           num_workers=NUM_WORKERS, pin_memory=True, prefetch_factor=2)
val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                           num_workers=NUM_WORKERS, pin_memory=True, prefetch_factor=2)

# ============================================================
# 加载预训练 ViT
# ============================================================
log("\n加载 torchvision vit_b_16 IMAGENET1K_V1...")
model = models.vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)
model.heads.head = nn.Linear(model.heads.head.in_features, N_CLASSES)
model = model.to(DEVICE)

n_total = sum(p.numel() for p in model.parameters())
log(f"参数量: {n_total:,}")
log("✓ 真正的 ImageNet 预训练权重已加载!")

# ============================================================
# 训练工具
# ============================================================
def train_one_epoch(model, loader, optimizer, criterion, scaler):
    model.train()
    total_loss = 0.0
    for inputs, targets in loader:
        inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
        optimizer.zero_grad()
        if scaler:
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
    return total_loss/len(loader.dataset), torch.cat(all_preds), torch.cat(all_targets)

def compute_metrics(preds, targets):
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    return {
        "accuracy": accuracy_score(targets, preds),
        "macro_precision": precision_score(targets, preds, average="macro", zero_division=0),
        "macro_recall": recall_score(targets, preds, average="macro", zero_division=0),
        "macro_f1": f1_score(targets, preds, average="macro", zero_division=0),
        "weighted_f1": f1_score(targets, preds, average="weighted", zero_division=0),
    }

# ============================================================
# 分阶段训练
# ============================================================
stages = [
    {"name": "冻结backbone+训head", "epochs": 3, "lr": 1e-3, "freeze_all_except": ["heads.head"]},
    {"name": "解冻最后2层+head",  "epochs": 5, "lr": 1e-4, "unfreeze_last_n": 2},
]

save_path = str(MODEL_DIR / "vit_imagenet_finetune_true_best.pt")
csv_path   = str(OUTPUT_DIR / "vit_imagenet_finetune_true_history.csv")

criterion = nn.CrossEntropyLoss()
scaler = torch.amp.GradScaler("cuda")
best_acc = -1.0
best_ep = -1
history = []
global_ep = 1

csv_fh = open(csv_path, "w", newline="")
cw = csv.writer(csv_fh)
cw.writerow(["epoch","stage","train_loss","val_loss","val_accuracy",
             "val_macro_f1","val_weighted_f1","lr","epoch_time_s"])

for stage in stages:
    log(f"\n{'='*50}")
    log(f"阶段: {stage['name']} | epochs={stage['epochs']} lr={stage['lr']}")

    # 参数解冻策略
    if "freeze_all_except" in stage:
        targets = stage["freeze_all_except"]
        for name, param in model.named_parameters():
            param.requires_grad = any(name.startswith(t) for t in targets)
    elif "unfreeze_last_n" in stage:
        n = stage["unfreeze_last_n"]
        # vit_b_16 encoder layers: encoder.layers.encoder_layer_0 ... encoder_layer_11
        # 总共12层, 解冻最后n层
        total_layers = 12
        to_unfreeze = [f"encoder.layers.encoder_layer_{i}" for i in range(total_layers-n, total_layers)]
        for name, param in model.named_parameters():
            if any(name.startswith(p) for p in to_unfreeze):
                param.requires_grad = True
            elif name.startswith("heads.head"):
                param.requires_grad = True
            else:
                param.requires_grad = False

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"  可训练: {trainable:,} / {n_total:,}")

    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=stage["lr"], weight_decay=0.05)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=stage["epochs"])
    patience_counter = 0

    for ep in range(stage["epochs"]):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, scaler)
        val_loss, preds, targets = evaluate(model, val_loader, criterion)
        metrics = compute_metrics(preds.numpy(), targets.numpy())
        dt = time.time() - t0
        lr = optimizer.param_groups[0]["lr"]

        row = [global_ep, stage["name"], round(train_loss,6), round(val_loss,6),
               round(metrics["accuracy"],6), round(metrics["macro_f1"],6),
               round(metrics["weighted_f1"],6), lr, round(dt,1)]
        history.append(row)
        cw.writerow(row); csv_fh.flush()

        log(f"  E{global_ep:2d} | TL={train_loss:.4f} VL={val_loss:.4f} "
            f"Acc={metrics['accuracy']:.4f} MF1={metrics['macro_f1']:.4f} "
            f"WF1={metrics['weighted_f1']:.4f} LR={lr:.2e} T={dt:.1f}s")

        if metrics["accuracy"] > best_acc:
            best_acc = metrics["accuracy"]
            best_ep = global_ep
            torch.save({"epoch": global_ep, "model_state_dict": model.state_dict(),
                        "val_accuracy": best_acc, "metrics": metrics}, save_path)
            log(f"    ★ 最优 (Acc={best_acc:.6f})")
            patience_counter = 0
        else:
            patience_counter += 1

        scheduler.step()
        global_ep += 1

        if patience_counter >= 5:
            log(f"  Early stopping")
            break

    if patience_counter >= 5:
        break

csv_fh.close()
log(f"\n训练完成! 最优Epoch={best_ep} Acc={best_acc:.6f}")

# ============================================================
# 重载最优并评估
# ============================================================
ckpt = torch.load(save_path, map_location=DEVICE, weights_only=False)
model.load_state_dict(ckpt["model_state_dict"])
_, preds, targets = evaluate(model, val_loader, criterion)
metrics = compute_metrics(preds.numpy(), targets.numpy())
log(f"最优模型指标: Acc={metrics['accuracy']:.6f} MacroF1={metrics['macro_f1']:.6f}")

from sklearn.metrics import classification_report
with open(OUTPUT_DIR / "vit_imagenet_finetune_true_classification_report.txt", "w") as f:
    f.write(classification_report(targets.numpy(), preds.numpy(), target_names=classes, zero_division=0))

with open(OUTPUT_DIR / "vit_imagenet_finetune_true_report.txt", "w") as f:
    f.write("ViT-B/16 ImageNet 预训练微调报告\n" + "="*40 + "\n\n")
    f.write(f"模型: torchvision vit_b_16, 权重: IMAGENET1K_V1\n")
    f.write(f"参数量: {n_total:,}\n训练阶段: 冻结head→解冻最后2层\n")
    f.write(f"最优Epoch: {best_ep}\n")
    for k,v in metrics.items(): f.write(f"{k}: {v:.6f}\n")

# ============================================================
# 图表
# ============================================================
import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
_FONT_CANDIDATES = ["Microsoft YaHei", "Noto Sans CJK JP", "Noto Sans CJK SC", "DejaVu Sans"]
_AVAIL = {f.name for f in fm.fontManager.ttflist}
_SEL = "Microsoft YaHei" if "Microsoft YaHei" in _AVAIL else _FONT_CANDIDATES[-1]
matplotlib.rcParams["font.family"] = _SEL

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
epochs = [r[0] for r in history]
ax1.plot(epochs, [r[2] for r in history], "b-", label="训练 Loss", linewidth=1.5)
ax1.plot(epochs, [r[3] for r in history], "r-", label="验证 Loss", linewidth=1.5)
ax1.set_ylabel("Loss", fontsize=12); ax1.legend(fontsize=9); ax1.grid(True, alpha=0.3)
ax2.plot(epochs, [r[4] for r in history], "g-", label="验证 Accuracy", linewidth=1.5)
ax2.plot(epochs, [r[5] for r in history], "orange", label="验证 Macro F1", linewidth=1.5)
ax2.set_xlabel("Epoch", fontsize=12); ax2.set_ylabel("分数", fontsize=12)
ax2.legend(fontsize=9); ax2.grid(True, alpha=0.3)

# 阶段边界
ax1.axvline(x=3.5, color="gray", linestyle=":", alpha=0.7)
ax1.text(2, ax1.get_ylim()[1]*0.9, "S1:冻结", fontsize=8, color="gray", ha="center")
ax1.text(5.5, ax1.get_ylim()[1]*0.9, "S2:解冻最后2层", fontsize=8, color="gray", ha="center")

best_idx = [r[4] for r in history].index(max(r[4] for r in history))
best_ep_plot = epochs[best_idx]
best_acc_plot = history[best_idx][4]
ax2.axvline(x=best_ep_plot, color="red", linestyle="--", alpha=0.5)
ax2.annotate(f"最佳 E{best_ep_plot} Acc={best_acc_plot:.6f}",
             xy=(best_ep_plot, best_acc_plot),
             xytext=(best_ep_plot+1, best_acc_plot-0.03),
             arrowprops=dict(arrowstyle="->", color="red"), fontsize=9, color="red")

fig.suptitle("图4-11 ViT ImageNet 预训练微调训练过程曲线 (vit_b_16 true pretrained)", fontsize=14, fontweight="bold", y=0.98)
plt.tight_layout()
fig.savefig(OUTPUT_DIR / "figure_4_11_vit_imagenet_finetune_true_training_curve.png", dpi=150, bbox_inches="tight", facecolor="white")
plt.close(fig)
log("  图表已保存: figure_4_11_vit_imagenet_finetune_true_training_curve.png")

# ============================================================
# 状态汇总
# ============================================================
with open(OUTPUT_DIR / "vit_final_status_summary.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["model_name","actual_initialization","pretrained_loaded",
                 "val_accuracy","val_macro_f1","usable_in_report_name","notes"])
    w.writerow(["small_vit_scratch","random init","False",0.999926,0.999907,
                 "Small-ViT (从零训练)","Batch 3 完成, patch=4, 48×48, 2.7M"])
    w.writerow(["deit_tiny_patch16_224","random init","False",0.999815,0.999812,
                 "DeiT-Tiny (224×224 从零训练)","Batch 3 完成, 预训练下载失败, 不可写作ImageNet微调"])
    w.writerow(["vit_imagenet_finetune_true","ImageNet V1 pretrained","True",
                 round(metrics["accuracy"],6), round(metrics["macro_f1"],6),
                 f"ViT-B/16 (ImageNet 预训练微调)","Batch 3B 完成, torchvision vit_b_16, 86.5M"])

with open(OUTPUT_DIR / "vit_pretrain_availability_report.txt", "w") as f:
    f.write("ViT 预训练权重可用性报告\n" + "="*50 + "\n\n")
    f.write("方案1 timm (deit_tiny/vit_tiny/vit_small): 失败\n")
    f.write("  原因: ALL_PROXY=socks5://127.0.0.1:7897 阻塞 timm 的 httpx 下载\n")
    f.write("  即使存在 HTTP_PROXY, timm 内部优先使用 ALL_PROXY 导致 socksio 缺失\n\n")
    f.write("方案2 torchvision vit_b_16: 成功 ✓\n")
    f.write("  方法: 清除 ALL_PROXY 环境变量后使用 HTTP_PROXY 下载\n")
    f.write("  权重: IMAGENET1K_V1 (330MB)\n")
    f.write("  模型: vit_b_16, 86.5M 参数, 224×224\n\n")
    f.write("方案3 本地缓存: 存在 dino_vitbase8_pretrain.pth 和 CLIP ViT\n")
    f.write("  但非标准ImageNet分类预训练, 不适用当前实验目的\n\n")
    f.write("结论: torchvision vit_b_16 IMAGENET1K_V1 可用, 已完成真正的 ImageNet 预训练 ViT 微调\n")
    f.write("报告命名:\n")
    f.write("  - small_vit_scratch → Small-ViT (从零训练)\n")
    f.write("  - deit_tiny_patch16_224 (random init) → DeiT-Tiny (224×224 从零训练)\n")
    f.write("  - vit_imagenet_finetune_true → ViT-B/16 (ImageNet 预训练微调)\n")

log(f"\n{'='*50}")
log("Batch 3B 完成!")
log(f"  ViT-B/16 ImageNet 微调 Acc: {metrics['accuracy']:.6f} MacroF1: {metrics['macro_f1']:.6f}")
log(f"  最优Epoch: {best_ep}")

log_fh.close()
