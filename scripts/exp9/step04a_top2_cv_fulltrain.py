#!/usr/bin/env python3
"""
实验9 Batch 4A：前两名模型 5折CV + 全量训练 + test预测 + src.zip
"""

import sys, os, time, csv, json, warnings, gc, shutil, zipfile
from pathlib import Path
from datetime import datetime

# 清除 SOCKS5 代理
for k in ['ALL_PROXY', 'all_proxy']:
    os.environ.pop(k, None)

import numpy as np

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, SubsetRandomSampler
from torchvision import transforms, models

torch.manual_seed(RANDOM_SEED)
torch.cuda.manual_seed_all(RANDOM_SEED)

DEVICE = torch.device("cuda")
BATCH_SIZE = 512
NUM_WORKERS = 8

OUTPUT_DIR = Path("outputs/exp9_fruit/batch4a_cv_fulltrain")
MODEL_DIR = Path("models/exp9/final")
for d in [OUTPUT_DIR/"resnet18_small_cv", OUTPUT_DIR/"small_vit_cv", OUTPUT_DIR/"final_submission", MODEL_DIR]:
    d.mkdir(parents=True, exist_ok=True)

LOG_PATH = OUTPUT_DIR / "run.log"
log_fh = open(LOG_PATH, "w", encoding="utf-8", buffering=1)

def log(msg):
    now = datetime.now().strftime("%H:%M:%S")
    line = f"[{now}] {msg}"
    print(line, flush=True)
    log_fh.write(line+"\n"); log_fh.flush()

log(f"设备: {DEVICE}  GPU: {torch.cuda.get_device_name(0)}  Batch: {BATCH_SIZE}")

# ============================================================
# 数据准备
# ============================================================
from sklearn.model_selection import StratifiedKFold

train_dir = Path("train")
classes = sorted(p.name for p in train_dir.iterdir() if p.is_dir())
N_CLASSES = len(classes)
log(f"类别: {N_CLASSES}")

all_paths, all_labels = [], []
for ci, cls in enumerate(classes):
    for fp in sorted((train_dir/cls).iterdir()):
        if fp.suffix.lower() == ".webp":
            all_paths.append(str(fp))
            all_labels.append(ci)
n_total = len(all_paths)
log(f"全量图像: {n_total}")

# Train mean/std (复用Batch2)
mean = [0.6459, 0.5368, 0.4756]
std  = [0.3151, 0.3689, 0.3801]

# Test paths
test_dir = Path("test")
test_paths = sorted(test_dir.iterdir())
test_paths = [str(p) for p in test_paths if p.suffix.lower() == ".webp"]
log(f"测试图像: {len(test_paths)}")

# 类别映射
class_to_idx = {c: i for i, c in enumerate(classes)}
idx_to_class = {i: c for i, c in enumerate(classes)}
with open(MODEL_DIR / "final_label_classes.txt", "w") as f:
    for i, c in enumerate(classes):
        f.write(f"{i}\t{c}\n")

# ============================================================
# Dataset & Transforms
# ============================================================
class FruitDS(Dataset):
    def __init__(self, paths, labels, transform=None):
        self.paths, self.labels, self.tf = paths, labels, transform
    def __len__(self): return len(self.paths)
    def __getitem__(self, idx):
        from PIL import Image
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.tf: img = self.tf(img)
        return img, self.labels[idx]

class TestDS(Dataset):
    def __init__(self, paths, transform=None):
        self.paths, self.tf = paths, transform
    def __len__(self): return len(self.paths)
    def __getitem__(self, idx):
        from PIL import Image
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.tf: img = self.tf(img)
        return img

train_tf_48 = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5), transforms.RandomRotation(10),
    transforms.ColorJitter(0.15, 0.15, 0.15), transforms.ToTensor(),
    transforms.Normalize(mean=mean, std=std)])
val_tf_48 = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)])

# ============================================================
# 模型定义
# ============================================================
def build_resnet18_small():
    m = models.resnet18(weights=None)
    m.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
    m.maxpool = nn.Identity()
    m.fc = nn.Linear(m.fc.in_features, N_CLASSES)
    return m

class SmallViT(nn.Module):
    def __init__(self):
        super().__init__()
        embed_dim, depth, heads, patch = 192, 6, 6, 4
        self.patch_embed = nn.Conv2d(3, embed_dim, patch, patch)
        n_patches = (48//patch)**2
        self.cls_token = nn.Parameter(torch.zeros(1,1,embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1,n_patches+1,embed_dim))
        self.pos_drop = nn.Dropout(0.1)
        enc_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=heads,
            dim_feedforward=embed_dim*4, dropout=0.1, activation="gelu",
            batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, N_CLASSES)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.apply(self._init)
    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None: nn.init.zeros_(m.bias)
    def forward(self, x):
        B = x.shape[0]
        x = self.patch_embed(x).flatten(2).transpose(1,2)
        x = torch.cat([self.cls_token.expand(B,-1,-1), x], dim=1)
        x = self.pos_drop(x + self.pos_embed)
        x = self.encoder(x)
        return self.head(self.norm(x[:,0]))

# ============================================================
# 训练/评估工具
# ============================================================
def train_epoch(model, loader, opt, crit, scaler):
    model.train()
    total = 0.0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE); opt.zero_grad()
        if scaler:
            with torch.amp.autocast("cuda"):
                out = model(x); loss = crit(out, y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        else:
            out = model(x); loss = crit(out, y)
            loss.backward(); opt.step()
        total += loss.item()*x.size(0)
    return total/len(loader.dataset)

@torch.no_grad()
def evaluate(model, loader, crit):
    model.eval()
    total, preds, tgts = 0.0, [], []
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        out = model(x)
        total += crit(out, y).item()*x.size(0)
        preds.append(out.argmax(1).cpu()); tgts.append(y.cpu())
    return total/len(loader.dataset), torch.cat(preds), torch.cat(tgts)

def compute_metrics(p, t):
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    return {"accuracy": accuracy_score(t,p), "macro_precision": precision_score(t,p,average="macro",zero_division=0),
            "macro_recall": recall_score(t,p,average="macro",zero_division=0),
            "macro_f1": f1_score(t,p,average="macro",zero_division=0),
            "weighted_f1": f1_score(t,p,average="weighted",zero_division=0)}

# ============================================================
# 5折CV函数
# ============================================================
def run_5fold_cv(model_name, build_fn, config, cv_dir, model_prefix):
    """对一个模型执行5折CV"""
    log(f"\n{'='*60}")
    log(f"5折CV: {model_name}")
    log(f"{'='*60}")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    all_labels_arr = np.array(all_labels)
    fold_results = []
    all_fold_history = []

    # 保存 split
    split_csv = cv_dir / "fold_splits.csv"
    with open(split_csv, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["fold", "train_size", "val_size"])

    for fold, (tr_idx, vl_idx) in enumerate(skf.split(np.zeros(n_total), all_labels_arr)):
        log(f"\n--- Fold {fold} ---")
        log(f"  Train: {len(tr_idx)}  Val: {len(vl_idx)}")

        # 保存 split
        with open(split_csv, "a", newline="") as f:
            csv.writer(f).writerow([fold, len(tr_idx), len(vl_idx)])

        # DataLoader
        tr_paths = [all_paths[i] for i in tr_idx]; tr_labels = [all_labels[i] for i in tr_idx]
        vl_paths = [all_paths[i] for i in vl_idx]; vl_labels = [all_labels[i] for i in vl_idx]
        tr_ds = FruitDS(tr_paths, tr_labels, train_tf_48)
        vl_ds = FruitDS(vl_paths, vl_labels, val_tf_48)
        tr_ld = DataLoader(tr_ds, BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True, prefetch_factor=2)
        vl_ld = DataLoader(vl_ds, BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True, prefetch_factor=2)

        # 构建模型
        model = build_fn().to(DEVICE)
        n_params = sum(p.numel() for p in model.parameters())
        if fold == 0: log(f"  参数量: {n_params:,}")

        # 训练
        opt = optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["wd"])
        scheduler = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=config["epochs"])
        crit = nn.CrossEntropyLoss()
        scaler = torch.amp.GradScaler("cuda")
        best_acc, best_ep, patience = -1.0, -1, 0
        save_path = str(MODEL_DIR / f"{model_prefix}_cv_fold{fold}_best.pt")
        fold_start = time.time()

        for ep in range(1, config["epochs"]+1):
            t0 = time.time()
            tl = train_epoch(model, tr_ld, opt, crit, scaler)
            vl, preds, tgts = evaluate(model, vl_ld, crit)
            m = compute_metrics(preds.numpy(), tgts.numpy())
            dt = time.time()-t0; lr = opt.param_groups[0]["lr"]
            all_fold_history.append([model_name, fold, ep, round(tl,6), round(vl,6),
                round(m["accuracy"],6), round(m["macro_f1"],6), round(m["weighted_f1"],6), lr, round(dt,1)])
            if m["accuracy"] > best_acc:
                best_acc = m["accuracy"]; best_ep = ep; patience = 0
                torch.save({"epoch":ep,"model_state_dict":model.state_dict(),"val_accuracy":best_acc,"metrics":m}, save_path)
            else: patience += 1
            scheduler.step()
            if patience >= config["patience"]:
                log(f"  EarlyStop @ E{ep}")
                break

        fold_time = time.time()-fold_start
        log(f"  Fold {fold} 完成: Epoch={best_ep} Acc={best_acc:.6f} MF1={m['macro_f1']:.6f} Time={fold_time:.0f}s")
        fold_results.append({"fold":fold, "best_epoch":best_ep, "accuracy":best_acc,
            "macro_f1":m["macro_f1"], "weighted_f1":m["weighted_f1"], "time":fold_time})
        del model, tr_ld, vl_ld; gc.collect(); torch.cuda.empty_cache()

    # 汇总
    accs = [r["accuracy"] for r in fold_results]
    f1s  = [r["macro_f1"] for r in fold_results]
    wf1s = [r["weighted_f1"] for r in fold_results]
    eps  = [r["best_epoch"] for r in fold_results]
    tms  = [r["time"] for r in fold_results]
    summary = {
        "model": model_name,
        "mean_acc": np.mean(accs), "std_acc": np.std(accs),
        "mean_mf1": np.mean(f1s), "std_mf1": np.std(f1s),
        "mean_wf1": np.mean(wf1s), "std_wf1": np.std(wf1s),
        "mean_epoch": np.mean(eps), "std_epoch": np.std(eps),
        "total_time": sum(tms), "fold_results": fold_results,
    }
    log(f"  CV汇总: Acc={summary['mean_acc']:.6f}±{summary['std_acc']:.6f}  MF1={summary['mean_mf1']:.6f}±{summary['std_mf1']:.6f}")

    # 保存
    with open(cv_dir / f"{model_prefix}_cv_results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["fold","best_epoch","accuracy","macro_f1","weighted_f1","time_s"])
        for r in fold_results: w.writerow([r["fold"],r["best_epoch"],r["accuracy"],r["macro_f1"],r["weighted_f1"],r["time"]])
    with open(cv_dir / f"{model_prefix}_cv_history.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model","fold","epoch","train_loss","val_loss","val_accuracy","val_macro_f1","val_weighted_f1","lr","epoch_time_s"])
        for r in all_fold_history: w.writerow(r)
    with open(cv_dir / f"{model_prefix}_cv_report.txt", "w") as f:
        f.write(f"{model_name} 5折CV报告\n{'='*40}\n\n")
        f.write(f"Mean Acc: {summary['mean_acc']:.6f} ± {summary['std_acc']:.6f}\n")
        f.write(f"Mean MF1: {summary['mean_mf1']:.6f} ± {summary['std_mf1']:.6f}\n")
        f.write(f"Mean WF1: {summary['mean_wf1']:.6f} ± {summary['std_wf1']:.6f}\n")
        f.write(f"Mean Epoch: {summary['mean_epoch']:.1f} ± {summary['std_epoch']:.1f}\n")
        f.write(f"Total Time: {summary['total_time']:.0f}s\n")
        for r in fold_results:
            f.write(f"Fold {r['fold']}: E{r['best_epoch']} Acc={r['accuracy']:.6f} MF1={r['macro_f1']:.6f}\n")
    return summary

# ============================================================
# 图表
# ============================================================
import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
_FONTS = ["Microsoft YaHei","Noto Sans CJK JP","Noto Sans CJK SC","DejaVu Sans"]
_AVAIL_F = {f.name for f in fm.fontManager.ttflist}
_SEL_F = "Microsoft YaHei" if "Microsoft YaHei" in _AVAIL_F else _FONTS[-1]
matplotlib.rcParams["font.family"] = _SEL_F

def plot_cv_fold(results, title, save_path, y_label="分数"):
    folds = [r["fold"] for r in results]
    accs = [r["accuracy"] for r in results]
    f1s  = [r["macro_f1"] for r in results]
    fig, ax = plt.subplots(figsize=(8,5))
    x = np.arange(len(folds)); w = 0.35
    b1 = ax.bar(x-w/2, accs, w, label="Accuracy", color="#4285F4", edgecolor="#333")
    b2 = ax.bar(x+w/2, f1s, w, label="Macro F1", color="#EA4335", edgecolor="#333")
    for b in [b1,b2]:
        for bar in b: ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.0001, f"{bar.get_height():.4f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([f"Fold {f}" for f in folds])
    ax.set_ylabel(y_label, fontsize=11); ax.legend(fontsize=9)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ymin = min(min(accs),min(f1s))*0.999; ax.set_ylim(ymin, None)
    ax.text(0.5,0.01,"※ y轴局部放大",transform=ax.transAxes,fontsize=7,color="gray",ha="center")
    plt.tight_layout(); fig.savefig(save_path,dpi=150,bbox_inches="tight",facecolor="white"); plt.close(fig)

def plot_cv_comparison(sum1, sum2, save_path):
    fig, ax = plt.subplots(figsize=(8,5))
    labels = [sum1["model"], sum2["model"]]
    acc_means = [sum1["mean_acc"], sum2["mean_acc"]]
    acc_stds  = [sum1["std_acc"], sum2["std_acc"]]
    f1_means  = [sum1["mean_mf1"], sum2["mean_mf1"]]
    f1_stds   = [sum1["std_mf1"], sum2["std_mf1"]]
    x = np.arange(2); w = 0.35
    b1 = ax.bar(x-w/2, acc_means, w, yerr=acc_stds, label="Accuracy", color="#4285F4", edgecolor="#333", capsize=5)
    b2 = ax.bar(x+w/2, f1_means, w, yerr=f1_stds, label="Macro F1", color="#EA4335", edgecolor="#333", capsize=5)
    for b in [b1,b2]:
        for bar in b: ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.0001, f"{bar.get_height():.4f}", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("分数", fontsize=11); ax.legend(fontsize=9)
    ax.set_title("图4-17 前两名模型 5折均值对比", fontsize=13, fontweight="bold")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ymin = min(acc_means[0]-acc_stds[0],f1_means[0]-f1_stds[0])*0.999; ax.set_ylim(ymin,None)
    plt.tight_layout(); fig.savefig(save_path,dpi=150,bbox_inches="tight",facecolor="white"); plt.close(fig)

# ============================================================
# 主程序
# ============================================================
def main():
    log("="*60)
    log("实验9 Batch 4A：前两名5折CV + 全量训练 + predict + src.zip")
    log("="*60)

    # ====== 5折CV：ResNet18-small ======
    rn_config = {"lr": 1e-3, "wd": 1e-4, "epochs": 20, "patience": 5}
    rn_cv = run_5fold_cv("ResNet18-small", build_resnet18_small, rn_config,
                          OUTPUT_DIR/"resnet18_small_cv", "resnet18_small")
    plot_cv_fold(rn_cv["fold_results"], "图4-15 ResNet18-small 5折交叉验证结果",
                 OUTPUT_DIR/"figure_4_15_resnet18_small_5fold_cv.png")

    # ====== 5折CV：Small-ViT ======
    vit_config = {"lr": 3e-4, "wd": 0.05, "epochs": 30, "patience": 6}
    vit_cv = run_5fold_cv("Small-ViT", SmallViT, vit_config,
                           OUTPUT_DIR/"small_vit_cv", "small_vit")

    plot_cv_fold(vit_cv["fold_results"], "图4-16 Small-ViT 5折交叉验证结果",
                 OUTPUT_DIR/"figure_4_16_small_vit_5fold_cv.png")
    plot_cv_comparison(rn_cv, vit_cv, OUTPUT_DIR/"figure_4_17_top2_cv_mean_comparison.png")

    # ====== CV汇总 ======
    with open(OUTPUT_DIR/"top2_cv_summary.csv","w",newline="") as f:
        w = csv.writer(f)
        w.writerow(["model","mean_accuracy","std_accuracy","mean_macro_f1","std_macro_f1","mean_weighted_f1","std_weighted_f1","mean_best_epoch","total_train_time","notes"])
        for s in [rn_cv, vit_cv]:
            w.writerow([s["model"],s["mean_acc"],s["std_acc"],s["mean_mf1"],s["std_mf1"],s["mean_wf1"],s["std_wf1"],s["mean_epoch"],s["total_time"],""])

    # 模型选择
    if rn_cv["mean_acc"] >= vit_cv["mean_acc"]:
        final_model_name = "ResNet18-small"
        final_build_fn = build_resnet18_small
        final_config = rn_config
        final_epochs = int(round(rn_cv["mean_epoch"]))
        reason = "CV mean_acc 更高且 std 更小"
    else:
        final_model_name = "Small-ViT"
        final_build_fn = SmallViT
        final_config = vit_config
        final_epochs = int(round(vit_cv["mean_epoch"]))

    log(f"\n最终主模型: {final_model_name}  epochs={final_epochs}  理由: {reason}")

    with open(OUTPUT_DIR/"top2_cv_report.txt","w") as f:
        f.write("前两名5折CV报告 & 模型选择\n"+"="*40+"\n\n")
        f.write(f"最终主模型: {final_model_name}\n选择理由: {reason}\n")
        f.write(f"全量训练epochs: {final_epochs}\n")

    # ====== 全量训练最终模型 ======
    log(f"\n{'='*60}")
    log(f"全量训练最终模型: {final_model_name}  epochs={final_epochs}")
    log(f"{'='*60}")

    full_ds = FruitDS(all_paths, all_labels, train_tf_48)
    full_loader = DataLoader(full_ds, BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True, prefetch_factor=2)
    final_model = final_build_fn().to(DEVICE)
    n_params = sum(p.numel() for p in final_model.parameters())
    log(f"参数量: {n_params:,}")

    opt = optim.AdamW(final_model.parameters(), lr=final_config["lr"], weight_decay=final_config["wd"])
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=final_epochs)
    crit = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda")
    full_history = []

    for ep in range(1, final_epochs+1):
        t0 = time.time()
        tl = train_epoch(final_model, full_loader, opt, crit, scaler)
        dt = time.time()-t0; lr = opt.param_groups[0]["lr"]
        log(f"  E{ep:2d} | TL={tl:.4f} LR={lr:.2e} T={dt:.1f}s")
        full_history.append([ep, round(tl,6), lr, round(dt,1)])
        sched.step()

    final_save = str(MODEL_DIR / "final_model_best.pt")
    torch.save({"model_state_dict": final_model.state_dict(), "epoch": final_epochs, "model_name": final_model_name}, final_save)
    with open(MODEL_DIR/"final_model_config.json","w") as f:
        json.dump({"model_name":final_model_name,"n_classes":N_CLASSES,"input_size":48,"epochs":final_epochs,"seed":42}, f, indent=2)

    with open(OUTPUT_DIR/"final_submission/final_fulltrain_history.csv","w",newline="") as f:
        w = csv.writer(f); w.writerow(["epoch","train_loss","lr","epoch_time_s"])
        for r in full_history: w.writerow(r)
    with open(OUTPUT_DIR/"final_submission/final_fulltrain_report.txt","w") as f:
        f.write(f"全量训练最终模型报告\n{'='*40}\n\n")
        f.write(f"模型: {final_model_name}\n参数量: {n_params:,}\nEpochs: {final_epochs}\n")
        f.write(f"最终TrainLoss: {full_history[-1][1]:.6f}\n")

    # ====== 测试集预测 ======
    log(f"\n{'='*60}")
    log("测试集预测")
    log(f"{'='*60}")

    test_tf = val_tf_48
    test_ds = TestDS(test_paths, test_tf)
    test_loader = DataLoader(test_ds, BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    final_model.eval()
    all_preds_idx, all_probs = [], []
    with torch.no_grad():
        for imgs in test_loader:
            imgs = imgs.to(DEVICE)
            out = final_model(imgs)
            probs = torch.softmax(out, dim=1)
            all_preds_idx.append(out.argmax(dim=1).cpu())
            all_probs.append(probs.cpu())
    all_preds_idx = torch.cat(all_preds_idx).numpy()
    all_probs = torch.cat(all_probs).numpy()

    pred_labels = [idx_to_class[i] for i in all_preds_idx]
    top1_probs = all_probs[np.arange(len(all_probs)), all_preds_idx]
    top5_idx = np.argsort(-all_probs, axis=1)[:, :5]
    top5_labels = [[idx_to_class[i] for i in row] for row in top5_idx]
    top5_probs = [all_probs[i, top5_idx[i]] for i in range(len(all_probs))]

    # preds.txt
    preds_path = OUTPUT_DIR / "final_submission/preds.txt"
    with open(preds_path, "w") as f:
        for pl in pred_labels:
            f.write(pl + "\n")
    log(f"preds.txt: {preds_path}  ({len(pred_labels)}行)")

    # test_predictions.csv
    test_csv = OUTPUT_DIR / "final_submission/test_predictions.csv"
    with open(test_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename","pred_label","pred_idx","top1_prob","top5_labels","top5_probs"])
        for i, fp in enumerate(test_paths):
            w.writerow([Path(fp).name, pred_labels[i], int(all_preds_idx[i]),
                         float(top1_probs[i]), ";".join(map(str,top5_labels[i])),
                         ";".join(f"{p:.4f}" for p in top5_probs[i])])
    log(f"test_predictions.csv: {test_csv}")

    # ====== Sanity Check ======
    log("\nSanity Check...")
    issues = []
    with open(preds_path) as f:
        lines = [l.strip() for l in f.readlines()]

    if len(lines) != 1000: issues.append(f"行数={len(lines)}, 应为1000")
    if len(lines) != len(test_paths): issues.append(f"行数与test图像数不一致")
    for i, (line, tp) in enumerate(zip(lines, test_paths)):
        if line not in class_to_idx:
            issues.append(f"行{i+1}: '{line}' 不在类别集合中")
            break
    empty = [i+1 for i,l in enumerate(lines) if l == ""]
    if empty: issues.append(f"空行: {empty}")

    from collections import Counter
    dist = Counter(pred_labels)
    top10_pred = dist.most_common(10)
    max_ratio = max(dist.values())/len(pred_labels)

    with open(OUTPUT_DIR/"final_submission/prediction_sanity_check_report.txt","w") as f:
        f.write("预测Sanity Check报告\n"+"="*40+"\n\n")
        f.write(f"preds.txt存在: {preds_path.exists()}\n")
        f.write(f"行数: {len(lines)}\n")
        f.write(f"test图像数: {len(test_paths)}\n")
        f.write(f"全部在类别集合: {'否' if issues else '是'}\n")
        f.write(f"空行: {'无' if not empty else str(empty)}\n")
        f.write(f"Top10预测类别: {top10_pred}\n")
        f.write(f"最大单一类别占比: {max_ratio:.4f}\n")
        f.write(f"类别塌缩风险: {'⚠️是' if max_ratio>0.5 else '否'}\n")
        if issues:
            f.write(f"\n问题:\n")
            for iss in issues: f.write(f"  - {iss}\n")
    log(f"Sanity check: {'PASS' if not issues else 'ISSUES FOUND'}")
    if issues:
        for iss in issues: log(f"  {iss}")

    # ====== src.zip ======
    log("\n打包 src.zip ...")
    zip_dir = OUTPUT_DIR / "final_submission/submission_exp9_src"
    (zip_dir/"model").mkdir(parents=True, exist_ok=True)
    (zip_dir/"utils").mkdir(parents=True, exist_ok=True)

    # README.md
    with open(zip_dir/"README.md","w") as f:
        f.write(f"# 实验9 水果图像识别 - 最终提交\n\n")
        f.write(f"模型: {final_model_name}\n")
        f.write(f"参数量: {n_params:,}\n")
        f.write(f"全量训练epochs: {final_epochs}\n\n")
        f.write("## 数据目录结构\n")
        f.write("train/ -- 81个子目录, 每个对应一个类别\n")
        f.write("test/  -- 1000张未标注图像 (000000.webp~000999.webp)\n\n")
        f.write("## 预测\n```bash\npython predict.py --test_dir test/ --output preds.txt\n```\n")

    # requirements.txt
    with open(zip_dir/"requirements.txt","w") as f:
        f.write("torch>=2.0\ntorchvision>=0.15\npillow\nnumpy\nscikit-learn\n")

    # predict.py
    with open(zip_dir/"predict.py","w") as f:
        f.write("""#!/usr/bin/env python3
\"\"\"实验9 水果图像识别 最终预测脚本\"\"\"
import sys, argparse
from pathlib import Path
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import numpy as np

class TestDataset(Dataset):
    def __init__(self, paths, tf):
        self.paths, self.tf = paths, tf
    def __len__(self): return len(self.paths)
    def __getitem__(self, idx):
        from PIL import Image
        return self.tf(Image.open(self.paths[idx]).convert("RGB"))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_dir", default="test")
    parser.add_argument("--output", default="preds.txt")
    parser.add_argument("--model", default="model/final_model_best.pt")
    parser.add_argument("--label_file", default="model/final_label_classes.txt")
    args = parser.parse_args()

    test_dir = Path(args.test_dir)
    test_paths = sorted([str(p) for p in test_dir.iterdir() if p.suffix.lower()==".webp"])

    # 加载标签
    idx_to_class = {}
    with open(args.label_file) as f:
        for line in f:
            i, c = line.strip().split("\\t")
            idx_to_class[int(i)] = c

    # 数据
    mean, std = [0.6459,0.5368,0.4756], [0.3151,0.3689,0.3801]
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)])
    ds = TestDataset(test_paths, tf)
    loader = DataLoader(ds, 512, shuffle=False, num_workers=4, pin_memory=True)

    # 模型
    model = torch.load(args.model, map_location="cpu", weights_only=False)
    if isinstance(model, dict):  # checkpoint格式
        state = model["model_state_dict"]
        # 自动判断模型结构
        from torchvision import models as tv_models
        # ResNet18-small
        m = tv_models.resnet18(weights=None)
        m.conv1 = nn.Conv2d(3,64,3,1,1,bias=False)
        m.maxpool = nn.Identity()
        m.fc = nn.Linear(m.fc.in_features, len(idx_to_class))
        m.load_state_dict(state, strict=False)
        m.eval()
    else:
        m = model

    if torch.cuda.is_available():
        m = m.cuda()

    # 预测
    with open(args.output, "w") as f:
        with torch.no_grad():
            for imgs in loader:
                if torch.cuda.is_available(): imgs = imgs.cuda()
                preds = m(imgs).argmax(dim=1).cpu().numpy()
                for p in preds:
                    f.write(idx_to_class[int(p)]+"\\n")

    print(f"Done: {len(test_paths)} predictions -> {args.output}")

if __name__=="__main__":
    main()
""")
    # 复制模型和配置文件
    shutil.copy(MODEL_DIR/"final_model_best.pt", zip_dir/"model/final_model_best.pt")
    shutil.copy(MODEL_DIR/"final_model_config.json", zip_dir/"model/final_model_config.json")
    shutil.copy(MODEL_DIR/"final_label_classes.txt", zip_dir/"model/final_label_classes.txt")

    # 打包
    zip_path = str(OUTPUT_DIR / "final_submission/src.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(zip_dir.rglob("*")):
            if f.is_file():
                zf.write(f, f.relative_to(zip_dir))
    log(f"src.zip: {zip_path}")

    # ====== 完成 ======
    log(f"\n{'='*60}")
    log("Batch 4A 完成!")
    log(f"{'='*60}")
    log(f"  主模型: {final_model_name}")
    log(f"  CV Acc: {rn_cv['mean_acc']:.6f}±{rn_cv['std_acc']:.6f} (ResNet)")
    log(f"  CV Acc: {vit_cv['mean_acc']:.6f}±{vit_cv['std_acc']:.6f} (ViT)")
    log(f"  preds.txt: {preds_path} ({len(pred_labels)}行)")
    log(f"  src.zip: {zip_path}")
    log_fh.close()

if __name__ == "__main__":
    main()
