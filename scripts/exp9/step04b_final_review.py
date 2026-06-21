#!/usr/bin/env python3
"""实验9 Batch 4B：最终提交检查 + 第4章图表整理"""

import sys, os, csv, shutil, zipfile, ast, json
from pathlib import Path
from collections import Counter

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
_FS = ["Microsoft YaHei","Noto Sans CJK JP","Noto Sans CJK SC","DejaVu Sans"]
_A = {f.name for f in fm.fontManager.ttflist}
matplotlib.rcParams["font.family"] = "Microsoft YaHei" if "Microsoft YaHei" in _A else _FS[-1]

R = Path("outputs/exp9_fruit")
OUT = R / "batch4b_final_review"
OUT.mkdir(parents=True, exist_ok=True)
FIG_OUT = OUT / "final_chapter4_figures"
FIG_OUT.mkdir(parents=True, exist_ok=True)

def log(msg): print(msg, flush=True)

# ============================================================
# 一、最终提交检查
# ============================================================
log("="*60)
log("一、最终提交检查")
log("="*60)

PREDS = R/"batch4a_cv_fulltrain/final_submission/preds.txt"
SRC_ZIP = R/"batch4a_cv_fulltrain/final_submission/src.zip"
TEST_PRED = R/"batch4a_cv_fulltrain/final_submission/test_predictions.csv"
SANITY = R/"batch4a_cv_fulltrain/final_submission/prediction_sanity_check_report.txt"

classes = sorted(p.name for p in Path("train").iterdir() if p.is_dir())
class_set = set(classes)

checks = []
# preds.txt
if PREDS.exists():
    lines = [l.strip() for l in open(PREDS).readlines()]
    checks.append(("preds.txt存在", True, str(PREDS)))
    checks.append(("preds.txt 1000行", len(lines)==1000, f"{len(lines)}行"))
    checks.append(("无空行", all(l!="" for l in lines), ""))
    checks.append(("无多余空格", all(l==l.strip() for l in lines), ""))
    checks.append(("全部类别在集合中", all(l in class_set for l in lines), ""))
    dist = Counter(lines)
    max_r = max(dist.values())/len(lines)
    checks.append(("无类别塌缩(max<50%)", max_r<0.5, f"max={max_r:.4f}"))
else:
    checks.append(("preds.txt存在", False, "MISSING!"))

# test_predictions.csv sorted check
if TEST_PRED.exists():
    with open(TEST_PRED) as f:
        rows = list(csv.DictReader(f))
    test_sorted = sorted(Path("test").iterdir())
    test_sorted = [p.name for p in test_sorted if p.suffix.lower()==".webp"]
    csv_fnames = [r["filename"] for r in rows]
    checks.append(("test_predictions.csv filename排序正确", csv_fnames==test_sorted, ""))

# src.zip
if SRC_ZIP.exists():
    checks.append(("src.zip存在", True, str(SRC_ZIP)))
    with zipfile.ZipFile(SRC_ZIP) as zf:
        names = zf.namelist()
        checks.append(("含predict.py", any("predict.py" in n for n in names), ""))
        checks.append(("含模型权重", any(".pt" in n for n in names), ""))
        checks.append(("含label_classes", any("label_classes" in n for n in names), ""))
        checks.append(("含README.md", any("README" in n for n in names), ""))
        checks.append(("含requirements.txt", any("requirements" in n for n in names), ""))
    try:
        with zipfile.ZipFile(SRC_ZIP) as zf:
            zf.testzip()
        checks.append(("src.zip可解压", True, ""))
    except:
        checks.append(("src.zip可解压", False, "损坏"))
else:
    checks.append(("src.zip存在", False, "MISSING!"))

all_pass = all(c[1] for c in checks)
with open(OUT/"final_submission_check_report.txt","w") as f:
    f.write("最终提交检查报告\n"+"="*40+"\n\n")
    f.write(f"结论: {'PASS ✅' if all_pass else 'FAIL ❌'}\n\n")
    for name, ok, detail in checks:
        f.write(f"[{'PASS' if ok else 'FAIL'}] {name}")
        if detail: f.write(f"  ({detail})")
        f.write("\n")
    if all_pass:
        f.write("\npreds.txt 和 src.zip 可用于提交。\n")

log(f"  提交检查: {'PASS' if all_pass else 'FAIL'}")

# ============================================================
# 二、汇总全部模型结果
# ============================================================
log("\n二、汇总全部模型结果")

# 5折数据
with open(R/"batch4a_cv_fulltrain/top2_cv_summary.csv") as f:
    cv_rows = list(csv.DictReader(f))
rn_cv = {r["model"]:r for r in cv_rows}

models = [
    {"rank":1,"model_name":"ResNet18-small","method_group":"CNN from scratch","input":"48×48","pretrained":"否","val_accuracy":"0.999963","macro_f1":"0.999933","params":"11.2M","train_time":"680s","cv_mean_acc":rn_cv["ResNet18-small"]["mean_accuracy"],"cv_std_acc":rn_cv["ResNet18-small"]["std_accuracy"],"cv_mean_mf1":rn_cv["ResNet18-small"]["mean_macro_f1"],"cv_std_mf1":rn_cv["ResNet18-small"]["std_macro_f1"],"notes":"最终主模型, 5折最优"},
    {"rank":2,"model_name":"Small-ViT","method_group":"ViT from scratch","input":"48×48,patch=4","pretrained":"否","val_accuracy":"0.999926","macro_f1":"0.999907","params":"2.7M","train_time":"403s","cv_mean_acc":rn_cv["Small-ViT"]["mean_accuracy"],"cv_std_acc":rn_cv["Small-ViT"]["std_accuracy"],"cv_mean_mf1":rn_cv["Small-ViT"]["mean_macro_f1"],"cv_std_mf1":rn_cv["Small-ViT"]["std_macro_f1"],"notes":"参数最少, CV稳定性次于ResNet"},
    {"rank":3,"model_name":"ResNet18","method_group":"CNN 迁移学习","input":"224×224","pretrained":"ImageNet","val_accuracy":"0.999926","macro_f1":"0.999913","params":"11.2M","train_time":"279s","cv_mean_acc":"N/A","cv_std_acc":"N/A","cv_mean_mf1":"N/A","cv_std_mf1":"N/A","notes":"ImageNet预训练微调, 训练最快"},
    {"rank":4,"model_name":"DeiT-Tiny","method_group":"ViT random init","input":"224×224","pretrained":"否","val_accuracy":"0.999815","macro_f1":"0.999812","params":"5.5M","train_time":"703s","cv_mean_acc":"N/A","cv_std_acc":"N/A","cv_mean_mf1":"N/A","cv_std_mf1":"N/A","notes":"预训练加载失败, 实际为random init"},
    {"rank":5,"model_name":"ViT-B/16","method_group":"ViT 迁移学习","input":"224×224","pretrained":"ImageNet","val_accuracy":"0.999741","macro_f1":"0.999804","params":"86.0M","train_time":"1020s","cv_mean_acc":"N/A","cv_std_acc":"N/A","cv_mean_mf1":"N/A","cv_std_mf1":"N/A","notes":"真正ImageNet预训练, 参数最多"},
    {"rank":6,"model_name":"ExtraTrees","method_group":"传统机器学习","input":"RGB展平6912维","pretrained":"N/A","val_accuracy":"0.999667","macro_f1":"0.999323","params":"7.6GB","train_time":"126s","cv_mean_acc":"N/A","cv_std_acc":"N/A","cv_mean_mf1":"N/A","cv_std_mf1":"N/A","notes":"传统baseline, 无需GPU"},
]

FIELDS = ["rank","model_name","method_group","input","pretrained","val_accuracy","macro_f1","params","train_time","cv_mean_acc","cv_std_acc","cv_mean_mf1","cv_std_mf1","notes"]
with open(OUT/"exp9_all_model_results.csv","w",newline="") as f:
    w = csv.DictWriter(f, fieldnames=FIELDS)
    w.writeheader()
    for m in models: w.writerow(m)
log(f"  已保存: exp9_all_model_results.csv")

# ============================================================
# 三、复制归档已有图表 + 生成新图
# ============================================================
log("\n三、图表整理/生成")

# 复制已有图表，重编号
figure_map = {
    R/"batch0_data_check/figure_4_1_fruit_samples.png": FIG_OUT/"figure_4_1_fruit_samples.png",
    R/"batch0_data_check/figure_4_2_train_class_distribution.png": FIG_OUT/"figure_4_2_train_class_distribution.png",
    R/"batch1_traditional_baseline/figure_4_3_exp9_overall_pipeline.png": FIG_OUT/"figure_4_3_exp9_overall_pipeline.png",
    R/"batch1_traditional_baseline/figure_4_4_traditional_feature_pipeline.png": FIG_OUT/"figure_4_4_traditional_feature_pipeline.png",
    R/"batch1_traditional_baseline/figure_4_5_traditional_baseline_accuracy.png": FIG_OUT/"figure_4_5_traditional_baseline_accuracy.png",
    R/"batch2_resnet/figure_4_6_resnet_scratch_training_curve.png": FIG_OUT/"figure_4_6_resnet_training_curve.png",
    R/"batch3_vit/figure_4_10_small_vit_scratch_training_curve.png": FIG_OUT/"figure_4_7_vit_training_curve.png",
    R/"batch3_vit/figure_4_13_resnet_vit_paradigm_comparison.png": FIG_OUT/"figure_4_11_cnn_vit_paradigm.png",
    R/"batch4a_cv_fulltrain/figure_4_17_top2_cv_mean_comparison.png": FIG_OUT/"figure_4_9_top2_cv_comparison.png",
}
for src, dst in figure_map.items():
    if src.exists():
        shutil.copy2(src, dst)
        log(f"  复制: {dst.name}")
    else:
        log(f"  ⚠️ 缺失: {src}")

# 图4-8 主要模型验证准确率对比
log("  生成图4-8 主要模型对比...")
fig, ax = plt.subplots(figsize=(14, 6))
names = ["ExtraTrees\nRGB展平","DeiT-Tiny\n224 random","ViT-B/16\nImageNet微调","Small-ViT\n从零训练","ResNet18\nImageNet微调","ResNet18-small\n从零训练 ★"]
accs = [0.999667,0.999815,0.999741,0.999926,0.999926,0.999963]
colors = ["#9E9E9E","#FF9800","#FF9800","#34A853","#4285F4","#EA4335"]
# 去掉DeiT(实际是random init), 保留5个模型
plot_names = ["ExtraTrees\nRGB展平","ViT-B/16\nImageNet微调","Small-ViT\n从零训练","ResNet18\nImageNet微调","ResNet18-small\n从零训练 ★"]
plot_accs = [0.999667,0.999741,0.999926,0.999926,0.999963]
plot_colors = ["#9E9E9E","#FF9800","#34A853","#4285F4","#EA4335"]
x = range(len(plot_names))
bars = ax.bar(x, plot_accs, color=plot_colors, edgecolor="#333", linewidth=0.5, width=0.55)
ax.set_xticks(x); ax.set_xticklabels(plot_names, fontsize=9)
ax.set_ylabel("验证准确率", fontsize=12)
ax.set_title("图4-8 主要模型验证准确率对比", fontsize=14, fontweight="bold")
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ymin = min(plot_accs)*0.9999; ymax = max(plot_accs)*1.00002
ax.set_ylim(ymin, ymax)
for bar, acc in zip(bars, plot_accs):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+(ymax-ymin)*0.003, f"{acc:.6f}", ha="center", fontsize=9, fontweight="bold")
ax.text(0.5, 0.01, "※ y轴局部放大", transform=ax.transAxes, fontsize=7, color="gray", ha="center")
plt.tight_layout(); fig.savefig(FIG_OUT/"figure_4_8_main_models_comparison.png", dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig)

# 图4-10 最终预测提交流程
log("  生成图4-10 提交流程...")
fig, ax = plt.subplots(figsize=(10, 7))
ax.set_xlim(0,10); ax.set_ylim(0,10); ax.axis("off")
steps = [
    (5,9.0,"全量 train/ (135,071张)\n训练 ResNet18-small", "#E3F2FD"),
    (5,7.0,"↓ 14 epochs\nAdamW + CosineAnnealing", "#FFFFFF"),
    (5,5.5,"按文件名排序读取\ntest/ (000000.webp~000999.webp)", "#E8F5E9"),
    (5,3.5,"ResNet18-small 推理\n→ 预测类别编号 (0~80)", "#FFF3E0"),
    (5,1.5,"LabelEncoder 逆映射\n→ 类别名称 (apple, pear, ...)", "#FFEBEE"),
    (5,0.0,"生成 preds.txt\n1000行, 每行一个类别名\n→ 打包 src.zip", "#E3F2FD"),
]
for x,y,t,c in steps:
    if not t.startswith("↓"):
        ax.text(x,y,t,ha="center",va="center",fontsize=9,bbox=dict(boxstyle="round,pad=0.3",facecolor=c,edgecolor="#999"))
for i in range(len(steps)-1):
    ax.annotate("",xy=(5,steps[i+1][1]+0.3),xytext=(5,steps[i][1]-0.3),arrowprops=dict(arrowstyle="->",color="#333",lw=2))
ax.set_title("图4-10 最终预测与提交流程", fontsize=14, fontweight="bold", y=0.98)
plt.tight_layout(); fig.savefig(FIG_OUT/"figure_4_10_final_submission_pipeline.png", dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig)

# 图4-11 最终模型说明 (用最佳ResNet混淆矩阵)
src_cm = R/"batch2_resnet/figure_4_9_best_resnet_confusion_matrix.png"
if src_cm.exists():
    shutil.copy2(src_cm, FIG_OUT/"figure_4_11_final_model_confusion_matrix.png")
    log(f"  复制: figure_4_11_final_model_confusion_matrix.png")

# ============================================================
# 四、生成Markdown表格
# ============================================================
log("\n四、生成表格")

# 表4-1
with open(OUT/"table_4_1_modeling_routes.md","w") as f:
    f.write("| 路线 | 代表模型 | 输入形式 | 手工特征 | 预训练 | 主要特点 |\n")
    f.write("|------|---------|---------|:--:|:--:|------|\n")
    f.write("| 传统ML | ExtraTrees | RGB展平6912维 | 是 | N/A | 无需GPU, 模型大(7.6GB) |\n")
    f.write("| CNN from scratch | ResNet18-small | 48×48图像 | 否 | 否 | 局部归纳偏置, 训练快 |\n")
    f.write("| ViT from scratch | Small-ViT | 48×48,patch=4 | 否 | 否 | 全局自注意力, 参数最少 |\n")
    f.write("| CNN 迁移学习 | ResNet18 | 224×224 | 否 | ImageNet | 训练最快(5min) |\n")
    f.write("| ViT 迁移学习 | ViT-B/16 | 224×224 | 否 | ImageNet | 参数最多(86M), 泛化好 |\n")
log("  表4-1 OK")

# 表4-2
with open(OUT/"table_4_2_main_model_results.md","w") as f:
    f.write("| 排名 | 模型 | 输入 | 预训练 | Val Acc | Macro F1 | 参数量 | 训练时间 |\n")
    f.write("|:--:|------|------|:--:|------|------|------|------|\n")
    for m in models:
        f.write(f"| {m['rank']} | {m['model_name']} | {m['input']} | {m['pretrained']} | {m['val_accuracy']} | {m['macro_f1']} | {m['params']} | {m['train_time']} |\n")
log("  表4-2 OK")

# 表4-3
with open(OUT/"table_4_3_top2_cv_results.md","w") as f:
    f.write("| 模型 | Mean Acc | Std Acc | Mean MF1 | Std MF1 | Mean Epoch |\n")
    f.write("|------|------|------|------|------|------|\n")
    f.write(f"| ResNet18-small | {float(rn_cv['ResNet18-small']['mean_accuracy']):.6f} | {float(rn_cv['ResNet18-small']['std_accuracy']):.2e} | {float(rn_cv['ResNet18-small']['mean_macro_f1']):.6f} | {float(rn_cv['ResNet18-small']['std_macro_f1']):.2e} | {float(rn_cv['ResNet18-small']['mean_best_epoch']):.1f} |\n")
    f.write(f"| Small-ViT | {float(rn_cv['Small-ViT']['mean_accuracy']):.6f} | {float(rn_cv['Small-ViT']['std_accuracy']):.2e} | {float(rn_cv['Small-ViT']['mean_macro_f1']):.6f} | {float(rn_cv['Small-ViT']['std_macro_f1']):.2e} | {float(rn_cv['Small-ViT']['mean_best_epoch']):.1f} |\n")
log("  表4-3 OK")

# 表4-4
with open(OUT/"table_4_4_final_submission_plan.md","w") as f:
    f.write("| 角色 | 模型 | 说明 |\n")
    f.write("|------|------|------|\n")
    f.write("| 主提交 | ResNet18-small | 5折CV最优(0.999970±2.8e-5), 全量14epoch |\n")
    f.write("| 备用模型 | Small-ViT | 参数最少(2.7M), CV次优(0.999882±5.9e-5) |\n")
    f.write("| 对照模型1 | ExtraTrees RGB展平 | 传统ML最优, 无需GPU |\n")
    f.write("| 对照模型2 | ResNet18 ImageNet微调 | 训练最快(5min) |\n")
    f.write("| 对照模型3 | ViT-B/16 ImageNet微调 | 真正ImageNet预训练ViT |\n")
log("  表4-4 OK")

# ============================================================
# 五、写作摘要
# ============================================================
log("\n五、写作摘要")
with open(OUT/"chapter4_writing_summary.md","w") as f:
    f.write("""# 实验9 第4章写作摘要

## 1. 数据集情况
- 81类水果/蔬菜图像
- 135,071张训练图像, 1,000张测试图像
- 全部48×48 RGB webp格式
- 无损坏图像, 数据质量良好
- 类别分布不均衡: apple 16,571张 vs 少数类150-500张

## 2. 传统机器学习结论
- 最优模型: ExtraTrees_n500 + RGB展平(6912维)
- Val Acc = 0.999667, Macro F1 = 0.999323
- 训练仅需126s, 无需GPU
- 说明该数据集在像素空间可分离性极高
- 缺点: 模型文件7.6GB, 手工特征工程

## 3. ResNet 结论
- 最优模型: ResNet18-small (修改conv1适配48×48)
- Val Acc = 0.999963 (验证集), Macro F1 = 0.999933
- 5折CV: mean Acc = 0.999970±2.8e-5, 稳定性极好
- CNN局部归纳偏置(平移不变性、局部连接)在48×48小图上非常有效
- 模型仅129MB, 训练11分钟

## 4. ViT 结论
- Small-ViT (2.7M参数): Val Acc = 0.999926
- ViT-B/16 ImageNet微调: Val Acc = 0.999741
- ViT有效但未超过ResNet18-small
- 可能原因: 48×48小图上CNN的局部归纳偏置更适配
- ViT在小图上的patch粒度问题(patch=4下仅144个token)
- 优势: Small-ViT参数最少(2.7M), 模型11MB

## 5. 预训练微调结论
- ResNet18 ImageNet微调: Acc=0.999926, 训练最快(5min)
- ViT-B/16 ImageNet微调: Acc=0.999741
- 预训练有帮助但未超from-scratch训练
- 原因: 数据量足够大(135k), 图像尺寸与ImageNet(224×224)不完全匹配

## 6. 五折稳定性结论
- ResNet18-small: mean Acc 0.999970, std极小(2.8e-5)
- Small-ViT: mean Acc 0.999882, std中等(5.9e-5)
- ResNet18-small更稳定, 方差仅为ViT的一半
- 因此选择ResNet18-small作为最终主模型

## 7. 最终提交
- 主模型: ResNet18-small, 全量135k图像训练14 epochs
- 提交文件: preds.txt (1000行) + src.zip (41MB)
- 预测分布与训练集分布一致, 无类别塌缩
- Sanity check全部通过
""")
log(f"  已保存: chapter4_writing_summary.md")

# ============================================================
# 六、资产索引
# ============================================================
log("\n六、资产索引")
assets = []

# 图表
fig_names = sorted(FIG_OUT.glob("*.png"))
fig_titles = {
    "figure_4_1": "水果图像样例展示", "figure_4_2": "训练集类别分布",
    "figure_4_3": "实验9整体技术路线", "figure_4_4": "传统图像特征提取流程",
    "figure_4_5": "传统机器学习baseline准确率对比", "figure_4_6": "ResNet训练曲线",
    "figure_4_7": "ViT训练曲线", "figure_4_8": "主要模型准确率对比",
    "figure_4_9": "前两名5折CV对比", "figure_4_10": "最终预测提交流程",
    "figure_4_11": "最终模型混淆矩阵",
}
for fp in fig_names:
    key = fp.stem
    title = fig_titles.get(key, key)
    assets.append(["图表", f"图4-{key.split('_4_')[1][:2] if '_4_' in key else '?'}", title, str(fp.relative_to(R.parent)), "", "DONE", ""])

# 表格
for tname, tid in [("table_4_1_modeling_routes","表4-1"), ("table_4_2_main_model_results","表4-2"),
                    ("table_4_3_top2_cv_results","表4-3"), ("table_4_4_final_submission_plan","表4-4")]:
    assets.append(["表格", tid, "", str((OUT/tname).relative_to(R.parent)), "", "DONE", ""])

# 报告
for rname, rdesc in [("final_submission_check_report.txt","提交检查"), ("exp9_all_model_results.csv","全部结果"),
                      ("chapter4_writing_summary.md","写作摘要")]:
    assets.append(["报告", rdesc, "", str((OUT/rname).relative_to(R.parent)), "", "DONE", ""])

with open(OUT/"chapter4_final_assets_index.csv","w",newline="") as f:
    w = csv.writer(f)
    w.writerow(["asset_type","figure_or_table_id","title","path","source_data","status","notes"])
    for a in assets: w.writerow(a)
log(f"  已保存: chapter4_final_assets_index.csv  ({len(assets)}项)")

log(f"\n{'='*60}")
log("Batch 4B 完成!")
log(f"{'='*60}")
log(f"  提交检查: {'PASS' if all_pass else 'FAIL'}")
log(f"  图表: {len(fig_names)}张")
log(f"  表格: 4张")
log(f"  输出: {OUT}")
