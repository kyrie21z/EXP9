# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 回答语言要求

**所有回答必须使用中文（Chinese）。** 包括但不限于：代码解释、分析报告、问题回答、建议等。

## 环境配置

**强制要求：本项目所有 Python 代码必须在 conda 环境 `datasci` 中运行。** 禁止使用 base 环境或其他 conda 环境。运行任何 Python 脚本前必须先激活：

```bash
conda activate datasci
```

今后所有 Bash 命令中涉及 python 的调用，都需要先 `source /mnt/data/zyx/miniconda3/etc/profile.d/conda.sh && conda activate datasci &&` 前缀，或确保当前 shell 已激活 datasci 环境。

## Dataset Overview

This is a **fruit and vegetable image classification** dataset with 81 classes. Images are in `.webp` format.

- `train/` — 81 subdirectories, each named after a fruit/vegetable class, containing labeled training images
- `test/` — 1,000 unlabeled images (`000000.webp`–`000999.webp`) for inference/submission

## Class Imbalance

The dataset is highly imbalanced. Key examples:

| Class | Count | Class | Count |
|-------|-------|-------|-------|
| apple | 16,571 | carrot | 151 |
| pear | 12,281 | peanut_shell | 159 |
| tomato | 10,259 | caju_seed | 226 |
| cherry | 9,182 | almonds | 232 |
| cucumber | 6,225 | bean_pod | 233 |
| pepper | 6,242 | eggplant_long | 240 |

Many minority classes have 150–500 samples. Any model training should account for this imbalance (weighted loss, oversampling, augmentation, or balanced sampling).

## Common Workflows

```python
# Load class names alphabetically (matches sorted directory listing)
from pathlib import Path
classes = sorted(p.name for p in Path("train").iterdir() if p.is_dir())

# Load images with PIL or OpenCV
from PIL import Image
img = Image.open("train/apple/apple_000001.webp")

# Count images per class
from collections import Counter
counts = {p.name: len(list(p.iterdir())) for p in Path("train").iterdir() if p.is_dir()}
```

## 图表生成规范

当任务涉及生成、重绘、优化实验图表，或用户提到"画图、图表、美化、可视化、柱状图、折线图、混淆矩阵、报告插图"等关键词时，应调用/参考 report-figure-style skill。图表需适合插入 Word 报告，除模型名、算法名和指标缩写外，图中文字尽量使用中文，并保持与已有实验图表风格一致。

## 长训练任务规范

当任务涉及深度学习训练、微调、交叉验证、预计运行时间较长的实验，或用户提到"长训、后台运行、checkpoint、日志、resume、监控"等关键词时，不要直接前台阻塞运行。应调用/参考 long-training-run skill，按其中规范创建后台训练脚本、日志、checkpoint、resume、run 目录和健康检查流程。
