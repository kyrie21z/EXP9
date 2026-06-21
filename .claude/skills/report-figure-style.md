---
name: report-figure-style
description: Use this skill when generating, redrawing, or polishing figures for experiment reports, including bar charts, line charts, confusion matrices, threshold-search plots, and model comparison plots.
---

# Report Figure Style Skill

Use this skill when creating or improving figures for a Word/PDF experiment report.

## Core Goal

Figures should be clear, consistent, readable, and suitable for direct insertion into an academic-style experiment report. The default language for chart text is Chinese, with English preserved only for proper nouns and standard abbreviations.

## Language Rules

1. Use Chinese for all ordinary chart text (titles, axis labels, tick labels, annotations, legend entries that describe data semantics).
2. Keep the following in their original English form:
   - Model names (e.g., LinearSVC, TextCNN, DeBERTa, Desklib)
   - Algorithm names (e.g., TF-IDF, Conv1D, AdamW, BF16)
   - Standard metric abbreviations (e.g., F1, Accuracy when used as a metric label)
   - Configuration identifiers (e.g., head-512, lr=1e-5, chunk-512)
3. When an English term has a well-established Chinese translation that appears elsewhere in the same report and is unambiguous, the Chinese form is acceptable. Prefer consistency within a single report.
4. Avoid mixing unnecessary English where Chinese is expected. For example:
   - Prefer: 准确率, 验证集, 模型, 样本数量, 预测标签, 真实标签
   - Avoid: Accuracy, Validation Set, Model, Score (as standalone axis/chart text)
5. If the report language is not Chinese, adapt rules 1–4 to the target language while preserving the same principle: natural language for narrative text, English for technical identifiers.

## Font Rules

1. Use a system-available font that supports all needed glyphs without missing characters, square boxes, or garbled text.
2. For Chinese reports, prefer (in order): Microsoft YaHei, Noto Sans CJK SC, WenQuanYi Micro Hei, SimHei.
3. For English-only reports, DejaVu Sans is a reliable default.
4. Do not download fonts from unknown websites during chart generation.
5. Before finalizing figures, visually check that all text renders correctly — especially CJK characters, special symbols, and subscripts.

## General Visual Style

1. Keep all figures within a single report visually consistent (same font, similar color palette, same annotation conventions).
2. Use clean, simple layouts. Avoid decorative elements that do not carry data.
3. Use 300 dpi for publication/report PNG output; 150 dpi is acceptable for drafts.
4. Use readable title, axis label, tick label, legend, and annotation sizes — scale proportionally to figure dimensions.
5. Font colors should be dark (e.g., #222222 for titles, #333333 for ticks) for print legibility. Avoid light grey text.
6. Use `tight_layout` or equivalent methods to avoid clipping. When using `fig.suptitle`, reserve space with `rect=[0, 0, 1, 0.93]` or similar.
7. Figures must remain legible after being inserted into Word at typical column width (~14–16 cm full-width, ~7–8 cm half-width).

## Bar Chart Rules

1. For model/config comparison charts, sort bars from highest to lowest metric unless a fixed logical order is required.
2. Use the same ordering logic across comparable figures.
3. Add value labels above or beside bars. Use 4 decimal places for accuracy/F1; adapt precision to the data domain.
4. Avoid excessive blank space above bars. For metrics bounded in [0, 1], keep the y-axis range focused but not misleading.
5. If values are very close, a focused y-axis range is allowed, but clearly label the axis as "(局部放大)" or "(zoomed)" and ensure the reader is not misled.
6. For charts containing a zero-value bar, ensure the bar and label are visible and not floating above the axis.
7. Use horizontal bars when category labels are long or when the number of categories exceeds ~6.

## Line Chart Rules

1. Use line charts for training curves, validation curves, threshold search, epoch-wise metrics, or fold-wise CV results.
2. Mark important points (best threshold, best epoch, maximum value) with vertical/horizontal dashed lines or distinct markers.
3. Annotate key values near their markers, not in a separate legend box.
4. Avoid overcrowded legends — if more than 3–4 series, consider splitting into multiple panels or using direct annotation.
5. When showing mean reference lines across folds or runs, use horizontal dashed lines with the mean value annotated.

## Confusion Matrix Rules

1. Title should clearly state the model or configuration.
2. Axis labels: 预测标签 (predicted label) on x-axis, 真实标签 (true label) on y-axis. Adapt to target language as needed.
3. Class labels should use the same naming convention as the rest of the report.
4. Display integer counts clearly in each cell. Use white text on dark cells and dark text on light cells for contrast.
5. Colorbar label: 样本数量 (sample count).
6. Do not display percentages in cells unless the user explicitly requests it. Prefer raw counts.
7. Use a perceptually uniform colormap (e.g., Blues, YlOrRd, Greys).

## Threshold Search Plot Rules

1. Use a line chart for threshold search results.
2. Mark the best threshold with a vertical dashed line and annotate its value.
3. Label the best threshold clearly (e.g., "最佳阈值 = 0.99" or "Best threshold = 0.99").
4. If both Accuracy and F1 are available, show both curves.

## File Output Rules

1. Save figures into the experiment's designated output directory.
2. Use descriptive file names that include the figure number and a content slug (e.g., `figure_3_17_threshold_search.png`).
3. Do not overwrite existing valid figures unless the user explicitly asks or the task is specifically to refresh old figures.
4. When refreshing plots, read saved metrics files instead of rerunning training or experiments.
5. Export plot source data alongside the figure when useful (e.g., `figure_3_18_plot_data.csv`).

## Report Suitability Checklist

Before reporting completion, check:

1. Are titles and axis labels in the correct language?
2. Are model names, algorithm names, and metric abbreviations preserved correctly?
3. Is the font rendering correctly for all characters?
4. Are tick labels, value annotations, and legend entries readable?
5. Are value annotations visible and not clipped by the figure boundary?
6. Is the axis range appropriate and not misleading?
7. Are figures consistent with earlier figures in the same report?
8. Are files saved in the expected output directory?
9. Are generated figures suitable for direct insertion into Word at their intended size?
10. Is the title horizontally centered relative to the full figure?
