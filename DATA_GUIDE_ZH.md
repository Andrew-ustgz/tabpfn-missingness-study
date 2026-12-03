# 数据阅读指南

[中文](./DATA_GUIDE_ZH.md) | [English](./DATA_GUIDE_EN.md)

## 输入数据与行号

全部 12 个数据集见 [dataset_overview.csv](project/data/dataset_overview.csv)。[data/csv/](project/data/csv/) 内的 `openml_ID.csv` 保留进入本项目模型的特征列和原始标签列，并增加 `original_row_index`。该列从 0 开始，对应源 ARFF 的行位置，只用于核对，不作为预测特征。目标列、特征列和从原始标签到 0 起始整数编码的映射见 [label_maps.json](project/data/label_maps.json)。

所有原始特征在人工遮蔽前均完整。CSV 是遮蔽前的模型输入数据，不能直接把它理解为各场景实际送入模型的缺失矩阵。缺失规则与种子保存在 [experiment.json](project/configs/experiment.json)；原始矩阵、划分与追加遮蔽可用脚本重建。已有的局部划分与 mask NPZ 也保留在结果目录中，仓库不声称包含原 HPC 上每个主实验的完整输入矩阵。

Climate-crashes 的 V1、V2 是预先排除的 study/run 标识列。源 ARFF 保持完整；模型输入 CSV 和标签映射说明其余 18 个预测特征。

## 先区分三类结果表

`raw_results.csv` 或各阶段的 `results.csv` 是逐数据集、划分、缺失条件、方法的评分记录；`summary.csv` 是五次划分后的方法配对汇总；`paired_differences.csv` 保留同一场景下方法相对基线的逐次差值。总体汇总对数据集等权，样本量较大的数据集不自动获得更高权重。

| 字段或文件 | 含义 |
| --- | --- |
| `openml_id`、`dataset` | 数据集标识；部分早期文件的 `dataset` 列直接保存数字 ID |
| `split_seed`、`split_index` | 外层 80/20 分层留出的种子与索引；五次划分有重叠 |
| `train_missing_rate`、`test_missing_rate` | 人工缺失的目标概率，例如 0.1 与 0.5；实际比例会有随机波动 |
| `balanced_accuracy`、`accuracy`、`macro_f1`、`roc_auc` | 逐次原始评分通常使用 0–1 标度 |
| `reference_ba_mean`、`method_ba_mean` | 后续配对汇总表中的 BA 百分数，使用 0–100 标度 |
| `delta_pp`、`delta_mean_pp`、`delta_std_pp` | 改进方法减去配对基线的百分点差值、均值和样本 SD |
| `positive`、`tied`、`negative` | 五次配对差值的正、平、负次数 |
| `class_recalls` | 按整数类别编码顺序排列的召回率，不能默认 class 1 总是少数类 |

原始评分、百分数与百分点的单位需要结合列名阅读。例如 BA 从 0.57 增至 0.78，对应从 57% 增至 78%、增加 21 pp。

## 逐样本预测

[prediction_tables/index.csv](project/results/prediction_tables/index.csv)列出可浏览 CSV。每个文件对应一个数据集、外层划分和缺失场景，包含该场景记录的全部方法。`method` 标识方法，`test_position` 对应保存的测试数组位置，`y_true` 与 `y_pred` 使用整数编码，`p_class_0` 等列是类别概率。部分保存了原始测试行号的阶段还提供 `original_row_index`。

阈值方法与 native 方法共享概率，预测类别可能不同；其 `threshold` 字段来自内层验证选择。其他方法使用 argmax 决策。不能只对阈值方法的概率直接取 argmax 来重现它的评分。原始 `predictions.npz` 还包含部分验证概率、验证标签、测试索引等内容；同目录 `result.json` 和 `selection.json` 记录选择与运行信息。

CSV 导出覆盖本机单次试跑、pc4/vehicle 稳定性验证与四个新增数据集的验证。原始 benchmark 阶段不具有同样完整的逐样本预测留存，不能从评分表虚构其概率。Pc4 早期案例中的整数混淆矩阵是从已知类支持数和评分重建的，原分析文件明确记录了这一点。

## 显著性与负结果

[benchmark 检验表](project/results/significance/tests.csv)包含 30 项比较。报告使用 `p_holm_all30`，没有以较小的 `p_holm_family` 替代它。[外部验证检验表](project/report/tables/external_significance.csv)属于另一个六项探索性比较家族，使用 `p_holm6`。两者采用数据集为分析单位的精确双侧配对 Wilcoxon 检验；先在每个数据集内平均五次差值，再进行跨数据集检验。

五次留出的 SD 描述重复划分的变动，不是置信区间。不能把三或四个新数据集的五次划分当成 15 或 20 个独立数据集。所有校正后比较均未达到 0.05；这不等同于证明方法完全相同。查看完整结论时，同时保留匹配缺失条件下的上下文集成负结果，以及阈值方法的 accuracy 与多数类召回率下降。
