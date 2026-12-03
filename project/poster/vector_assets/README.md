# 海报矢量图汇总

本文件夹集中保存海报内容包中的全部12张矢量图，原文件保留。01–07为矢量PDF，08–12为公式SVG；均不包含嵌入的位图。PDF可以直接用于印刷排版，支持SVG的软件也可直接插入公式。

| 文件 | 内容 |
|---|---|
| 01_problem_intuition.pdf | 缺失输入与未知标签的直觉示意 |
| 02_benchmark.pdf | 四模型在不同缺失率下的总体表现 |
| 03_threshold_effects.pdf | 阈值调整的开发及外部验证效果 |
| 04_context_effects.pdf | 上下文集成及4/12-estimator对照 |
| 05_threshold_tradeoff.pdf | 阈值调整的类别召回与accuracy取舍 |
| 06_preprocessing_selection.pdf | 预处理选择的单划分探索性消融 |
| 07_method_branches.pdf | 三种独立适应方法流程 |
| 08_formula_tabpfn.svg | TabPFN概率预测与类别决策公式 |
| 09_formula_balanced_accuracy.svg | Balanced accuracy定义 |
| 10_formula_threshold.svg | 阈值选择与决策公式 |
| 11_formula_context.svg | 三路上下文概率平均公式 |
| 12_formula_preprocessing.svg | 验证集预处理选择公式 |

图03/04中的误差线为五次配对增益的样本标准差，不是置信区间或显著性。图06为单划分试跑。source_manifest.json记录来源和校验值；完整图注及统计口径见上一级《海报内容与组员交接说明.pdf》。
