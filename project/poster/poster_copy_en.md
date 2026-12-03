# Adapting TabPFN to Missing Data and Class Imbalance

## 海报内容包与交接说明

Adapting TabPFN to Missing Data and Class Imbalance

Validation-tuned decision thresholds improve balanced accuracy on imbalanced datasets, while context ensembles provide smaller, condition-dependent gains under train-test missingness mismatch.

## 问题直觉与 TabPFN 基础方法

Missing values remove predictive information. Class imbalance can hide poor minority-class recall behind high accuracy. When deployment data have more missing values than training data, the prediction conditions also change. We ask whether lightweight adaptation can improve TabPFN under these conditions.

TabPFN is pretrained on synthetic datasets to learn a prediction algorithm. At inference, its pretrained parameters remain fixed and labeled training examples are supplied as context. The model uses the observed features and this context to predict class probabilities, including when inputs contain NaNs.

## Benchmark 诊断与改进动机

Across eight datasets at 50% MCAR missingness, native TabPFN achieved 79.04% mean balanced accuracy, compared with 76.80% for XGBoost, 76.36% for RF with median imputation, and 72.38% for CatBoost. We then examined where this average advantage did not translate into reliable class decisions or robustness to missingness mismatch.

## 三种独立适应方法

For binary tasks, select a decision threshold on an internal validation set to maximize balanced accuracy, then apply it to probabilities from a model refitted on the full outer training set.

Average predictions from the original context and two additionally masked contexts. The extra masking probabilities are 25% and 50%; labels, row counts, model parameters, and query features are unchanged.

Select native NaNs, median imputation, or median imputation with missingness indicators using internal validation performance. Refit the selected pipeline on the full outer training set.

## 实验设计与数据分工

We use paired stratified 80/20 train-test splits with seeds 11, 22, 33, 44, and 55. Methods share splits and missingness masks. Thresholds and preprocessing are selected within each outer training set. Fixed methods are then evaluated on four additional datasets not used during method development.

## 术语与评价口径

BA denotes balanced accuracy. Gains are paired percentage-point differences. Error bars denote SD over five repeated splits; datasets are weighted equally.

## 主结果一 阈值调整的外部推广

Threshold tuning improved balanced accuracy in all five splits for both new imbalanced binary datasets under both missingness settings. At 50%/50%, gains were +8.57 percentage points on blood-transfusion and +22.73 on climate-crashes. Gains on the more balanced banknote dataset were small and inconsistent.

## 主结果二 上下文集成的适用条件

Context ensembles were most useful under train-test missingness mismatch. At 10%/50%, gains were +1.29 pp on waveform-5000 (5/5 splits) and +1.68 pp on banknote (4/5), versus +4.80 pp on the development dataset vehicle. Matched 50%/50% missingness did not show consistent gains.

## 探索性消融预处理选择

Validation-selected preprocessing did not produce stable improvements in the initial six development cases: three were unchanged and three decreased. We retain these results as an ablation rather than treating preprocessing selection as a validated universal improvement.

## 阈值调整的类别取舍

Threshold adaptation targets balanced accuracy by changing the trade-off between class recalls. Improved minority recall can reduce majority recall and overall accuracy. The probability ranking and ROC-AUC remain unchanged.

## 显著性结果与海报统计说明

Exact two-sided paired Wilcoxon tests use datasets as the analysis unit. Five repeated holdouts are averaged within each dataset. Holm correction is applied to all 30 benchmark comparisons and separately to six exploratory external-method comparisons. No comparison meets adjusted p < 0.05; effect sizes and split-level consistency are reported without significance stars.

## 海报装配清单与讲解备忘

Native missing-value support does not remove the need to align decisions with evaluation goals or to consider missingness mismatch. Threshold adaptation reproduced gains on two new imbalanced datasets. Context ensembles provided smaller gains on selected new datasets under mismatch. These results support targeted adaptation with validation rather than unconditional use of additional preprocessing.