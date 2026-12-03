# Data Guide

[中文](./DATA_GUIDE_ZH.md) | [English](./DATA_GUIDE_EN.md)

## Input data and row indices

All 12 datasets are listed in [dataset_overview.csv](project/data/dataset_overview.csv). Each `openml_ID.csv` in [data/csv/](project/data/csv/) retains the feature columns used by this project's models and the original target column, with an added `original_row_index`. This zero-based index identifies the row position in the source ARFF file. It is used for checking records and is not a predictive feature. Target columns, feature columns, and mappings from original labels to zero-based integer classes are documented in [label_maps.json](project/data/label_maps.json).

All original features are complete before artificial masking. These CSVs contain model inputs before masking; they are not the incomplete matrices actually supplied to each experimental case. Masking rules and seeds are recorded in [experiment.json](project/configs/experiment.json). The scripts can reconstruct the original matrices, splits, and additional masking. Available local split and mask NPZ files are also retained in the results directories. The repository does not claim to contain the complete input matrices for every main-experiment run on the original HPC system.

The climate-crashes study/run identifiers V1 and V2 were excluded before evaluation. The source ARFF remains complete; the model-input CSV and label map identify the remaining 18 predictors.

## Distinguishing the three types of result tables

`raw_results.csv`, or a stage-specific `results.csv`, records scores for individual datasets, splits, missingness conditions, and methods. `summary.csv` summarizes paired method comparisons over five splits. `paired_differences.csv` retains individual differences between a method and its reference in the same case. Overall summaries weight datasets equally; datasets with more samples do not automatically receive more weight.

| Field or file | Meaning |
| --- | --- |
| `openml_id`, `dataset` | Dataset identifier; some earlier files store a numerical ID directly in `dataset` |
| `split_seed`, `split_index` | Seed and index for the outer stratified 80/20 holdout; the five splits overlap |
| `train_missing_rate`, `test_missing_rate` | Target artificial missingness probabilities, such as 0.1 and 0.5; realized fractions fluctuate |
| `balanced_accuracy`, `accuracy`, `macro_f1`, `roc_auc` | Individual raw scores generally use the 0–1 scale |
| `reference_ba_mean`, `method_ba_mean` | BA percentages in the later paired-summary tables, on the 0–100 scale |
| `delta_pp`, `delta_mean_pp`, `delta_std_pp` | Method minus paired reference in percentage points, its mean, and its sample SD |
| `positive`, `tied`, `negative` | Counts of positive, tied, and negative paired differences across five splits |
| `class_recalls` | Recalls ordered by integer class encoding; class 1 is not always the minority class |

Read column names to distinguish raw scores, percentages, and percentage points. For example, an increase in BA from 0.57 to 0.78 means an increase from 57% to 78%, or a gain of 21 pp.

## Individual predictions

[prediction_tables/index.csv](project/results/prediction_tables/index.csv) lists the readable CSV exports. Each file covers one dataset, outer split, and missingness setting, and includes all methods recorded for that case. `method` identifies the method; `test_position` is the position in the saved test array; `y_true` and `y_pred` use integer class encoding; and columns such as `p_class_0` contain class probabilities. Stages that saved original test-row indices also provide `original_row_index`.

The threshold-tuned and native methods share probabilities but can predict different classes. The `threshold` field comes from inner-validation selection. Other methods use argmax decisions. Applying argmax directly to the threshold method's probabilities will not necessarily reproduce its recorded score. Original `predictions.npz` files also contain some validation probabilities, validation labels, and test indices. The accompanying `result.json` and `selection.json` files record selections and execution information.

The CSV exports cover the initial local pilot, pc4/vehicle stability validation, and validation on four additional datasets. The original benchmark stage did not retain equally complete individual predictions; its probabilities cannot be reconstructed from score tables alone. Integer confusion matrices in the early pc4 case study were reconstructed from known class supports and scores, as explicitly documented in the original analysis.

## Significance and negative results

The [benchmark test table](project/results/significance/tests.csv) contains 30 comparisons. The report uses `p_holm_all30`, without substituting the smaller `p_holm_family` values. The [additional-dataset test table](project/report/tables/external_significance.csv) belongs to a separate exploratory family of six comparisons and uses `p_holm6`. Both analyses use exact two-sided paired Wilcoxon tests with datasets as the analysis units. The five differences within each dataset are averaged before cross-dataset testing.

The SD over five holdouts describes variation across repeated splits; it is not a confidence interval. Five splits on three or four additional datasets do not constitute 15 or 20 independent datasets. No corrected comparison reaches 0.05, which does not establish equivalence between the methods. A complete interpretation also retains negative context-ensemble effects under matched missingness, along with reductions in accuracy and majority-class recall after threshold tuning.
