# TabPFN under Missing Data

[中文](./README_ZH.md) | [English](./README_EN.md)

This project studies TabPFN classification with missing features, class imbalance, and different training and test missingness rates. It evaluates threshold tuning, context ensembles, and preprocessing selection. The repository contains the completed experiments' data, code, results, figures, and English report. You can browse the data without installing the model or using a GPU.

## Where to start

Read the [English report PDF](project/report/TabPFN_Report.pdf) for the research questions, methods, and conclusions. Use the [data guide](DATA_GUIDE_EN.md) to check individual numbers. The [dataset overview](project/data/dataset_overview.csv) lists the sources, sizes, and experimental roles of all 12 datasets. The [input CSV files](project/data/csv/) can be downloaded and opened in Excel, and the [prediction index](project/results/prediction_tables/index.csv) links to each experimental case.

| What you want to inspect | Entry point |
| --- | --- |
| Complete English report and equations | [PDF](project/report/TabPFN_Report.pdf) · [Editable text](project/report/TabPFN_Report.md) |
| Original datasets and label mappings | [8 benchmark ARFF files](project/data/raw/) · [4 additional validation datasets](project/data/external_validation/) · [Labels and features](project/data/label_maps.json) |
| Individual benchmark scores | [800 main-experiment records](project/results/raw_results.csv) · [CatBoost extension](project/results/extensions/catboost_raw_results.csv) |
| Dataset-level and overall summaries | [Dataset-level results including four model families](project/results/extensions/catboost_summary_by_dataset.csv) · [Overall results](project/results/extensions/catboost_summary_overall.csv) |
| Five-split validation on pc4 and vehicle | [Summary](project/results/local_stability_20261120/summary.csv) · [Paired differences](project/results/local_stability_20261120/paired_differences.csv) |
| Transfer to four additional datasets | [Summary](project/results/external_validation_20261120/summary.csv) · [Paired differences](project/results/external_validation_20261120/paired_differences.csv) |
| Thresholds, predicted probabilities, and sample labels | [Readable CSV files](project/results/prediction_tables/) · `predictions.npz`, `result.json`, and `selection.json` within individual cases |
| Significance tests | [30 benchmark tests](project/results/significance/tests.csv) · [6 additional-dataset tests](project/report/tables/external_significance.csv) |
| Preprocessing, missingness mismatch, and mechanism experiments | [Preprocessing ablation](project/results/ablation/) · [Training-test missingness mismatch](project/results/shift/) · [MAR-like and CatBoost extensions](project/results/extensions/) |
| Poster, vector figures, and architecture diagrams | [Poster text](project/poster/poster_copy_en.md) · [Vector assets](project/poster/vector_assets/) · [TabPFN diagrams](project/visual/) |

## Current findings

Across the eight benchmark datasets with 50% MCAR missingness in both training and testing, mean balanced accuracy is 79.04% for TabPFN, 76.80% for XGBoost, 76.36% for random forests with median imputation, and 72.38% for CatBoost. These comparisons use fixed versions and configurations.

Threshold tuning produces relatively consistent balanced-accuracy gains on pc4 and two additional imbalanced binary datasets, while reducing overall accuracy on some datasets. Context-ensemble gains concentrate on selected tasks with 10% training missingness and 50% test missingness; there is no consistent gain under matched severe missingness. Preprocessing selection is unchanged in three cases and worse in three cases in the six-case, single-split pilot.

All positive, tied, and negative results are retained. None of the 30 benchmark comparisons reaches 0.05 after Holm correction; a separate exploratory family of 6 additional-dataset comparisons also yields no significant result. The five repeated splits describe stability. Cross-dataset tests first average effects within each dataset.

![Matched-missingness benchmark](project/poster/figures/02_benchmark.png)

## Data and experiment organization

`project/` preserves the original experiments' relative directory structure so that scripts, configurations, original summaries, and prediction files can be traced to one another. `data/csv/` and `results/prediction_tables/` are derived files added for browsing and are not used for model selection. The original ARFF, result JSON, and NPZ files are retained. Decisions in the exported prediction CSVs have been checked to reproduce the recorded balanced accuracy. [SNAPSHOT_MANIFEST.json](SNAPSHOT_MANIFEST.json) records the copied original files' SHA-256 hashes, export counts, and checks before publication.

The eight benchmark datasets are wdbc, ionosphere, sonar, vehicle, segment, satimage, pc4, and qsar-biodeg. The four additional validation datasets are blood-transfusion-service-center, climate-model-simulation-crashes, banknote-authentication, and waveform-5000. Additional means unused in this project's earlier method development; it does not mean absent from previously published TabPFN benchmarks.

## Reproduction entry points

Reading the CSV files, PDFs, and source code does not require installing Python. To recompute some existing summaries and significance analyses on a CPU, run the following commands from the project directory. These commands generate or update derived analysis files:

```bash
cd project
python -m pip install -r requirements-analysis.txt
python analyze_significance.py
python analyze_ablation.py
```

For full model reruns, use [requirements.txt](project/requirements.txt) and consult the [main protocol](project/实验协议.md), [local stability protocol](project/本机稳定性验证协议.md), and [additional-dataset validation protocol](project/新数据集外部验证协议.md). The code fixes TabPFN 2.2.1 and the v2 checkpoint; its source and checksum are documented in [models/README.md](project/models/README.md). The later local experiments used an RTX 4060 Laptop GPU with 8 GB memory. Original environment paths in the repository are execution records; other machines need their own environments.

## Sources and publication scope

Original data come from public OpenML dataset versions. Sources, versions, checksums, and upstream `licence` fields are retained. Third-party data, software, and models remain subject to their respective terms; see [DATA_SOURCES_EN.md](DATA_SOURCES_EN.md). Papers are accessible through the [reading list](project/papers/README.md). Model weights, third-party paper PDFs, local virtual environments, download caches, and HPC access files are not distributed.

The English report was drafted and illustrated with AI assistance. Its appendix explains the writing workflow and scope of automated verification. It is a project-report draft for review by the authors and team members.
