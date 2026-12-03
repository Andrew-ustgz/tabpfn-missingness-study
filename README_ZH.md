# 特征缺失下的 TabPFN

[中文](./README_ZH.md) | [English](./README_EN.md)

本项目研究 TabPFN 在特征缺失、类别不平衡和训练测试缺失率不一致时的分类表现，并验证阈值调整、上下文集成与预处理选择。仓库包含已有实验的数据、代码、结果、图表和英文报告。可以直接浏览数据，无需先安装模型或使用 GPU。

## 建议从这里开始

先看 [英文报告 PDF](project/report/TabPFN_Report.pdf)，了解研究问题、方法与结论；需要核对数字时，使用 [数据阅读指南](DATA_GUIDE_ZH.md)。[数据集总表](project/data/dataset_overview.csv)列出全部 12 个数据集的来源、规模和实验角色；[CSV 输入数据](project/data/csv/)可以直接下载到 Excel；[逐样本预测索引](project/results/prediction_tables/index.csv)连接到各场景的预测结果。

| 想了解的内容 | 入口 |
| --- | --- |
| 完整英文报告与公式 | [PDF](project/report/TabPFN_Report.pdf) · [可编辑正文](project/report/TabPFN_Report.md) |
| 原始数据与标签映射 | [8 个 benchmark ARFF](project/data/raw/) · [4 个新增验证数据集](project/data/external_validation/) · [标签与特征说明](project/data/label_maps.json) |
| 每次 benchmark 得分 | [800 条主实验记录](project/results/raw_results.csv) · [CatBoost 扩展](project/results/extensions/catboost_raw_results.csv) |
| 逐数据集和整体汇总 | [含四类模型的逐数据集结果](project/results/extensions/catboost_summary_by_dataset.csv) · [整体结果](project/results/extensions/catboost_summary_overall.csv) |
| pc4 与 vehicle 的五次划分验证 | [汇总](project/results/local_stability_20261120/summary.csv) · [配对差值](project/results/local_stability_20261120/paired_differences.csv) |
| 四个新增数据集上的推广验证 | [汇总](project/results/external_validation_20261120/summary.csv) · [配对差值](project/results/external_validation_20261120/paired_differences.csv) |
| 阈值、预测概率和每个样本的标签 | [可读 CSV](project/results/prediction_tables/) · 各实验场景中的 `predictions.npz`、`result.json` 与 `selection.json` |
| 显著性测试 | [30 项 benchmark 检验](project/results/significance/tests.csv) · [6 项外部验证检验](project/report/tables/external_significance.csv) |
| 预处理、缺失率差异与机制实验 | [预处理消融](project/results/ablation/) · [训练测试缺失差异](project/results/shift/) · [MAR-like 与 CatBoost 扩展](project/results/extensions/) |
| 海报、矢量图与结构示意图 | [海报内容](project/poster/poster_copy_en.md) · [矢量图](project/poster/vector_assets/) · [TabPFN 示意图](project/visual/) |

## 当前结果

在八个 benchmark 数据集、训练测试均为 50% MCAR 缺失时，TabPFN 的平均 balanced accuracy 为 79.04%，XGBoost 为 76.80%，中位数插补加随机森林为 76.36%，CatBoost 为 72.38%。这些是固定版本与配置的比较。

阈值调整在 pc4 和两个新增的不平衡二分类数据集上取得较稳定的 balanced accuracy 增益，同时降低部分数据集的总体 accuracy。上下文集成的收益集中在训练缺失 10%、测试缺失 50% 的部分任务；匹配的严重缺失条件下没有稳定收益。预处理选择在六场景单划分试跑中三次持平、三次下降。

所有正、平、负结果均保留。30 项 benchmark 比较经 Holm 校正后均未达到 0.05；另一个包含 6 项外部验证比较的探索性检验家族也均未达到显著性。五次重复划分用于描述稳定性，跨数据集检验先在各数据集内取平均。

![Matched-missingness benchmark](project/poster/figures/02_benchmark.png)

## 数据与实验组织

`project/` 保留原实验的相对目录，脚本、配置、原始汇总和预测文件可以相互对应。`data/csv/` 与 `results/prediction_tables/` 是为浏览新增的派生文件，不参与模型选择；原始 ARFF、结果 JSON 和 NPZ 均保留。新增 CSV 的预测决策已核对能够重现原记录的 balanced accuracy。[SNAPSHOT_MANIFEST.json](SNAPSHOT_MANIFEST.json)记录所复制原文件的 SHA-256、导出规模和上传前检查结果。

八个 benchmark 数据集为 wdbc、ionosphere、sonar、vehicle、segment、satimage、pc4 和 qsar-biodeg。四个新增验证数据集为 blood-transfusion-service-center、climate-model-simulation-crashes、banknote-authentication 和 waveform-5000。新增表示未参与本项目先前的方法开发，不表示从未出现在 TabPFN 的公开基准中。

## 复现入口

只阅读 CSV、PDF 和源码不需要安装 Python。CPU 上复算部分现有汇总与显著性分析，可以在项目目录执行以下命令；这些命令会生成或更新派生分析文件：

```bash
cd project
python -m pip install -r requirements-analysis.txt
python analyze_significance.py
python analyze_ablation.py
```

完整模型重跑使用 [requirements.txt](project/requirements.txt)，并参考 [实验协议](project/实验协议.md)、[本机稳定性验证协议](project/本机稳定性验证协议.md)和[新增数据集验证协议](project/新数据集外部验证协议.md)。代码固定 TabPFN 2.2.1 与 v2 checkpoint；模型权重的获取位置和校验值见 [models/README.md](project/models/README.md)。本机后续实验使用 RTX 4060 Laptop GPU 8 GB。仓库中的原环境路径仅是运行记录，其他机器需要创建自己的环境。

## 来源与发布范围

原始数据来自 OpenML 的公开数据集版本，来源、版本、校验值和上游 `licence` 字段均保留。第三方数据、软件和模型继续遵循各自的条款，详见 [DATA_SOURCES.md](DATA_SOURCES_ZH.md)。论文通过 [参考文献入口](project/papers/README.md)获取。仓库未分发模型权重、第三方论文 PDF、本地虚拟环境、下载缓存或 HPC 访问文件。

英文报告使用 AI 辅助起草与制图，写作流程和自动核验范围已在报告附录说明。它是供作者与组员审核的项目报告草稿。
