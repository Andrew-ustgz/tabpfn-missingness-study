# 数据与第三方来源

[中文](./DATA_SOURCES_ZH.md) | [English](./DATA_SOURCES_EN.md)

仓库包含 OpenML 上具有版本记录的公开基准数据，以及本项目生成的实验结果。来源清单保留原始 URL、数据集 ID、版本和 SHA-256 校验值。下载的 OpenML 元数据中，12 个选定数据集的 `licence` 字段均为 `Public`。仓库原样记录该字段，不将其解释为对全部软件或数据统一授予的新许可。

数据集记录与各自的来源署名见 [dataset_overview.csv](project/data/dataset_overview.csv)、[原始 benchmark 元数据](project/configs/sources/)和[新增验证数据的元数据](project/data/external_validation/)。原始 ARFF 文件保持不变。方便浏览的输入 CSV 为派生导出文件；climate 的输入 CSV 按实验协议排除了两个 study/run 标识列。

TabPFN 软件及其预训练权重、树模型库和第三方数据集继续遵循各自的上游条款。此快照不改变这些材料的许可。仓库不分发模型权重和第三方论文全文，也未对所有收录的科研文件统一添加许可。

OpenML 数据集记录：[1510](https://www.openml.org/d/1510)、[59](https://www.openml.org/d/59)、[40](https://www.openml.org/d/40)、[54](https://www.openml.org/d/54)、[36](https://www.openml.org/d/36)、[182](https://www.openml.org/d/182)、[1049](https://www.openml.org/d/1049)、[1494](https://www.openml.org/d/1494)、[1464](https://www.openml.org/d/1464)、[1467](https://www.openml.org/d/1467)、[1462](https://www.openml.org/d/1462)和[60](https://www.openml.org/d/60)。
