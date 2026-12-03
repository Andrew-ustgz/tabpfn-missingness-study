# 缺失数据下的表格模型鲁棒性研究

2026-11-03 已在 HPC 完成第 0、1、2 步，完成第 3 步预处理消融分析、第 4 步训练与测试缺失差异实验及第 5 步典型案例分析，并完成第 6 步 MAR-like 与 CatBoost 两项扩展。开发试跑 60/60 成功；正式主实验 800/800 成功，无失败或超时。正式任务复用了配置一致的开发结果。训练与测试缺失差异实验共 75 个模型分组全部成功，交付 225 条条件结果。

## 第 3 步预处理消融

[消融报告](results/ablation/预处理消融报告.html)使用已有 480 条 TabPFN 结果，不新增模型拟合。对同一数据集、划分和缺失 mask 做三个配对比较，分别隔离插补、插补加指示器和单独添加指示器的影响。配对分差、逐数据集及整体汇总保存在 `results/ablation/`，图表提供 PNG 与 PDF。

50% 缺失时，中位数插补相对原生 NaN 平均降低 0.207 个百分点；插补加指示器平均降低 0.726 个百分点。segment 的中位数插补在五次划分中均提高分数，平均提高 0.606 个百分点。复现入口为 `analyze_ablation.py`，仅需要标准库、NumPy 和 Matplotlib，不需要模型或 GPU。

## 查看结果

直接打开 [实验结果报告](results/实验结果.html)，无需安装 Python 依赖。图表包含跨数据集比较、相对性能下降、TabPFN 预处理对比及逐数据集曲线，PNG 和 PDF 保存在 `results/figures/`。

[原始结果](results/raw_results.csv)保留全部 800 条记录；[逐数据集汇总](results/summary_by_dataset.csv)包含五次划分的均值与样本标准差；[整体汇总](results/summary_overall.csv)对数据集等权平均。开发结果单独保存在 `results/development_raw_results.csv`，完整性与汇总计算核验见 `results/verification.json`。

## 主要观察

50% MCAR 缺失下，平均 balanced accuracy 为 TabPFN 原生 NaN 0.7904、XGBoost 原生 NaN 0.7680、RF 中位数插补 0.7636。在原三个主要模型配置中，TabPFN 的平均绝对分数最高，相对各自 0% 基线的降幅为 11.99%，高于 RF 的 10.45% 和 XGBoost 的 10.68%。

同一缺失率下，TabPFN 中位数插补为 0.7883，插补加指示器为 0.7831，整体均值没有超过原生 NaN；个别数据集存在不同结果。这里是固定版本、固定参数与这八个数值型数据集上的描述性比较，未作显著性推断。

## 复现入口

实验协议见 [实验协议](实验协议.md)，机器配置见 `configs/experiment.json`，版本为 1.1。HPC 使用 Python 3.12.5、A800 MIG 2g.20gb 和 4 核 CPU quota。完整 pip 版本见 `requirements-hpc.lock.txt`，conda 显式包清单见 `results/conda_hpc_explicit.txt`，实际运行快照见 `results/environment_hpc.json`。

HPC 工作目录为 `~/projects/dm_missingness_20261103_codex`，隔离环境为其 `.env`。原始划分索引与 uniform mask 矩阵保留在远端 `results/inputs/`；本机交付包不包含这些中间矩阵，可通过固定数据、种子及代码重新生成。

在本项目目录中运行：

```bash
.env/bin/python run_experiments.py --stage check
.env/bin/python run_experiments.py --stage development
.env/bin/python run_experiments.py --stage main
.env/bin/python summarize_results.py
```

已存在的任务结果按配置哈希复用，不自动覆盖或重跑失败任务。完整分阶段运行入口为 `bash run_hpc.sh`。全新 Python 3.12.5 环境可用 `requirements.txt` 安装固定直接依赖；精确重建 pip 包时使用 `requirements-hpc.lock.txt` 并指定 CUDA wheel 索引 `https://download.pytorch.org/whl/cu124`。本机全局 Python 环境未修改。

## 第 4 步训练与测试缺失差异

[缺失差异实验报告](results/shift/缺失差异实验报告.html)固定 wdbc、vehicle、pc4 三个数据集，训练缺失 10%，测试缺失 10%、30%、50%。75 个模型分组各拟合一次，共执行 225 次预测；75 个 10%/10% 基线全部与旧结果一致。最终结果包含 75 条复用记录和 150 条新增测试条件，原始 CSV、逐数据集及整体汇总、PNG/PDF 图表均保存在 `results/shift/`。

测试缺失 50% 时，TabPFN 原生 NaN、RF 中位数插补、XGBoost 原生 NaN 的平均 balanced accuracy 分别为 0.6881、0.6649、0.6616；相对各自 10%/10% 基线的绝对下降分别为 11.504、9.810、12.322 个百分点。以同一测试 mask 的主实验训练缺失 50% 条件为对照，三者分数分别低 2.214、2.560、5.014 个百分点。这些平均只涵盖三个预选数据集。

HPC 复现入口为 `.env/bin/python run_shift.py --check`、`bash run_shift_hpc.sh` 和 `.env/bin/python summarize_shift.py`。原主实验 CSV 保持不变。各测试条件共享同一拟合模型，训练预处理与拟合耗时按 `results/shift/groups/` 分组记录，不能按三个测试条件重复计算拟合成本。

## 第 5 步典型案例分析

[典型案例报告](results/cases/典型案例分析报告.html)按 50% 缺失时相对树模型的配对分差，选择 sonar 与 pc4 为相对表现最高、最低案例；vehicle 是从完整数据到 50% 缺失时相对优势收缩最多的案例。八个数据集的完整排序仍保留于 `results/cases/all_dataset_ranking.csv`，未重新选择或删除主实验数据集。

sonar 在 50% 缺失时平均领先 XGBoost 4.455 个百分点，五次划分均领先；pc4 平均落后 XGBoost 1.918 个百分点，五次中三次较低、两次较高。pc4 的少数类召回率可由已知测试类支持数与原始 accuracy、balanced accuracy 重建：TabPFN 从完整数据下的 55.6% 降至 50% 缺失时的 15.6%，多数类召回率仍为 98.5%。100 条 pc4 记录重建的整数混淆矩阵与 macro-F1 全部核验一致。重建结果并非直接读取逐样本预测。

可用于正文的段落保存在 `results/cases/report_paragraphs.txt`，图表提供 PNG/PDF，案例均值与标准差、配对分差及重建类别召回率也保存在同目录。复现入口为 `analyze_cases.py`，不新增模型拟合；跨数据集的样本量、特征数和类别比例只作为描述，不作单因素因果归因。

## 第 6 步 MAR-like 与 CatBoost 扩展

两项扩展于 2026-11-04 完成，新增 700/700 次拟合全部成功，无失败或超时。[扩展实验报告](results/extensions/扩展实验报告.html)包含所有图表、完整均值表及对照说明。预设协议见 [扩展实验协议](扩展实验协议.md)，机器配置为 `configs/extensions.json`，原协议与主实验 CSV 均保持不变。

CatBoost 1.2.8 固定 100 轮、深度 6、CPU 四线程、原生 NaN；160 条新记录补齐原八数据集 MCAR，与旧结果组成 960 条条件记录。50% 原 MCAR 下，CatBoost 平均 balanced accuracy 为 0.7238，TabPFN 原生 NaN 为 0.7904。该比较限于固定预算与参数，不代表调参后的 CatBoost 性能。

机制实验使用原先预选的 wdbc、vehicle、pc4；分别保护 V1、COMPACTNESS、LOC_BLANK 为始终观测驱动，以训练经验 CDF 与固定强度 3 产生 MAR-like 缺失。配套 MCAR 保护同一驱动、使用相同随机数并匹配精确缺失数量。六种配置共新增 540 次拟合，复用 180 条完整输入记录，得到 720 条条件记录和 360 组 MAR-like 相对配套 MCAR 的配对分差。

50% 可遮蔽单元格缺失时，配套 MCAR 的四个主要模型中 XGBoost 平均分最高，为 0.7290；MAR-like 下 TabPFN 原生 NaN 平均分最高，为 0.6886。30% MAR-like 下，插补加指示器相对 TabPFN 原生 NaN 平均增加 0.972 个百分点，其中两个数据集增加、一个下降；相同三数据集的配套 MCAR 平均增益为 0.590 个百分点。两机制下的增益之差约 0.382 个百分点，不能将全部增益归因于 MAR-like。

`results/extensions/` 保留两套原始 CSV、192 组 CatBoost 比较汇总、144 组机制汇总、240 组预处理配对、45 组具体 mask、15 对划分索引、完整模型参数、环境锁定及核验记录。机制目标缺失率以 p-1 个可遮蔽特征计，不能与原八数据集全部特征 Bernoulli MCAR 平均直接相减。

HPC 复现步骤为在隔离环境安装 `catboost==1.2.8`，执行 `.env/bin/python run_extensions.py --check`、`bash run_extensions_hpc.sh`、`.env/bin/python summarize_extensions.py`、`.env/bin/python verify_extensions.py`。完整包版本保存在 `results/extensions/requirements.lock.txt`。独立核验重建训练 CDF 与随机数，并检查保存 mask 的排序选择边界，确认不使用测试集拟合驱动变换；原 160 个 CatBoost MCAR mask 也逐一与原随机规则匹配。
