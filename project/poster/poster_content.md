# 海报内容与组员交接包

所有完整排版与图表见同目录PDF；本文件保留可编辑文案和公式源码。


## 1. 海报内容包与交接说明

本包按目前已完成、核验的实验组织海报。组员可直接使用英文文案、公式和图表；中文说明负责解释逻辑、适用条件与数据来源。无需参考聊天记录。更新日期为 2026-11-21。



### 建议海报标题

英文海报文案Adapting TabPFN to Missing Data and Class Imbalance



### 整张海报的核心发现

英文海报文案Validation-tuned decision thresholds improve balanced accuracy on imbalanced datasets, while context ensembles provide smaller, condition-dependent gains under train-test missingness mismatch.

工作归属要明确：TabPFN 是基础模型；我们的贡献是缺失条件下的配对评估、三种轻量适应策略的比较，以及固定方法的新数据集验证。阈值调优和概率集成本身是已有技术，本项目将它们用于具体失效场景并验证效果，不宣称提出新的基础模型。



### 三列排版与内容负责人



| 位置 | 内容 | 负责事项 |
| --- | --- | --- |
| 左列 | 问题直觉、TabPFN、benchmark诊断 | 讲解问题和公式，核对术语 |
| 中列 | 三种独立适应方法、公平实验设计 | 制作流程图，确认无测试集调参 |
| 右列 | 阈值与上下文结果、外部验证 | 制作效果图，核对增益及对照 |
| 底部 | 统计说明、结论、参考文献 | 确认p值口径、作者姓名和课程信息 |

建议正文总量约 650–850 个英文词，主结果图占最大面积。按课程实际尺寸调整，不把本说明书的所有细节搬上成品海报。作者姓名、学号、单位、课程、海报尺寸与logo需要组员补齐。



### 文件如何使用

figures/ 含7组300 dpi PNG及矢量PDF；equations/ 含5条公式PNG、SVG及LaTeX源码；tables/ 含所有作图数据与显著性结果。poster_content.md 为可编辑正文。文件名中的编号对应后文图号，CSV数值使用未四舍五入数据。




## 2. 问题直觉与 TabPFN 基础方法



### 海报左上角应先回答什么问题

英文海报文案Missing values remove predictive information. Class imbalance can hide poor minority-class recall behind high accuracy. When deployment data have more missing values than training data, the prediction conditions also change. We ask whether lightweight adaptation can improve TabPFN under these conditions.



![](figures/01_problem_intuition.png)

图1是概念示意，不是实验数据。NaN 表示输入特征缺失，问号表示待预测标签。0%缺失时也不向模型提供测试标签。本项目评价类别预测，未评价恢复缺失单元格的准确性。



### 核心思想与公式



![](equations/tabpfn.png)

Dtrain={(xi,yi)} 是当前训练集；x* 是查询样本；y* 是其真实类别；c 是候选类别；pc 是预测概率；ŷ* 是最终预测；qθ 是预训练预测器，θ 为参数。

英文海报文案TabPFN is pretrained on synthetic datasets to learn a prediction algorithm. At inference, its pretrained parameters remain fixed and labeled training examples are supplied as context. The model uses the observed features and this context to predict class probabilities, including when inputs contain NaNs.

图注可写：Training examples act as context; query labels remain hidden. [1]。基础模型部分控制在80–100个英文词，预训练/上下文两阶段要讲清楚，不展开未在本项目研究的网络细节。




## 3. Benchmark 诊断与改进动机

英文海报文案Across eight datasets at 50% MCAR missingness, native TabPFN achieved 79.04% mean balanced accuracy, compared with 76.80% for XGBoost, 76.36% for RF with median imputation, and 72.38% for CatBoost. We then examined where this average advantage did not translate into reliable class decisions or robustness to missingness mismatch.



![](figures/02_benchmark.png)

图2图注：Dataset-equal mean balanced accuracy across eight datasets and five repeated splits. Training and test sets share the same target MCAR missing rate. RF uses median imputation; the other models retain native NaNs. No uncertainty bars are shown. CatBoost is fixed at 100 iterations and depth 6; all models use the project’s fixed settings.



| 已观察证据 | 方法设计的解释 | 对应策略 |
| --- | --- | --- |
| pc4：50%缺失时accuracy 88.29%，BA 57.04%，ROC-AUC 0.8588 | 决策规则与BA目标不匹配 | 阈值调整 |
| 训练10%/测试50%的表现受损 | 上下文与查询可见信息条件不匹配 | 上下文集成 |
| 外部插补收益随数据和条件变化 | 最合适的输入处理依赖任务 | 验证集预处理选择 |

诊断数值来自原八数据集结果汇总。解释列是设计动机，其中上下文机制是待检验解释。不得写成“已证明样本量/类别比例导致失败”或“TabPFN在所有数据上更脆弱”。




## 4. 三种独立适应方法

三条分支分别评估，未验证将它们依次叠加。所有模型参数保持冻结；验证集来自外层训练集，外层测试标签不用于任何选择。



### A 阈值调整



![](equations/threshold.png)

英文海报文案For binary tasks, select a decision threshold on an internal validation set to maximize balanced accuracy, then apply it to probabilities from a model refitted on the full outer training set.

T={0.05,0.06,…,0.95}，BAval为验证评分；平局选最接近0.5、再选较小阈值。1[·]为指示函数，类别1未必是少数类。概率与ROC-AUC保持不变。



### B 缺失上下文集成



![](equations/context.png)

英文海报文案Average predictions from the original context and two additionally masked contexts. The extra masking probabilities are 25% and 50%; labels, row counts, model parameters, and query features are unchanged.

b=0为原上下文，b=1、2为两个遮蔽版本；原有NaN保留。每路4 estimators，共3路，另设原生12 estimators对照。额外遮蔽概率作用于已有观测位置，并非最终总缺失率。[4为缺失变化的理论背景，当前方案由本项目设计验证。]



### C 验证集预处理选择



![](equations/preprocessing.png)

英文海报文案Select native NaNs, median imputation, or median imputation with missingness indicators using internal validation performance. Refit the selected pipeline on the full outer training set.

A为三种候选集合。插补器只在相应拟合子集上训练，指示器覆盖全部原始特征。三条独立流程见图7。[2,3]




## 5. 实验设计与数据分工

英文海报文案We use paired stratified 80/20 train-test splits with seeds 11, 22, 33, 44, and 55. Methods share splits and missingness masks. Thresholds and preprocessing are selected within each outer training set. Fixed methods are then evaluated on four additional datasets not used during method development.



| 阶段 | 范围 | 承担的证据职责 |
| --- | --- | --- |
| 原始benchmark | 8数据集，4档MCAR，5划分 | 比较TabPFN、树模型、预处理 |
| 开发诊断 | pc4、vehicle及wdbc | 定位问题，试验三种策略 |
| 重复稳定性 | pc4与vehicle，5划分×2场景 | 检查阈值/集成的重复收益 |
| 外部验证 | 4个新数据集，5划分×2场景 | 方法固定后检验推广 |

开发数据不是额外独立数据集，不将它们与新数据混合宣称外部验证。新数据指未参与本项目方法设计及先前评分，不保证未出现在TabPFN原论文基准中。



| 新数据集 | 样本 | 特征 | 类别 | 少数类比例 |
| --- | --- | --- | --- | --- |
| blood-transfusion | 748 | 4 | 2 | 23.8% |
| climate-crashes | 540 | 18 | 2 | 8.5% |
| banknote | 1372 | 4 | 2 | 44.5% |
| waveform-5000 | 5000 | 40 | 3 | 约三类均衡 |

全部预测特征为数值、无显式原始缺失；climate排除study/run两列标识。划分后按MCAR遮蔽输入，标签不遮蔽。50%/50%指训练和测试均缺失50%；10%/50%指训练10%、测试50%。二者分开汇总。

内层使用外层训练集的75%拟合、25%验证，random_state=10000+split_seed；内层验证缺失率固定为50%。TabPFN 2.2.1、v2 checkpoint，4 estimators、low_memory、CUDA；各划分沿用原协议model_seed。主要指标为BA，补充macro-F1、accuracy、类别召回率和二分类ROC-AUC。

外部验证共40个场景、150条方法评分、190次模型调用；多分类不作二分类阈值调整。固定方法保持相同网格和遮蔽率；完整负收益保留。所有结果从保存概率独立复算。




## 6. 术语与评价口径



### Balanced accuracy 的含义



![](equations/balanced_accuracy.png)

K为类别数，TPk、FNk为第k类的真正例与假负例。BA是各类召回率的平均值；普通accuracy则是全体样本中预测正确的比例。类别不平衡时，这两个指标可能给出不同评价。



### 分数与增益如何计算

原始CSV中的BA在0–1之间；图表分数乘100显示为百分数。配对增益百分点=100×(BAmethod−BAnative)。每个数据集先计算五次配对增益，再报告其均值和样本标准差。跨数据集先求各数据集均值，再等权平均。不能用全部测试样本混在一起计算的分数替代这些汇总。



### 缺失与额外遮蔽的区别

MCAR为独立随机遮蔽输入单元格。额外遮蔽25%已有观测值时，若原始训练缺失10%，期望总缺失率变为1−0.9×0.75=32.5%；额外遮蔽50%时为55%。若原始缺失50%，两路变为62.5%和75%。测试输入始终保持同一份50%缺失mask。



### 少数类与类别编号

pc4、blood的少数类为编码1，climate的少数类为编码0。阈值公式统一作用于类别1的概率，BA调优对两类对称；不要把阈值小于0.5当作所有数据集的必需条件。climate的最佳验证阈值往往高于0.5。



### 稳定性与显著性

五次配对增益的SD描述随机划分波动；5/5提高描述方向一致性。它们都不是显著性p值。精确Wilcoxon检验以数据集为单位，先在每个数据集内平均五次结果。SD误差线不能标作95%CI，p值也不能从图中肉眼推断。



### 建议放到海报的短注

英文海报文案BA denotes balanced accuracy. Gains are paired percentage-point differences. Error bars denote SD over five repeated splits; datasets are weighted equally.




## 7. 主结果一 阈值调整的外部推广

英文海报文案Threshold tuning improved balanced accuracy in all five splits for both new imbalanced binary datasets under both missingness settings. At 50%/50%, gains were +8.57 percentage points on blood-transfusion and +22.73 on climate-crashes. Gains on the more balanced banknote dataset were small and inconsistent.



![](figures/03_threshold_effects.png)

图3图注：Paired balanced-accuracy gains relative to native TabPFN. Small dots show five repeated splits; diamonds show means; error bars indicate sample SD of the five paired gains, not confidence intervals. pc4 is a development dataset; the other three datasets are held-out from project method design. No significance stars are used.

可用的大数字：blood +8.57 pp、climate +22.73 pp，均限定50%/50%场景；pc4 +20.91 pp为开发重复验证。对应10%/50%时，blood +7.22 pp、climate +21.92 pp、pc4 +20.20 pp。banknote两个场景分别为+0.47、−0.46 pp，要保留。

这部分回答“阈值收益能否推广”。它支持在本次新不平衡数据上的复现，不能写成“对所有二分类都提升”或“类别不平衡是唯一原因”。图5解释类别召回与accuracy的取舍。完整均值/标准差/胜负数见 tables/external_effects.csv。




## 8. 主结果二 上下文集成的适用条件

英文海报文案Context ensembles were most useful under train-test missingness mismatch. At 10%/50%, gains were +1.29 pp on waveform-5000 (5/5 splits) and +1.68 pp on banknote (4/5), versus +4.80 pp on the development dataset vehicle. Matched 50%/50% missingness did not show consistent gains.



![](figures/04_context_effects.png)

图4图注：Mean paired BA gain ± sample SD. Blue compares with native 4-estimator TabPFN; orange compares with native 12-estimator TabPFN. Light blue points show individual split gains versus the 4-estimator baseline. Vehicle is development data; all other datasets are new to project method design.

10%/50%下，waveform、banknote相对12-estimator对照分别高1.44、1.80 pp；vehicle高5.03 pp。blood相对4-estimator下降0.41 pp，climate持平。新四数据集等权平均相对4-estimator为+0.64 pp，对12-estimator为+0.82 pp。

50%/50%下，新四数据集等权平均相对4-estimator为−0.07 pp，vehicle为−1.24 pp。12-estimator是estimator数量预算对照，并非严格等时。结论应定位为部分缺失不匹配场景的条件性收益，不写成通用增强。所有遮蔽率固定，未按这些测试结果选择是否启用。




## 9. 探索性消融预处理选择



### 预处理选择保留为探索性消融

英文海报文案Validation-selected preprocessing did not produce stable improvements in the initial six development cases: three were unchanged and three decreased. We retain these results as an ablation rather than treating preprocessing selection as a validated universal improvement.



![](figures/06_preprocessing_selection.png)

图6图注：Single-split development pilot across three datasets and two missingness settings. Dots indicate the test BA gain of the validation-selected treatment versus native TabPFN. No SD or significance test is shown. 此方法未做四个新数据集的外部验证，不能与主结果标成同级成熟度。




## 10. 阈值调整的类别取舍



![](figures/05_threshold_tradeoff.png)

图5图注：Five-split mean class recalls at 50%/50% missingness; labels below panels show accuracy before and after threshold tuning. pc4 is development data; blood and climate are new datasets. Minority class is identified separately per dataset. ROC-AUC is unchanged because probabilities are unchanged.

讲解用语：我们的目标是提高各类别召回率的平衡。blood少数类召回4.44%→70.00%，accuracy 76.00%→54.93%；climate少数类0%→66.67%，accuracy 91.67%→77.78%。应同时报告，不能说“所有指标均提高”。



| 数据集 | 少数类召回% | 多数类召回% | Accuracy% |
| --- | --- | --- | --- |
| pc4 [development] | 15.56 → 82.22 | 98.52 → 73.67 | 88.29 → 74.73 |
| blood-transfusion | 4.44 → 70.00 | 98.60 → 50.18 | 76.00 → 54.93 |
| climate-crashes | 0.00 → 66.67 | 100.00 → 78.79 | 91.67 → 77.78 |

英文海报文案Threshold adaptation targets balanced accuracy by changing the trade-off between class recalls. Improved minority recall can reduce majority recall and overall accuracy. The probability ranking and ROC-AUC remain unchanged.




## 11. 显著性结果与海报统计说明

英文海报文案Exact two-sided paired Wilcoxon tests use datasets as the analysis unit. Five repeated holdouts are averaged within each dataset. Holm correction is applied to all 30 benchmark comparisons and separately to six exploratory external-method comparisons. No comparison meets adjusted p < 0.05; effect sizes and split-level consistency are reported without significance stars.



### 原benchmark的50%缺失性能比较



| 对照 | 平均分差pp | 原始p | Holm全部30项 |
| --- | --- | --- | --- |
| XGBoost | +2.23 | 0.0547 | 1.0000 |
| RF | +2.67 | 0.0156 | 0.3281 |
| CatBoost | +6.65 | 0.0078 | 0.2344 |

八个数据集；上表是完整30项检验中的三行。海报统一采用全部30项Holm口径，不把组内12项校正值0.09375混入这一列。30项中最小校正p为0.234375。原始p显著不能替代校正结论。



### 本内容包新增的外部方法检验



| 训练/测试 | 比较 | 数据集/非零 | 原始p | Holm六项 |
| --- | --- | --- | --- | --- |
| 10%/50% | 阈值 vs 4 | 3/3 | 0.5000 | 1.0000 |
| 10%/50% | 上下文 vs 4 | 4/3 | 0.5000 | 1.0000 |
| 10%/50% | 上下文 vs 12 | 4/3 | 0.2500 | 1.0000 |
| 50%/50% | 阈值 vs 4 | 3/3 | 0.2500 | 1.0000 |
| 50%/50% | 上下文 vs 4 | 4/3 | 0.7500 | 1.0000 |
| 50%/50% | 上下文 vs 12 | 4/2 | 0.5000 | 1.0000 |

六项为2种缺失场景×3种比较：阈值对4、上下文对4、上下文对12。阈值使用三个新二分类数据集；上下文使用四个新数据集。每数据集先汇总五个配对分差，再作精确符号秩检验。零差值剔除；并列绝对值用平均秩；穷举全部符号组合，另用子集和算法独立核验。新增统计补充属于事后探索性分析，未更改方法和数据。

五次重叠留出不是五个独立数据集；5/5提升表示重复稳定性，不等于p<0.05。图中的SD不是置信区间。“未检出显著差异”也不等于证明等效。非参数检验依赖数据集独立及零假设下符号对称等条件，当前数据集数量少。

海报页脚短版可直接使用：Points denote repeated splits; error bars denote SD. Dataset-level exact Wilcoxon tests with Holm correction found no significant differences. Full p-values are provided in the accompanying results.




## 12. 海报装配清单与讲解备忘



### 建议放到海报上的顺序

标题与一句核心发现 → 图1问题 → TabPFN公式 → 图2整体基准与诊断 → 三种独立方法 → 实验设置 → 图3阈值外部结果 → 图4上下文条件性结果 → 图5类别取舍/图6小消融 → 统计短说明 → 结论及参考文献。版面不足时将图7作为制作参考，不一定放到成品；图6缩成小框，但保留其试跑性质。



### 可直接粘贴的结论

英文海报文案Native missing-value support does not remove the need to align decisions with evaluation goals or to consider missingness mismatch. Threshold adaptation reproduced gains on two new imbalanced datasets. Context ensembles provided smaller gains on selected new datasets under mismatch. These results support targeted adaptation with validation rather than unconditional use of additional preprocessing.



### 讲解时的简短回答



| 问题 | 回答 |
| --- | --- |
| 你们训练了新的TabPFN吗？ | 没有，v2参数固定，改进输入上下文、预处理或概率到类别的决策。 |
| 先补齐再预测吗？ | 原生基线直接输入NaN；插补只属于候选预处理分支。 |
| 为什么accuracy下降还说有收益？ | 主指标是BA，少数类召回上升、多数类召回下降；图5展示取舍。 |
| 5/5胜是不是显著？ | 不是；划分重叠，统计单位是数据集，校正后的p未达0.05。 |
| 新数据集有多新？ | 未参与本项目方法设计和前期评分，不承诺未出现在原论文基准中。 |
| 上下文收益只是多跑模型吗？ | 与原生12 estimators另作比较；waveform和banknote在不匹配条件下仍有平均收益，二者非严格等时。 |



### 参考文献

[1] Hollmann et al. Accurate predictions on small data with a tabular foundation model. Nature, 2025. DOI 10.1038/s41586-024-08328-6.
[2] Le Morvan et al. What’s a good imputation to predict with missing values? NeurIPS, 2021. arXiv:2106.00311.
[3] Perez-Lebel et al. Benchmarking missing-values approaches for predictive models on health databases. GigaScience, 2022. DOI 10.1093/gigascience/giac013.
[4] Rockenschaub et al. Robust prediction under missingness shifts. 2024. arXiv:2406.16484.
[5] Demšar. Statistical Comparisons of Classifiers over Multiple Data Sets. JMLR 7, 2006.

发布前核对：姓名/课程/尺寸；图表单位与SD；开发/新数据标识；4与12 estimators对照；三方法独立而非叠加；p值采用统一校正口径；二维码只指向实际可访问的资源，不生成虚假链接。



## LaTeX公式源码

% tabpfn
\[p_c=q_\theta(y_*=c\mid x_*,D_{\mathrm{train}}),\quad \hat y_*=\arg\max_c p_c\]

% balanced_accuracy
\[\mathrm{BA}=\frac{1}{K}\sum_{k=1}^{K}\frac{\mathrm{TP}_k}{\mathrm{TP}_k+\mathrm{FN}_k}\]

% threshold
\[t^*=\arg\max_{t\in\mathcal{T}}\mathrm{BA}_{\mathrm{val}}(t),\quad \hat y_*=\mathbf{1}[p_1\geq t^*]\]

% context
\[\bar p_c=\frac{1}{3}\sum_{b=0}^{2}q_\theta(y_*=c\mid x_*,D_{\mathrm{train}}^{(b)})\]

% preprocessing
\[a^*=\arg\max_{a\in\mathcal{A}}\mathrm{BA}_{\mathrm{val}}(a)\]