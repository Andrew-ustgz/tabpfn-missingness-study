# TabPFN 海报内容包

先阅读《海报内容与组员交接说明.pdf》。12页说明按海报叙事组织，包含中文组内说明、可粘贴英文正文、全部变量定义、结果与显著性口径、图注、参考文献和讲解问答。poster_content.md 为可编辑完整版本，poster_copy_en.md 单独汇集英文文案。它们是海报制作素材，不是已完成的A0海报。

## 素材与海报位置

| 海报部分 | 必须讲清的内容 | 对应素材 |
|---|---|---|
| 问题直觉 | 输入缺失、未知标签、类别不平衡、训练测试缺失差异 | 图01，PDF第2页 |
| TabPFN原理 | 合成任务预训练、参数固定、当前训练集作为上下文 | tabpfn公式，PDF第2页 |
| Benchmark与诊断 | 整体平均优势与具体薄弱场景，观察与解释分开 | 图02，PDF第3页 |
| 三种方法 | 阈值、上下文、预处理选择是独立分支 | 图07及3条方法公式，PDF第4页 |
| 公平实验设计 | 开发与新数据分工，内层验证，外层测试，同一mask | PDF第5页 |
| 术语与指标 | BA、百分点、MCAR、SD、类别编号 | balanced_accuracy公式，PDF第6页 |
| 阈值主结果 | 新不平衡数据上的复现；保留banknote的小幅混合结果 | 图03，PDF第7页 |
| 上下文主结果 | 匹配与不匹配场景，4/12-estimator对照 | 图04，PDF第8页 |
| 预处理消融 | 单划分6个开发场景，三次持平三次下降 | 图06，PDF第9页 |
| 类别取舍 | 少数类与多数类召回及accuracy，AUC不变 | 图05，PDF第10页 |
| 统计证据 | 八数据集30项检验；新数据六项探索性检验 | tables/两个significance CSV，PDF第11页 |
| 收束与讲解 | 核心结论、三列装配、问答、文献 | PDF第12页 |

figures/ 中每张图均有300 dpi PNG和矢量PDF。印刷排版优先使用矢量PDF，软件不支持时使用PNG；不从本说明书截图。equations/ 包含PNG、可编辑SVG以及equations.tex。图03/04中的小点为五次划分，菱形为均值，误差线为配对增益样本标准差；图06只有一次划分，无误差线。图01是示意数据。

## 数据与统计口径

tables/external_effects.csv 为新数据各方法/场景的均值、标准差和胜负数，external_paired_differences.csv 可用于逐点重画。development_effects.csv 中的pc4、vehicle是开发数据。preprocessing_pilot_all_methods.csv 与 preprocessing_selection.csv 是单划分探索性消融，不能标成外部验证。

benchmark_significance_30_tests.csv 的海报主口径为 p_holm_all30；不要换用组内校正列来减少显示p值。external_significance.csv 是本内容包补做的六项事后探索性检验，单独进行Holm校正，校正后均为1.00。全部精确p值使用穷举符号组合，新增六项另经子集和动态规划独立复核。没有显著性星号；5/5提升与SD不等于统计显著性，也没有进行等效性检验。

## 交付与补齐事项

组员可直接复制英文文案、公式和图注，按左列问题/诊断、中列方法/设置、右列结果/外部验证的结构制作。仍需填写作者姓名、学号、课程与单位、尺寸和logo；参考文献按课程格式统一。二维码必须指向实际可访问的资源，本包没有生成虚假二维码。

source_manifest.json 记录原始表格路径和SHA-256；完整实验协议、原始概率及复现实验脚本位于原项目，分享压缩包不包含模型权重、GPU环境和原始样本。图表的CSV已包含在本包，可独立重绘。工作区内执行 `python project/build_poster_pack.py` 可根据原项目结果重新生成说明和素材。
