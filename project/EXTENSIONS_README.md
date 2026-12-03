# 扩展实验结果

两项扩展均已完成。报告为 results/extensions/扩展实验报告.html，协议为 扩展实验协议.md，执行配置为 configs/extensions.json。原主实验结果不变。

新增700次拟合：160次原MCAR的CatBoost，540次MAR-like及配套MCAR。机制实验另复用180条完整数据记录，共720条。CatBoost采用预定100轮预算，不能视为完全默认或调参最优性能。

复现命令如下：

```bash
.env/bin/python run_extensions.py --check
bash run_extensions_hpc.sh
.env/bin/python summarize_extensions.py
.env/bin/python verify_extensions.py
```

环境版本与全部数据、mask、模型参数、配对差异及核验文件位于 results/extensions/。机制目标率作用于除始终观测驱动外的特征，与原主实验缺失率定义不同。
