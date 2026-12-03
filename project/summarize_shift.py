"""Summarize fixed-training missingness with paired matched-rate controls."""
import base64
import hashlib
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/shift'
CFG=json.loads((ROOT/'configs/experiment.json').read_text(encoding='utf-8'))
completion=json.loads((OUT/'completion.json').read_text())
assert completion['complete']
raw=pd.read_csv(OUT/'raw_results.csv')
main=pd.read_csv(ROOT/'results/raw_results.csv')
keys=['openml_id','split_seed','config_id','test_missing_rate']
assert len(raw)==225 and not raw.duplicated(keys).any()
assert raw.status.eq('success').all() and raw.train_missing_rate.eq(.1).all()
assert set(raw.openml_id)==set(CFG['shift_experiment']['dataset_ids'])
assert raw.row_origin.eq('main_reused').sum()==75 and raw.row_origin.eq('new_prediction').sum()==150
base=raw[raw.test_missing_rate==.1][['openml_id','split_seed','config_id','balanced_accuracy']].rename(columns={'balanced_accuracy':'baseline_ba'})
data=raw.merge(base,on=['openml_id','split_seed','config_id'],validate='many_to_one')
matched=main[main.train_missing_rate==main.test_missing_rate][keys+['balanced_accuracy','realized_test_missing_rate','data_sha256','mask_seed','model_seed']]
matched=matched.rename(columns={'balanced_accuracy':'matched_ba','realized_test_missing_rate':'matched_realized_test_missing_rate',
    'data_sha256':'matched_data_sha256','mask_seed':'matched_mask_seed','model_seed':'matched_model_seed'})
data=data.merge(matched,on=keys,validate='one_to_one')
assert len(data)==225
for a,b in [('realized_test_missing_rate','matched_realized_test_missing_rate'),('data_sha256','matched_data_sha256'),
            ('mask_seed','matched_mask_seed'),('model_seed','matched_model_seed')]:
    assert data[a].eq(data[b]).all()
data['score_drop']=data.baseline_ba-data.balanced_accuracy
data['relative_drop_percent']=100*data.score_drop/data.baseline_ba
data['gap_vs_matched']=data.balanced_accuracy-data.matched_ba
assert data[data.test_missing_rate==.1].gap_vs_matched.abs().max()<1e-12
data.to_csv(OUT/'paired_results.csv',index=False)
summary=data.groupby(['openml_id','config_id','test_missing_rate']).agg(
    n=('balanced_accuracy','size'),balanced_accuracy_mean=('balanced_accuracy','mean'),
    balanced_accuracy_std=('balanced_accuracy','std'),macro_f1_mean=('macro_f1','mean'),roc_auc_mean=('roc_auc','mean'),
    score_drop_mean=('score_drop','mean'),relative_drop_percent_mean=('relative_drop_percent','mean'),
    gap_vs_matched_mean=('gap_vs_matched','mean'),gap_vs_matched_std=('gap_vs_matched','std')).reset_index()
assert len(summary)==45 and summary.n.eq(5).all()
summary.to_csv(OUT/'summary_by_dataset.csv',index=False)
overall=summary.groupby(['config_id','test_missing_rate']).agg(
    n_datasets=('openml_id','nunique'),balanced_accuracy_mean=('balanced_accuracy_mean','mean'),
    score_drop_mean=('score_drop_mean','mean'),relative_drop_percent_mean=('relative_drop_percent_mean','mean'),
    gap_vs_matched_mean=('gap_vs_matched_mean','mean')).reset_index()
assert len(overall)==15 and overall.n_datasets.eq(3).all()
overall.to_csv(OUT/'summary_overall.csv',index=False)
labels={'tabpfn_native':'TabPFN native','tabpfn_median':'TabPFN median','tabpfn_median_indicator':'TabPFN median + indicator',
        'rf_median':'RF median','xgb_native':'XGBoost native'}
colors=dict(zip(labels,['#0072B2','#E69F00','#009E73','#D55E00','#CC79A7']))
names=pd.read_csv(ROOT/'configs/datasets.csv').set_index('openml_id')['name'].to_dict()
models=['tabpfn_native','rf_median','xgb_native']
plt.rcParams.update({'font.size':10,'figure.dpi':160,'axes.spines.top':False,'axes.spines.right':False})


def lines(ax,frame,configs,metric,scale=1):
    for config in configs:
        d=frame[frame.config_id==config].sort_values('test_missing_rate')
        ax.plot(d.test_missing_rate*100,d[metric]*scale,marker='o',color=colors[config],label=labels[config])
    ax.set_xticks([10,30,50]);ax.set_xlabel('Test missing rate (%)');ax.grid(alpha=.2)


fig,axes=plt.subplots(1,3,figsize=(16,4.7))
lines(axes[0],overall,models,'balanced_accuracy_mean')
axes[0].set(title='Training missing rate fixed at 10%',ylabel='Mean balanced accuracy')
lines(axes[1],overall,models,'score_drop_mean',100)
axes[1].set(title='Drop from the 10% / 10% baseline',ylabel='Balanced accuracy drop (pp)')
lines(axes[2],overall,models,'gap_vs_matched_mean',100)
axes[2].axhline(0,color='#666',linestyle='--',linewidth=1)
axes[2].set(title='Train 10% minus matched-rate training',ylabel='Balanced accuracy difference (pp)')
for ax in axes: ax.legend(fontsize=8)
fig.tight_layout();fig.savefig(OUT/'shift_overview.png',bbox_inches='tight');fig.savefig(OUT/'shift_overview.pdf',bbox_inches='tight');plt.close(fig)
fig,axes=plt.subplots(1,3,figsize=(15,4.8))
for ax,d in zip(axes,CFG['shift_experiment']['dataset_ids']):
    lines(ax,summary[summary.openml_id==d],list(labels),'balanced_accuracy_mean')
    ax.set(title=names[d],ylabel='Balanced accuracy')
handles,legend=axes[0].get_legend_handles_labels();fig.legend(handles,legend,loc='lower center',ncol=3,frameon=False)
fig.tight_layout(rect=[0,.12,1,1]);fig.savefig(OUT/'shift_by_dataset.png',bbox_inches='tight');fig.savefig(OUT/'shift_by_dataset.pdf',bbox_inches='tight');plt.close(fig)
display=overall.pivot(index='config_id',columns='test_missing_rate',values='balanced_accuracy_mean').reindex(labels).rename(index=labels)
display.columns=[f'测试 {r:.0%}' for r in display.columns];display.index.name='模型配置'
score_table=display.round(4).to_html(border=0)
details=summary.copy();details['数据集']=details.openml_id.map(names);details['模型配置']=details.config_id.map(labels)
details['测试缺失率']=details.test_missing_rate.map(lambda r:f'{r:.0%}')
details['均值 ± 标准差']=details.apply(lambda r:f'{r.balanced_accuracy_mean:.4f} ± {r.balanced_accuracy_std:.4f}',axis=1)
details['相对训练同测试缺失率的分差（百分点）']=(details.gap_vs_matched_mean*100).round(3)
detail_table=details[['数据集','模型配置','测试缺失率','均值 ± 标准差','相对训练同测试缺失率的分差（百分点）']].to_html(index=False,border=0)
high=overall[overall.test_missing_rate==.5]
sentences=[]
for config in models:
    r=high[high.config_id==config].iloc[0]
    sentences.append(f'{labels[config]} 在测试缺失 50% 时的平均 balanced accuracy 为 {r.balanced_accuracy_mean:.4f}，相对 10%/10% 基线下降 {r.score_drop_mean*100:.3f} 个百分点；相对主实验训练与测试均缺失 50% 的分差为 {r.gap_vs_matched_mean*100:+.3f} 个百分点。')
best_absolute=high[high.config_id.isin(models)].sort_values('balanced_accuracy_mean',ascending=False).iloc[0]
best_stability=high[high.config_id.isin(models)].sort_values('score_drop_mean').iloc[0]
conclusion=f'三个主要模型配置中，测试缺失 50% 时平均绝对分数最高的是 {labels[best_absolute.config_id]}，从 10%/10% 基线下降最少的是 {labels[best_stability.config_id]}。'


def embed(name):
    return 'data:image/png;base64,'+base64.b64encode((OUT/name).read_bytes()).decode()


page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>训练与测试缺失差异实验</title>
<style>body{{font:16px/1.8 system-ui,sans-serif;color:#183044;background:#f6f8fb;max-width:1300px;margin:32px auto;padding:0 24px}}section{{background:white;padding:24px;margin:20px 0;border:1px solid #dde5ed;border-radius:10px}}h1,h2{{font-weight:600}}img{{width:100%}}table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{padding:8px;text-align:left;border-bottom:1px solid #e3e8ed}}.scroll{{overflow:auto;max-height:650px}}</style>
<h1>训练与测试缺失差异实验</h1><p>协议 1.1，数据集预先固定为 wdbc、vehicle、pc4，五次分层留出，五种模型配置。训练缺失固定 10%，测试缺失为 10%、30%、50%。</p>
<section><h2>主要观察</h2><p>{conclusion}</p>{''.join('<p>'+html.escape(s)+'</p>' for s in sentences)}</section>
<section><h2>完整性与基线复用</h2><p>75 个模型分组全部成功，每组只拟合一次，并评估三个测试缺失率。交付 225 条条件结果，其中 75 条 10%/10% 记录复用主实验，新增 150 条测试条件。另重算了这 75 个基线用于一致性验证，四种指标与原记录在 1e-10 容差内一致；本轮共执行 225 次预测。</p></section>
<section><h2>平均性能、下降幅度与同缺失率训练的对照</h2><img src="{embed('shift_overview.png')}" alt="缺失差异总体性能与配对对照"><p>右图固定相同测试缺失率、划分及测试 mask，比较训练缺失固定 10% 与主实验训练缺失等于测试缺失率两种设置。正分差表示训练缺失固定 10% 的分数较高。平均分与降幅均先逐数据集汇总，再对这三个数据集等权平均。</p>{score_table}</section>
<section><h2>逐数据集表现</h2><img src="{embed('shift_by_dataset.png')}" alt="三个数据集的缺失差异曲线"><div class="scroll">{detail_table}</div></section>
<section><h2>运行与解读范围</h2><p>沿用原划分、PCG64 uniform 矩阵及种子，训练和测试 mask 相互独立，测试 mask 随缺失率嵌套。插补器仅在 10% 缺失训练集上拟合一次，随后用于全部测试条件；全部原始特征均有对应指示器。GPU 环境为 A800 MIG 2g.20gb，CPU quota 为四核，固定依赖与 checkpoint 沿用主实验，详细快照见 environment_hpc.json。</p><p>本报告只汇总三个预选数据集，不能将这里的总平均与八数据集主实验总平均直接比较。测试条件是同一模型的重复评估，五次留出也可能重叠；这里只作配对描述，不作独立样本显著性推断。ROC-AUC 仅用于 wdbc、pc4；macro-F1 与 accuracy 保存在原始 CSV。训练预处理和拟合耗时按分组保存于 groups 文件，拟合成本不能按三个测试条件重复相加。</p></section></html>'''
(OUT/'缺失差异实验报告.html').write_text(page,encoding='utf-8')
verification={'raw_rows':225,'main_rows_reused':75,'new_predictions':150,'dataset_summary_groups':45,
              'overall_summary_groups':15,'paired_test_masks_and_seeds_verified':True,
              'main_raw_sha256':hashlib.sha256((ROOT/'results/raw_results.csv').read_bytes()).hexdigest(),
              'main_raw_unchanged':hashlib.sha256((ROOT/'results/raw_results.csv').read_bytes()).hexdigest()==json.loads((OUT/'environment_hpc.json').read_text())['main_raw_sha256']}
assert verification['main_raw_unchanged']
(OUT/'verification.json').write_text(json.dumps(verification,indent=2),encoding='utf-8')
print(json.dumps({'verification':verification,'scores_at_50_percent':high.to_dict('records')},indent=2))
