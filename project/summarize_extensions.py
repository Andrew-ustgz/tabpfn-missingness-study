"""Report the new CatBoost scores and paired observed-driver experiment."""
import base64
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent;OUT=ROOT/'results/extensions'
EXT=json.loads((ROOT/'configs/extensions.json').read_text(encoding='utf-8'))
EHASH=hashlib.sha256((ROOT/'configs/extensions.json').read_bytes()).hexdigest()
assert json.loads((OUT/'completion.json').read_text())['complete']
old=pd.read_csv(ROOT/'results/raw_results.csv');cat=pd.read_csv(OUT/'catboost_raw_results.csv')
mech=pd.read_csv(OUT/'mechanism_raw_results.csv')
assert len(cat)==160 and len(mech)==720 and cat.status.eq('success').all() and mech.status.eq('success').all()
assert cat.extension_sha256.eq(EHASH).all() and mech.extension_sha256.eq(EHASH).all()
old['missing_rate']=old.train_missing_rate
combined=pd.concat([old,cat],ignore_index=True)
keys=['openml_id','split_seed','config_id','missing_rate']
assert len(combined)==960 and not combined.duplicated(keys).any()
combined.to_csv(OUT/'catboost_combined_results.csv',index=False)
baseline=combined[combined.missing_rate==0][['openml_id','split_seed','config_id','balanced_accuracy']].rename(columns={'balanced_accuracy':'baseline_ba'})
combined=combined.merge(baseline,on=['openml_id','split_seed','config_id'],validate='many_to_one')
combined['relative_drop_percent']=100*(combined.baseline_ba-combined.balanced_accuracy)/combined.baseline_ba
cat_summary=combined.groupby(['openml_id','config_id','missing_rate']).agg(n=('balanced_accuracy','size'),
    balanced_accuracy_mean=('balanced_accuracy','mean'),balanced_accuracy_std=('balanced_accuracy','std'),
    macro_f1_mean=('macro_f1','mean'),roc_auc_mean=('roc_auc','mean'),relative_drop_percent_mean=('relative_drop_percent','mean')).reset_index()
assert len(cat_summary)==192 and cat_summary.n.eq(5).all()
cat_summary.to_csv(OUT/'catboost_summary_by_dataset.csv',index=False)
cat_overall=cat_summary.groupby(['config_id','missing_rate']).agg(n_datasets=('openml_id','nunique'),
    balanced_accuracy_mean=('balanced_accuracy_mean','mean'),relative_drop_percent_mean=('relative_drop_percent_mean','mean')).reset_index()
cat_overall.to_csv(OUT/'catboost_summary_overall.csv',index=False)
cat_pairs=cat.merge(old[old.config_id=='tabpfn_native'][['openml_id','split_seed','missing_rate','balanced_accuracy']],
    on=['openml_id','split_seed','missing_rate'],suffixes=('_catboost','_tabpfn'),validate='one_to_one')
cat_pairs['catboost_minus_tabpfn']=cat_pairs.balanced_accuracy_catboost-cat_pairs.balanced_accuracy_tabpfn
cat_pairs.to_csv(OUT/'catboost_paired_vs_tabpfn.csv',index=False)
cat_pair_summary=cat_pairs.groupby(['openml_id','missing_rate']).agg(n=('catboost_minus_tabpfn','size'),
    delta_ba_mean=('catboost_minus_tabpfn','mean'),delta_ba_std=('catboost_minus_tabpfn','std'),
    positive_splits=('catboost_minus_tabpfn',lambda x:int((x>1e-12).sum())),
    negative_splits=('catboost_minus_tabpfn',lambda x:int((x < -1e-12).sum()))).reset_index()
cat_pair_summary.to_csv(OUT/'catboost_paired_summary.csv',index=False)
assert not mech.duplicated(['mechanism']+keys).any()
nonzero=mech[mech.missing_rate>0]
for col in ['train_mask_sha256','test_mask_sha256']:
    assert nonzero.groupby(['mechanism','openml_id','split_seed','missing_rate'])[col].nunique().eq(1).all()
mar=mech[mech.mechanism=='mar_like'];mc=mech[mech.mechanism=='mcar_anchor']
paired=mar.merge(mc,on=keys,suffixes=('_mar','_mcar'),validate='one_to_one')
assert len(paired)==360
for field in ['realized_train_full_rate','realized_test_full_rate','realized_train_eligible_rate','realized_test_eligible_rate','data_sha256','mask_seed','model_seed']:
    assert paired[field+'_mar'].eq(paired[field+'_mcar']).all()
for metric in ['balanced_accuracy','macro_f1','accuracy','roc_auc']:
    paired['delta_'+metric]=paired[metric+'_mar']-paired[metric+'_mcar']
paired.to_csv(OUT/'mechanism_paired_results.csv',index=False)
summary=mech.groupby(['mechanism','openml_id','config_id','missing_rate']).agg(n=('balanced_accuracy','size'),
    balanced_accuracy_mean=('balanced_accuracy','mean'),balanced_accuracy_std=('balanced_accuracy','std'),
    macro_f1_mean=('macro_f1','mean'),roc_auc_mean=('roc_auc','mean')).reset_index()
assert len(summary)==144 and summary.n.eq(5).all()
summary.to_csv(OUT/'mechanism_summary_by_dataset.csv',index=False)
overall=summary.groupby(['mechanism','config_id','missing_rate']).agg(n_datasets=('openml_id','nunique'),balanced_accuracy_mean=('balanced_accuracy_mean','mean')).reset_index()
overall.to_csv(OUT/'mechanism_summary_overall.csv',index=False)
deltas=paired.groupby(['openml_id','config_id','missing_rate']).agg(n=('delta_balanced_accuracy','size'),
    delta_ba_mean=('delta_balanced_accuracy','mean'),delta_ba_std=('delta_balanced_accuracy','std'),
    delta_macro_f1_mean=('delta_macro_f1','mean'),delta_roc_auc_mean=('delta_roc_auc','mean')).reset_index()
deltas.to_csv(OUT/'mechanism_deltas_by_dataset.csv',index=False)
delta_overall=deltas.groupby(['config_id','missing_rate']).agg(n_datasets=('openml_id','nunique'),delta_ba_mean=('delta_ba_mean','mean'),
    datasets_improved=('delta_ba_mean',lambda x:int((x>1e-12).sum())),datasets_worse=('delta_ba_mean',lambda x:int((x < -1e-12).sum()))).reset_index()
delta_overall.to_csv(OUT/'mechanism_deltas_overall.csv',index=False)
prekeys=['mechanism','openml_id','split_seed','missing_rate']
native=mech[mech.config_id=='tabpfn_native'][prekeys+['balanced_accuracy']].rename(columns={'balanced_accuracy':'native_ba'})
prepaired=mech[mech.config_id.isin(['tabpfn_median','tabpfn_median_indicator'])].merge(native,on=prekeys,validate='many_to_one')
prepaired['preprocessing_delta_ba']=prepaired.balanced_accuracy-prepaired.native_ba
prepaired.to_csv(OUT/'preprocessing_paired_results.csv',index=False)
predataset=prepaired.groupby(['mechanism','openml_id','config_id','missing_rate']).agg(n=('preprocessing_delta_ba','size'),
    delta_ba_mean=('preprocessing_delta_ba','mean'),delta_ba_std=('preprocessing_delta_ba','std')).reset_index()
predataset.to_csv(OUT/'preprocessing_deltas_by_dataset.csv',index=False)
preoverall=predataset.groupby(['mechanism','config_id','missing_rate']).agg(delta_ba_mean=('delta_ba_mean','mean'),
    datasets_improved=('delta_ba_mean',lambda x:int((x>1e-12).sum())),datasets_worse=('delta_ba_mean',lambda x:int((x < -1e-12).sum()))).reset_index()
preoverall.to_csv(OUT/'preprocessing_deltas_overall.csv',index=False)
labels={'tabpfn_native':'TabPFN native','tabpfn_median':'TabPFN median','tabpfn_median_indicator':'TabPFN median + indicator',
        'rf_median':'RF median','xgb_native':'XGBoost native','catboost_native':'CatBoost native'}
colors=dict(zip(labels,['#0072B2','#E69F00','#009E73','#D55E00','#CC79A7','#222222']))
primary=['tabpfn_native','rf_median','xgb_native','catboost_native']
plt.rcParams.update({'font.size':10,'figure.dpi':160,'axes.spines.top':False,'axes.spines.right':False})


def lines(ax,frame,configs,metric,scale=1):
    for c in configs:
        d=frame[frame.config_id==c].sort_values('missing_rate')
        ax.plot(d.missing_rate*100,d[metric]*scale,marker='o',color=colors[c],label=labels[c])
    ax.set_xticks([0,10,30,50]);ax.grid(alpha=.2)


fig,axes=plt.subplots(1,2,figsize=(12,4.5))
lines(axes[0],cat_overall,primary,'balanced_accuracy_mean');axes[0].set(title='Original MCAR: eight datasets',xlabel='Missing rate across all features (%)',ylabel='Mean balanced accuracy')
lines(axes[1],cat_overall,primary,'relative_drop_percent_mean');axes[1].set(title='Drop from each complete-data baseline',xlabel='Missing rate across all features (%)',ylabel='Relative drop (%)')
for ax in axes:ax.legend(fontsize=8)
fig.tight_layout();fig.savefig(OUT/'catboost_comparison.png',bbox_inches='tight');fig.savefig(OUT/'catboost_comparison.pdf',bbox_inches='tight');plt.close(fig)
fig,axes=plt.subplots(2,2,figsize=(12,9))
for ax,mechanism,title in [(axes[0,0],'mcar_anchor','Paired MCAR: observed driver protected'),(axes[0,1],'mar_like','MAR-like: observed-driver dependent')]:
    lines(ax,overall[overall.mechanism==mechanism],primary,'balanced_accuracy_mean')
    ax.set(title=title,xlabel='Eligible-cell missing rate (%)',ylabel='Mean balanced accuracy');ax.legend(fontsize=8)
top_values=overall[overall.config_id.isin(primary)].balanced_accuracy_mean
for ax in axes[0]:ax.set_ylim(top_values.min()-.015,top_values.max()+.015)
lines(axes[1,0],delta_overall,primary,'delta_ba_mean',100);axes[1,0].axhline(0,color='#777',linestyle='--',linewidth=1)
axes[1,0].set(title='MAR-like minus paired MCAR',xlabel='Eligible-cell missing rate (%)',ylabel='Paired balanced accuracy difference (pp)');axes[1,0].legend(fontsize=8)
lines(axes[1,1],overall[overall.mechanism=='mar_like'],list(labels)[:3],'balanced_accuracy_mean')
axes[1,1].set(title='TabPFN preprocessing under MAR-like',xlabel='Eligible-cell missing rate (%)',ylabel='Mean balanced accuracy');axes[1,1].legend(fontsize=8)
fig.tight_layout();fig.savefig(OUT/'mechanism_comparison.png',bbox_inches='tight');fig.savefig(OUT/'mechanism_comparison.pdf',bbox_inches='tight');plt.close(fig)
with np.load(OUT/'masks/1510_0_30.npz') as masks:
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,mechanism,title in zip(axes,['mcar_anchor','mar_like'],['Paired MCAR','MAR-like']):
        mask=masks[mechanism+'_train'];z=masks['z_train']
        ax.scatter((z+1)/2,mask[:,1:].mean(axis=1),s=12,alpha=.4,color='#0072B2' if mechanism=='mcar_anchor' else '#D55E00')
        ax.axhline(mask[:,1:].mean(),color='#777',linestyle='--',linewidth=1)
        ax.set(title=title,xlabel='Observed driver percentile (training CDF)',ylabel='Missing fraction of eligible features per row',ylim=(-.03,1.03))
    fig.tight_layout();fig.savefig(OUT/'missingness_example.png',bbox_inches='tight');fig.savefig(OUT/'missingness_example.pdf',bbox_inches='tight');plt.close(fig)


def score_table(frame,mechanism=None):
    if mechanism is not None:frame=frame[frame.mechanism==mechanism]
    d=frame.pivot(index='config_id',columns='missing_rate',values='balanced_accuracy_mean').reindex(labels).rename(index=labels)
    d.columns=[f'{r:.0%}' for r in d.columns];d.index.name='配置'
    return d.round(4).to_html(border=0)


def embed(name):return 'data:image/png;base64,'+base64.b64encode((OUT/name).read_bytes()).decode()


cat50=cat_overall[(cat_overall.missing_rate==.5)&cat_overall.config_id.isin(primary)].sort_values('balanced_accuracy_mean',ascending=False)
mar50=overall[(overall.mechanism=='mar_like')&(overall.missing_rate==.5)&overall.config_id.isin(primary)].sort_values('balanced_accuracy_mean',ascending=False)
catrow=cat50[cat50.config_id=='catboost_native'].iloc[0]
delta50=delta_overall[delta_overall.missing_rate==.5]
observations=f"原八数据集 MCAR 在 50% 缺失时，CatBoost 的平均 balanced accuracy 为 {catrow.balanced_accuracy_mean:.4f}；四个主要模型配置中平均分最高的是 {labels[cat50.iloc[0].config_id]}（{cat50.iloc[0].balanced_accuracy_mean:.4f}）。三数据集 MAR-like 在 50% 可遮蔽单元格缺失时，四个主要模型配置中平均分最高的是 {labels[mar50.iloc[0].config_id]}（{mar50.iloc[0].balanced_accuracy_mean:.4f}）。"
mc50=overall[(overall.mechanism=='mcar_anchor')&(overall.missing_rate==.5)&overall.config_id.isin(primary)].sort_values('balanced_accuracy_mean',ascending=False)
observations+=f"同一三数据集配套 MCAR 的 50% 条件中，平均分最高的是 {labels[mc50.iloc[0].config_id]}（{mc50.iloc[0].balanced_accuracy_mean:.4f}）。这里的平均排名随机制变化，不代表每个数据集或每次划分都发生相同反转。"
tab30=overall[(overall.mechanism=='mar_like')&(overall.missing_rate==.3)].set_index('config_id').balanced_accuracy_mean
mar_gain=preoverall[(preoverall.mechanism=='mar_like')&(preoverall.config_id=='tabpfn_median_indicator')&(preoverall.missing_rate==.3)].iloc[0]
mc_gain=preoverall[(preoverall.mechanism=='mcar_anchor')&(preoverall.config_id=='tabpfn_median_indicator')&(preoverall.missing_rate==.3)].iloc[0]
observations+=f"MAR-like 的 30% 条件中，插补加指示器相对 TabPFN 原生 NaN 的平均分差为 {mar_gain.delta_ba_mean*100:+.3f} 个百分点，三个数据集中 {mar_gain.datasets_improved} 个均值增加、{mar_gain.datasets_worse} 个下降。相同三数据集的配套 MCAR 也有 {mc_gain.delta_ba_mean*100:+.3f} 个百分点的平均增益；两机制下增益之差为 {(mar_gain.delta_ba_mean-mc_gain.delta_ba_mean)*100:+.3f} 个百分点。这里同时存在数据子集和机制条件的区别，不将全部预处理增益归因于 MAR-like。所有缺失率下的配对结果均保存在 preprocessing_deltas_overall.csv。"
details=[]
for c in primary:
    r=delta50[delta50.config_id==c].iloc[0]
    details.append(f"{labels[c]} 的 MAR-like 相对配套 MCAR 平均分差为 {r.delta_ba_mean*100:+.3f} 个百分点，三个数据集中 {r.datasets_improved} 个均值较高、{r.datasets_worse} 个较低。")
profiles=pd.read_csv(OUT/'mask_profiles.csv')
corr=profiles.groupby(['mechanism','missing_rate']).driver_missingness_correlation.mean().reset_index()
corr.to_csv(OUT/'missingness_correlation_summary.csv',index=False)
meta=json.loads((OUT/'environment_hpc.json').read_text())
main_sha=hashlib.sha256((ROOT/'results/raw_results.csv').read_bytes()).hexdigest();assert main_sha==meta['main_raw_sha256']
names=pd.read_csv(ROOT/'configs/datasets.csv').set_index('openml_id')['name'].to_dict()
case_table=cat_summary[(cat_summary.openml_id.isin([40,1049,54]))&(cat_summary.missing_rate==.5)&cat_summary.config_id.isin(primary)].pivot(index='openml_id',columns='config_id',values='balanced_accuracy_mean')
case_table=case_table.reindex([40,1049,54]).rename(index=names,columns=labels).round(4).to_html(border=0)
page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>MAR-like 与 CatBoost 扩展实验</title><style>body{{font:16px/1.8 system-ui,sans-serif;color:#183044;background:#f6f8fb;max-width:1320px;margin:32px auto;padding:0 24px}}section{{background:white;padding:24px;margin:20px 0;border:1px solid #dde5ed;border-radius:10px}}h1,h2{{font-weight:600}}img{{width:100%}}table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{padding:9px;text-align:left;border-bottom:1px solid #e3e8ed}}</style>
<h1>第 6 步 MAR-like 与 CatBoost 扩展实验</h1><p>扩展协议 1.0，固定于 2026-11-04。新增 700 次拟合全部成功，原主实验 CSV 保持不变。</p>
<section><h2>主要观察</h2><p>{observations}</p>{''.join('<p>'+s+'</p>' for s in details)}</section>
<section><h2>CatBoost 补齐原八数据集 MCAR 对照</h2><p>固定 CatBoost 1.2.8、100 轮、深度 6、CPU 四线程、原生 NaN，学习率采用该版本自动默认值并保存实际参数。新增 160 条记录，与原 800 条结果组成 960 条模型条件结果；共用原全部特征 Bernoulli MCAR mask。100 轮是预设预算，此处不代表 CatBoost 完全默认或调参最优性能。</p><img src="{embed('catboost_comparison.png')}" alt="CatBoost补充基线的性能与下降曲线">{score_table(cat_overall)}<h3>原三个典型案例在新增基线后的 50% 缺失分数</h3>{case_table}<p>原案例报告的树模型参照仅含 RF 和 XGBoost；本表保留同一批案例并补充 CatBoost，没有重新挑选有利数据集。CatBoost 与 TabPFN 的逐划分配对结果见 catboost_paired_vs_tabpfn.csv。</p></section>
<section><h2>观测特征驱动缺失与配套 MCAR</h2><p>三个数据集预先固定为 wdbc、vehicle、pc4。分别始终保留第一个特征 V1、COMPACTNESS、LOC_BLANK，以训练集经验 CDF 将驱动映射到 [-1,1]，测试集使用相同映射。其余单元格按 -log(U)×exp(-3z) 从小到大选取指定数量遮蔽，标签不参与缺失生成。</p><p>配套 MCAR 也保留同一驱动，使用相同 U，但不乘驱动权重。每个训练/测试分区，两机制缺失数量完全相同，mask 随缺失率嵌套。新增 540 次拟合，复用 180 条完整输入记录，共 720 条机制条件结果。固定缺失数量使 mask 单元格相互依赖。</p><img src="{embed('missingness_example.png')}" alt="同样缺失数量下MCAR与MAR-like的观测驱动关系"><p>示例为 wdbc、第一个划分、30% 可遮蔽单元格缺失；虚线为实际平均缺失率。完整的相关性与缺失数量记录见 mask_profiles.csv。</p></section>
<section><h2>机制变化与预处理的配对结果</h2><img src="{embed('mechanism_comparison.png')}" alt="配套MCAR与MAR-like性能配对分差及TabPFN预处理"><h3>配套 MCAR 平均分</h3>{score_table(overall,'mcar_anchor')}<h3>MAR-like 平均分</h3>{score_table(overall,'mar_like')}</section>
<section><h2>汇总方法与适用范围</h2><p>所有平均先对每个数据集五次分层留出汇总，再按数据集等权平均。MAR-like 与配套 MCAR 逐划分配对，保留均值、样本标准差和各数据集方向计数；留出测试集可能重叠，不作独立样本显著性推断。ROC-AUC 只用于二分类数据，macro-F1 与 accuracy 也保存在原始记录中。</p><p>机制实验的目标率只针对 p−1 个可遮蔽特征，全部 p 列的缺失率约为 r×(p−1)/p。配套 MCAR 与原主实验的独立 Bernoulli MCAR 设置不同，不能直接把八数据集原实验平均与三数据集机制平均相减。结果只覆盖当前驱动、强度 3 与三个数据集，不将 MAR-like 预设为一定更难或更容易。</p><p>全部原始记录、实际 CatBoost 参数、45 组 mask、环境锁定、配对分差、逐数据集标准差、PNG/PDF 图和核验记录保存在本目录。</p></section></html>'''
(OUT/'扩展实验报告.html').write_text(page,encoding='utf-8')
verification={'catboost_rows':160,'catboost_combined_rows':960,'mechanism_rows':720,'paired_mechanism_rows':360,
 'catboost_dataset_groups':192,'mechanism_dataset_groups':144,'shared_masks_across_models_verified':True,
 'exact_paired_missing_rates_verified':True,'main_raw_unchanged':True,'main_raw_sha256':main_sha,'extension_sha256':EHASH}
(OUT/'verification.json').write_text(json.dumps(verification,indent=2),encoding='utf-8')
print(json.dumps({'verification':verification,'catboost_at_50':cat50.to_dict('records'),
    'mar_like_at_50':mar50.to_dict('records'),'mechanism_delta_at_50':delta50.to_dict('records')},indent=2))
