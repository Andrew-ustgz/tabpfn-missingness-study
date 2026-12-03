"""Create CSV summaries, publication-style plots and a standalone HTML report."""
import base64
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT/'configs/experiment.json').read_text(encoding='utf-8'))
OUT = ROOT/'results'
FIGURES = OUT/'figures'
FIGURES.mkdir(parents=True,exist_ok=True)
raw = pd.read_csv(OUT/'raw_results.csv')
keys = CONFIG['results']['unique_key']
assert not raw.duplicated(keys).any(), 'Duplicate experiment keys'
ok = raw[raw.status == 'success'].copy()
assert len(ok), 'No successful experiments'
ok['total_seconds'] = ok.preprocess_seconds + ok.fit_seconds + ok.predict_seconds
baseline = ok[ok.train_missing_rate == 0][['openml_id','split_seed','config_id','balanced_accuracy']]
baseline = baseline.rename(columns={'balanced_accuracy':'baseline_balanced_accuracy'})
ok = ok.merge(baseline,on=['openml_id','split_seed','config_id'],how='left',validate='many_to_one')
ok['score_drop'] = ok.baseline_balanced_accuracy - ok.balanced_accuracy
ok['relative_drop_percent'] = 100 * ok.score_drop / ok.baseline_balanced_accuracy.replace(0,float('nan'))
group = ['openml_id','config_id','train_missing_rate']
summary = ok.groupby(group).agg(
    n=('balanced_accuracy','size'),balanced_accuracy_mean=('balanced_accuracy','mean'),
    balanced_accuracy_std=('balanced_accuracy','std'),macro_f1_mean=('macro_f1','mean'),
    macro_f1_std=('macro_f1','std'),roc_auc_mean=('roc_auc','mean'),roc_auc_std=('roc_auc','std'),
    relative_drop_percent_mean=('relative_drop_percent','mean'),score_drop_mean=('score_drop','mean'),
    total_seconds_mean=('total_seconds','mean')).reset_index()
summary.to_csv(OUT/'summary_by_dataset.csv',index=False)
ok.to_csv(OUT/'results_with_baselines.csv',index=False)
overall = summary.groupby(['config_id','train_missing_rate']).agg(
    datasets=('openml_id','nunique'),balanced_accuracy_mean=('balanced_accuracy_mean','mean'),
    relative_drop_percent_mean=('relative_drop_percent_mean','mean'),
    total_seconds_mean=('total_seconds_mean','mean')).reset_index()
overall.to_csv(OUT/'summary_overall.csv',index=False)
names = pd.read_csv(ROOT/'configs/datasets.csv').set_index('openml_id')['name'].to_dict()
labels = {'tabpfn_native':'TabPFN native','tabpfn_median':'TabPFN median',
          'tabpfn_median_indicator':'TabPFN median + indicator','rf_median':'RF median','xgb_native':'XGBoost native'}
colors = dict(zip(labels, ['#0072B2','#E69F00','#009E73','#D55E00','#CC79A7']))
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150})


def lines(ax, frame, configs, metric):
    for config in configs:
        data = frame[frame.config_id == config].sort_values('train_missing_rate')
        ax.plot(data.train_missing_rate*100,data[metric],marker='o',label=labels[config],color=colors[config],linewidth=1.8)
    ax.set_xticks([0,10,30,50])
    ax.set_xlabel('Missing rate (%)')
    ax.grid(alpha=.2)


fig,axes = plt.subplots(1,3,figsize=(16,4.5))
main_configs = ['tabpfn_native','rf_median','xgb_native']
lines(axes[0],overall,main_configs,'balanced_accuracy_mean')
axes[0].set(title='Model comparison',ylabel='Mean balanced accuracy')
lines(axes[1],overall,main_configs,'relative_drop_percent_mean')
axes[1].set(title='Drop from each clean baseline',ylabel='Relative drop (%)')
lines(axes[2],overall,list(labels)[:3],'balanced_accuracy_mean')
axes[2].set(title='TabPFN preprocessing',ylabel='Mean balanced accuracy')
for ax in axes:
    ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIGURES/'overview.png',bbox_inches='tight')
fig.savefig(FIGURES/'overview.pdf',bbox_inches='tight')
plt.close(fig)
fig,axes = plt.subplots(2,4,figsize=(16,8),sharex=True)
for ax,dataset_id in zip(axes.flat,CONFIG['main_dataset_ids']):
    frame = summary[summary.openml_id == dataset_id]
    lines(ax,frame,list(labels),'balanced_accuracy_mean')
    ax.set(title=names[dataset_id],ylabel='Balanced accuracy')
handles,legend = axes.flat[0].get_legend_handles_labels()
fig.legend(handles,legend,loc='lower center',ncol=3,frameon=False)
fig.tight_layout(rect=[0,.08,1,1])
fig.savefig(FIGURES/'per_dataset.png',bbox_inches='tight')
fig.savefig(FIGURES/'per_dataset.pdf',bbox_inches='tight')
plt.close(fig)


def embedded(name):
    return 'data:image/png;base64,'+base64.b64encode((FIGURES/name).read_bytes()).decode()


display = summary.copy()
display['数据集'] = display.openml_id.map(names)
display['配置'] = display.config_id.map(labels)
display['缺失率'] = display.train_missing_rate.map(lambda x:f'{x:.0%}')
display['Balanced accuracy 均值 ± 标准差'] = display.apply(
    lambda x:f'{x.balanced_accuracy_mean:.4f} ± {x.balanced_accuracy_std:.4f}' if pd.notna(x.balanced_accuracy_std) else f'{x.balanced_accuracy_mean:.4f}（单次）',axis=1)
display['重复次数'] = display.n
display = display[['数据集','配置','缺失率','Balanced accuracy 均值 ± 标准差','重复次数']]
counts = raw.status.value_counts().to_dict()
complete = len(raw)==800 and len(ok)==800 and (summary.n==5).all() and len(summary)==160
status = '正式实验完整' if complete else '结果尚不完整，暂不作完整实验结论'
leaders=[]
for rate in CONFIG['missingness']['rates']:
    frame = overall[overall.train_missing_rate==rate].sort_values('balanced_accuracy_mean',ascending=False)
    leader = frame.iloc[0]
    leaders.append(f'{rate:.0%} 缺失时，当前平均分最高为 {labels[leader.config_id]}（{leader.balanced_accuracy_mean:.4f}）')
observations = '；'.join(leaders)+'。' if complete else '本报告展示当前已完成任务，待任务齐全后再比较完整排名。'
comparison = overall.pivot(index='config_id',columns='train_missing_rate',values='balanced_accuracy_mean')
comparison = comparison.reindex(list(labels)).rename(index=labels)
comparison.columns = [f'{rate:.0%} 缺失' for rate in comparison.columns]
comparison.index.name = '配置'
comparison_table = comparison.round(4).to_html(border=0)
case_text = ''
if complete:
    robust = overall[(overall.train_missing_rate == .5) & overall.config_id.isin(main_configs)]
    best_robust = robust.sort_values('relative_drop_percent_mean').iloc[0]
    observations += f'三个主要模型配置中，50% 缺失时平均相对降幅最小的是 {labels[best_robust.config_id]}（{best_robust.relative_drop_percent_mean:.2f}%）。'
    native_score = overall[(overall.train_missing_rate==.5) & (overall.config_id=='tabpfn_native')].iloc[0].balanced_accuracy_mean
    for config in ['tabpfn_median','tabpfn_median_indicator']:
        score = overall[(overall.train_missing_rate==.5) & (overall.config_id==config)].iloc[0].balanced_accuracy_mean
        observations += f'在 50% 缺失时，{labels[config]} 相对原生 NaN 的平均分差为 {score-native_score:+.4f}。'
    wide = summary[summary.train_missing_rate==.5].pivot(index='openml_id',columns='config_id',values='balanced_accuracy_mean')
    gap = wide.tabpfn_native - wide[['rf_median','xgb_native']].max(axis=1)
    info = pd.read_csv(ROOT/'configs/datasets.csv').set_index('openml_id')
    case_rows=[]
    for label,dataset_id in [('TabPFN 相对分差最高',gap.idxmax()),('TabPFN 相对分差最低',gap.idxmin())]:
        d=info.loc[dataset_id]
        case_rows.append({'案例':label,'数据集':d['name'],'样本数':d.n_samples,'特征数':d.n_features,
            '最小类占比':f'{d.minority_class_size/d.n_samples:.1%}',
            'TabPFN 原生分数':round(wide.loc[dataset_id,'tabpfn_native'],4),
            '较强树模型分数':round(wide.loc[dataset_id,['rf_median','xgb_native']].max(),4),
            '分差':round(gap.loc[dataset_id],4)})
    case_text = '<section><h2>50% 缺失下的两个对照案例</h2><p>以下案例根据 TabPFN 原生 NaN 与该数据集较强树模型的平均分差选择，列示样本规模、特征数与类别比例，供后续分析差异来源。</p>'+pd.DataFrame(case_rows).to_html(index=False,border=0)+'</section>'
environment = html.escape((OUT/'environment_hpc.json').read_text(encoding='utf-8')) if (OUT/'environment_hpc.json').exists() else '未记录'
page = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>缺失数据鲁棒性实验结果</title><style>body{{font:16px/1.7 system-ui,sans-serif;max-width:1300px;margin:40px auto;padding:0 24px;color:#183044;background:#f7f9fb}}h1,h2{{font-weight:600}}section{{background:white;padding:24px;margin:24px 0;border:1px solid #dde5ed;border-radius:12px}}img{{width:100%}}table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{padding:8px;border-bottom:1px solid #e3e8ed;text-align:left}}pre{{overflow:auto;font-size:13px}}.table{{overflow:auto;max-height:650px}}</style>
<h1>缺失数据下的表格模型鲁棒性</h1><p>{status}。协议 {html.escape(CONFIG['protocol_version'])}；状态统计 {html.escape(str(counts))}；预期 800 个任务。</p>
<section><h2>实验设置与主要观察</h2><p>8 个固定数据集，5 次 80/20 分层留出，MCAR 缺失率 0%、10%、30%、50%；三个模型及三种 TabPFN 预处理配置。所有配置共用划分与缺失 mask，插补只在训练集上拟合。</p><p>{observations}</p><p>总体分数先对每个数据集的五次划分取平均，再对八个数据集等权平均。相对降幅以同一配置的 0% 分数为基线。重复留出结果可能相关，本报告不作显著性推断。</p></section>
<section><h2>模型对比与预处理效果</h2><img src="{embedded('overview.png')}" alt="总体模型性能、相对降幅与预处理消融"></section>
<section><h2>跨数据集平均分</h2><p>下表使用 balanced accuracy，八个数据集等权；每个数据集先对五次划分取平均。</p>{comparison_table}</section>
<section><h2>逐数据集表现</h2><img src="{embedded('per_dataset.png')}" alt="八个数据集的性能曲线"></section>
{case_text}
<section><h2>均值与标准差</h2><div class="table">{display.to_html(index=False,border=0)}</div></section>
<section><h2>解读范围</h2><p>本实验采用固定 TabPFN v2 checkpoint 与未调参树模型，只覆盖数值型公开分类数据及 MCAR。模型对比包含各自预先指定的缺失处理方式。CPU 树模型与 GPU TabPFN 的耗时代表本机使用成本。训练与测试缺失差异实验不在本轮范围内。失败和超时不能解释为零分。</p></section>
<section><h2>运行环境</h2><pre>{environment}</pre></section></html>'''
(OUT/'实验结果.html').write_text(page,encoding='utf-8')
(OUT/'completion.json').write_text(json.dumps({'expected':800,'counts':counts,'complete':bool(complete)},indent=2),encoding='utf-8')
print(json.dumps({'complete':bool(complete),'counts':counts,'report':str(OUT/'实验结果.html')}))
