"""Paired TabPFN preprocessing analysis; reads existing scores without fitting."""
import base64
import collections
import csv
import hashlib
import html
import json
from pathlib import Path
import statistics as stats
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT/'results/raw_results.csv'
BEFORE = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
OUT = ROOT/'results/ablation'
OUT.mkdir(exist_ok=True)
CONFIG = json.loads((ROOT/'configs/experiment.json').read_text(encoding='utf-8'))
CONFIG_SHA = hashlib.sha256((ROOT/'configs/experiment.json').read_bytes()).hexdigest()


def read(path):
    with path.open(encoding='utf-8',newline='') as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (OUT/name).open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def average(values):
    values=[v for v in values if v is not None]
    return stats.mean(values) if values else None


manifest={int(r['openml_id']):r for r in read(ROOT/'configs/datasets.csv')}
configs=['tabpfn_native','tabpfn_median','tabpfn_median_indicator']
rows=[r for r in read(SOURCE) if r['config_id'] in configs]
assert len(rows)==480
indexed={}
for r in rows:
    assert r['status']=='success' and r['config_sha256']==CONFIG_SHA
    assert r['data_sha256']==manifest[int(r['openml_id'])]['sha256']
    assert r['train_missing_rate']==r['test_missing_rate']
    key=(int(r['openml_id']),int(r['split_seed']),float(r['train_missing_rate']),r['config_id'])
    assert key not in indexed
    indexed[key]=r
for d in CONFIG['main_dataset_ids']:
    for seed in CONFIG['split']['seeds']:
        for rate in CONFIG['missingness']['rates']:
            assert all((d,seed,rate,c) in indexed for c in configs)

contrasts=[('median_vs_native','tabpfn_median','tabpfn_native'),
           ('indicator_vs_native','tabpfn_median_indicator','tabpfn_native'),
           ('indicator_vs_median','tabpfn_median_indicator','tabpfn_median')]
metrics=['balanced_accuracy','macro_f1','roc_auc','accuracy']
pairs=[]
groups=collections.defaultdict(list)
for contrast,treatment,reference in contrasts:
    for d in CONFIG['main_dataset_ids']:
        for seed in CONFIG['split']['seeds']:
            for rate in CONFIG['missingness']['rates']:
                a=indexed[d,seed,rate,treatment]
                b=indexed[d,seed,rate,reference]
                assert all(a[k]==b[k] for k in ['mask_seed','model_seed','data_sha256','config_sha256',
                    'realized_train_missing_rate','realized_test_missing_rate'])
                row={'contrast':contrast,'openml_id':d,'dataset':manifest[d]['name'],
                     'split_seed':seed,'mask_seed':a['mask_seed'],'model_seed':a['model_seed'],
                     'missing_rate':rate,'treatment':treatment,'reference':reference}
                for metric in metrics:
                    row['delta_'+metric]=float(a[metric])-float(b[metric]) if a[metric] and b[metric] else None
                pairs.append(row)
                groups[contrast,d,rate].append(row)
write('paired_differences.csv',pairs)
summaries=[]
for (contrast,d,rate),members in groups.items():
    values=[r['delta_balanced_accuracy'] for r in members]
    assert len(values)==5
    summaries.append({'contrast':contrast,'openml_id':d,'dataset':manifest[d]['name'],
        'missing_rate':rate,'n_splits':5,'delta_ba_mean':stats.mean(values),
        'delta_ba_std':stats.stdev(values),'delta_ba_min':min(values),'delta_ba_max':max(values),
        'positive_splits':sum(v>1e-12 for v in values),'tied_splits':sum(abs(v)<=1e-12 for v in values),
        'negative_splits':sum(v < -1e-12 for v in values),
        'delta_macro_f1_mean':average(r['delta_macro_f1'] for r in members),
        'delta_roc_auc_mean':average(r['delta_roc_auc'] for r in members),
        'delta_accuracy_mean':average(r['delta_accuracy'] for r in members)})
write('paired_summary_by_dataset.csv',summaries)
overall=[]
for contrast,_,_ in contrasts:
    for rate in CONFIG['missingness']['rates']:
        cells=[r for r in summaries if r['contrast']==contrast and r['missing_rate']==rate]
        values=[r['delta_ba_mean'] for r in cells]
        assert len(values)==8
        overall.append({'contrast':contrast,'missing_rate':rate,'n_datasets':8,'n_pairs':40,
            'delta_ba_mean':stats.mean(values),'dataset_delta_ba_std':stats.stdev(values),
            'datasets_improved':sum(v>1e-12 for v in values),
            'datasets_tied':sum(abs(v)<=1e-12 for v in values),
            'datasets_worse':sum(v < -1e-12 for v in values),
            'datasets_positive_all_5_splits':sum(r['positive_splits']==5 for r in cells),
            'delta_macro_f1_mean':average(r['delta_macro_f1_mean'] for r in cells),
            'delta_roc_auc_mean':average(r['delta_roc_auc_mean'] for r in cells)})
write('paired_summary_overall.csv',overall)
absolute=[]
for c in configs:
    for rate in CONFIG['missingness']['rates']:
        selected=[r for r in rows if r['config_id']==c and float(r['train_missing_rate'])==rate]
        assert len(selected)==40
        absolute.append({'config_id':c,'missing_rate':rate,'balanced_accuracy_mean':stats.mean(float(r['balanced_accuracy']) for r in selected),
            'macro_f1_mean':stats.mean(float(r['macro_f1']) for r in selected),
            'total_seconds_mean':stats.mean(sum(float(r[k]) for k in ['preprocess_seconds','fit_seconds','predict_seconds']) for r in selected)})
write('absolute_scores_and_time.csv',absolute)

plt.rcParams.update({'font.size':10,'figure.dpi':160,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,3,figsize=(16,5.5),gridspec_kw={'width_ratios':[1,1.1,1.1]})
rates=[.1,.3,.5]
for contrast,label,color in [('median_vs_native','Median - native','#E69F00'),
                             ('indicator_vs_native','Median + indicator - native','#009E73')]:
    data=[r for r in overall if r['contrast']==contrast and r['missing_rate'] in rates]
    axes[0].plot([r['missing_rate']*100 for r in data],[r['delta_ba_mean']*100 for r in data],
                 marker='o',label=label,color=color,linewidth=2)
axes[0].axhline(0,color='#666',linestyle='--',linewidth=1)
axes[0].set(xlabel='Missing rate (%)',ylabel='Change in balanced accuracy (pp)',title='Average paired change')
axes[0].set_xticks([10,30,50])
axes[0].legend(fontsize=8,loc='lower left')
axes[0].grid(alpha=.2)
matrices=[]
for contrast in ['median_vs_native','indicator_vs_median']:
    matrices.append(np.array([[next(r['delta_ba_mean'] for r in summaries if r['contrast']==contrast
        and r['openml_id']==d and r['missing_rate']==rate)*100 for rate in rates] for d in CONFIG['main_dataset_ids']]))
limit=max(float(np.abs(m).max()) for m in matrices)
for ax,matrix,title in zip(axes[1:],matrices,['Median - native','Added indicator effect']):
    plot=ax.imshow(matrix,cmap='RdBu_r',vmin=-limit,vmax=limit,aspect='auto')
    ax.set_xticks(range(3),['10%','30%','50%'])
    ax.set_yticks(range(8),[manifest[d]['name'] for d in CONFIG['main_dataset_ids']])
    ax.set(xlabel='Missing rate',title=title)
    for i in range(8):
        for j in range(3):
            ax.text(j,i,f'{matrix[i,j]:+.2f}',ha='center',va='center',fontsize=9,
                    color='white' if abs(matrix[i,j])>limit*.65 else '#18212a')
    fig.colorbar(plot,ax=ax,label='Change in balanced accuracy (pp)',shrink=.8)
fig.tight_layout()
fig.savefig(OUT/'ablation_overview.png',bbox_inches='tight')
fig.savefig(OUT/'ablation_overview.pdf',bbox_inches='tight')
plt.close(fig)


def table(headers,data):
    return '<table><thead><tr>'+''.join('<th>'+html.escape(h)+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join(
        '<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in row)+'</tr>' for row in data)+'</tbody></table>'


labels={'tabpfn_native':'原生 NaN','tabpfn_median':'中位数插补','tabpfn_median_indicator':'中位数插补加指示器'}
contrast_labels={'median_vs_native':'中位数插补 − 原生 NaN','indicator_vs_native':'插补加指示器 − 原生 NaN',
                 'indicator_vs_median':'插补加指示器 − 单纯插补'}
scores=table(['方法','0%','10%','30%','50%'],[[labels[c]]+[f"{next(r['balanced_accuracy_mean'] for r in absolute if r['config_id']==c and r['missing_rate']==rate):.4f}" for rate in CONFIG['missingness']['rates']] for c in configs])
comparison=table(['比较','缺失率','平均分差（百分点）','数据集改善 / 持平 / 下降','五次划分均增加的数据集数'],
    [[contrast_labels[r['contrast']],f"{r['missing_rate']:.0%}",f"{r['delta_ba_mean']*100:+.3f}",
      f"{r['datasets_improved']} / {r['datasets_tied']} / {r['datasets_worse']}",r['datasets_positive_all_5_splits']]
     for r in overall if r['missing_rate']>0])
detail=table(['比较','数据集','缺失率','配对分差均值 ± 标准差（百分点）','五次划分增加 / 持平 / 下降'],
    [[contrast_labels[r['contrast']],r['dataset'],f"{r['missing_rate']:.0%}",
      f"{r['delta_ba_mean']*100:+.3f} ± {r['delta_ba_std']*100:.3f}",
      f"{r['positive_splits']} / {r['tied_splits']} / {r['negative_splits']}"] for r in summaries])
high=[r for r in overall if r['missing_rate']==.5]
observations=''.join(f"<p>50% 缺失时，{contrast_labels[r['contrast']]}的平均分差为 {r['delta_ba_mean']*100:+.3f} 个百分点；{r['datasets_improved']}/8 个数据集的五次划分平均分增加，其中 {r['datasets_positive_all_5_splits']}/8 个数据集在五次划分中均增加。</p>" for r in high)
consistent=[r for r in summaries if r['missing_rate']==.5 and r['contrast']=='median_vs_native' and r['positive_splits']==5]
for cell in consistent:
    observations+=f"<p>{cell['dataset']} 是 50% 缺失时中位数插补相对原生 NaN 在五次划分中均增加的数据集，平均增加 {cell['delta_ba_mean']*100:.3f} 个百分点。这表明整体平均变化与具体数据集的效果需要分别查看。</p>"
cases=[]
for contrast in ['median_vs_native','indicator_vs_median']:
    cells=[r for r in summaries if r['contrast']==contrast and r['missing_rate']==.5]
    for title,cell in [('最高平均分差',max(cells,key=lambda r:r['delta_ba_mean'])),('最低平均分差',min(cells,key=lambda r:r['delta_ba_mean']))]:
        cases.append([contrast_labels[contrast],title,cell['dataset'],f"{cell['delta_ba_mean']*100:+.3f}",f"{cell['positive_splits']} / {cell['tied_splits']} / {cell['negative_splits']}"])
case_table=table(['比较','案例','数据集','分差（百分点）','五次划分增加 / 持平 / 下降'],cases)
png=base64.b64encode((OUT/'ablation_overview.png').read_bytes()).decode()
page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>实验3 TabPFN 预处理消融</title>
<style>body{{font:16px/1.8 system-ui,sans-serif;color:#183044;background:#f6f8fb;max-width:1280px;margin:32px auto;padding:0 20px}}section{{background:white;border:1px solid #dce3eb;border-radius:10px;padding:24px;margin:20px 0}}h1,h2{{font-weight:600}}table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{text-align:left;padding:9px;border-bottom:1px solid #e3e8ed}}img{{width:100%}}.scroll{{overflow:auto;max-height:600px}}</style>
<h1>实验3 TabPFN 预处理消融</h1><p>2026-11-03，协议 1.1。使用已有 480 条 TabPFN 结果，未新增拟合；8 个数据集、5 次分层留出、4 档 MCAR 缺失率、3 种输入配置。</p>
<section><h2>主要观察</h2><p>本次八个数据集等权汇总中，10%、30%、50% 缺失时原生 NaN 的平均 balanced accuracy 均高于两种额外预处理。部分数据集从插补或指示器中受益，改善情况随缺失率和划分变化。</p>{observations}</section>
<section><h2>绝对分类分数</h2>{scores}<p>每个数据集先对五次划分取平均，再对八个数据集等权平均。</p></section>
<section><h2>配对分差与数据集差异</h2><img src="data:image/png;base64,{png}" alt="平均配对分差及逐数据集消融热图"><p>正分差表示左侧处理方法得分较高；1 个百分点等于 balanced accuracy 增加 0.01。右侧热图把添加指示器的效果与插补本身分开。</p>{comparison}</section>
<section><h2>50% 缺失下的对照案例</h2>{case_table}<p>案例根据平均配对分差选择，五次划分的方向计数同时保留。</p></section>
<section><h2>逐数据集配对结果</h2><div class="scroll">{detail}</div></section>
<section><h2>分析方法与适用范围</h2><p>每个比较严格匹配数据集、划分种子、mask 种子、模型种子与实际缺失比例，先逐划分相减，再汇总均值和样本标准差。三个比较合计产生 480 条配对分差、96 组逐数据集汇总和 12 组整体汇总。保留 0% 缺失作为对照：全零指示器也可能因输入列数及模型内部处理改变结果，不能预设其与原生输入完全相同。</p><p>五次重复留出可能重叠，方向计数和标准差用于描述，不作为显著性检验。ROC-AUC 的分差仅汇总五个二分类数据集，macro-F1 分差涵盖全部八个数据集，均保存在 CSV 中。运行时间记录保存在 absolute_scores_and_time.csv；这些是原实验测得的同机耗时，没有重新计时。结论限于固定 TabPFN v2 checkpoint、数值型分类数据和本次 MCAR 设置。</p></section></html>'''
(OUT/'预处理消融报告.html').write_text(page,encoding='utf-8')
assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()==BEFORE
verification={'raw_sha256':BEFORE,'config_sha256':CONFIG_SHA,'source_tabpfn_rows':480,
    'paired_rows':len(pairs),'dataset_summary_rows':len(summaries),'overall_summary_rows':len(overall),
    'matching_metadata_verified':True,'source_unchanged':True,'additional_model_fits':0,
    'analysis_python':sys.version,'analysis_matplotlib':matplotlib.__version__,
    'analysis_numpy':np.__version__,'analysis_script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
(OUT/'verification.json').write_text(json.dumps(verification,indent=2),encoding='utf-8')
print(json.dumps({'verification':verification,'at_50_percent':high},indent=2))
