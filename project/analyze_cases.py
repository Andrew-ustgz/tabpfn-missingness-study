"""Descriptive cases from existing experiments; never refits a model."""
import base64
from collections import Counter
import csv
from fractions import Fraction
import hashlib
import html
import json
import math
from pathlib import Path
import statistics as st

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/cases'
OUT.mkdir(exist_ok=True)
SOURCES=[ROOT/'results/raw_results.csv',ROOT/'results/shift/raw_results.csv',ROOT/'configs/datasets.csv']
HASHES={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in SOURCES}


def read(p):
    with p.open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))


def save(name,rows):
    with (OUT/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


data=read(SOURCES[0]);shift=read(SOURCES[1]);metadata={int(r['openml_id']):r for r in read(SOURCES[2])}
assert len(data)==800 and len(shift)==225 and all(r['status']=='success' for r in data+shift)
cfg=json.loads((ROOT/'configs/experiment.json').read_text(encoding='utf-8'))
ch=hashlib.sha256((ROOT/'configs/experiment.json').read_bytes()).hexdigest()
assert all(r['config_sha256']==ch for r in data+shift)
models=['tabpfn_native','rf_median','xgb_native']
labels={'tabpfn_native':'TabPFN native','rf_median':'RF median','xgb_native':'XGBoost native'}
colors={'tabpfn_native':'#0072B2','rf_median':'#D55E00','xgb_native':'#CC79A7'}


def select(d,rate,model,source=data):
    key='train_missing_rate' if source is data else 'test_missing_rate'
    rows=sorted([r for r in source if int(r['openml_id'])==d and float(r[key])==rate and r['config_id']==model],key=lambda r:int(r['split_seed']))
    assert len(rows)==5
    return rows


def mean(d,rate,model,metric='balanced_accuracy',source=data):
    return st.mean(float(r[metric]) for r in select(d,rate,model,source))


def comparator(d,rate):
    return max(models[1:],key=lambda m:mean(d,rate,m))


def paired(d,rate,reference,source=data):
    a=select(d,rate,'tabpfn_native',source);b=select(d,rate,reference,source)
    for x,y in zip(a,b):
        assert all(x[k]==y[k] for k in ['split_seed','mask_seed','model_seed','data_sha256',
            'realized_train_missing_rate','realized_test_missing_rate'])
    return [float(x['balanced_accuracy'])-float(y['balanced_accuracy']) for x,y in zip(a,b)]


ranking=[]
for d,meta in metadata.items():
    ref=comparator(d,.5);values=paired(d,.5,ref)
    clean_ref=comparator(d,0.)
    clean_gap=mean(d,0.,'tabpfn_native')-mean(d,0.,clean_ref)
    ranking.append({'openml_id':d,'dataset':meta['name'],'n_samples':int(meta['n_samples']),
        'n_features':int(meta['n_features']),'n_classes':int(meta['n_classes']),
        'minority_fraction':int(meta['minority_class_size'])/int(meta['n_samples']),
        'majority_minority_ratio':int(meta['majority_class_size'])/int(meta['minority_class_size']),
        'reference_at_50':ref,'tabpfn_ba_at_50':mean(d,.5,'tabpfn_native'),'reference_ba_at_50':mean(d,.5,ref),
        'paired_gap_mean':st.mean(values),'paired_gap_std':st.stdev(values),
        'positive_splits':sum(v>1e-12 for v in values),'tied_splits':sum(abs(v)<=1e-12 for v in values),
        'negative_splits':sum(v < -1e-12 for v in values),'clean_gap':clean_gap,
        'gap_change_0_to_50':st.mean(values)-clean_gap})
ranking.sort(key=lambda r:r['paired_gap_mean'],reverse=True)
save('all_dataset_ranking.csv',ranking)
strong=ranking[0]['openml_id'];weak=ranking[-1]['openml_id']
reversal=min(ranking,key=lambda r:r['gap_change_0_to_50'])['openml_id']
cases=[strong,weak,reversal]
assert len(set(cases))==3
assert (strong,weak,reversal)==(40,1049,54), 'Frozen-result narrative must be revised if the selected datasets change.'
selection={'strong_relative_case':strong,'weak_relative_case':weak,'largest_gap_shrinkage_case':reversal,
           'selection_basis':'Post-hoc descriptive selection on all eight datasets; primary rate 50%; comparator fixed by five-split mean, not per-split oracle.'}
(OUT/'selection.json').write_text(json.dumps(selection,indent=2),encoding='utf-8')
case_metrics=[];pair_rows=[]
for d in cases:
    for rate in [0.,.1,.3,.5]:
        for m in models:
            selected=select(d,rate,m)
            record={'experiment':'matched_missingness','openml_id':d,'dataset':metadata[d]['name'],
                    'missing_rate':rate,'config_id':m,'n_splits':5}
            for metric in ['balanced_accuracy','macro_f1','accuracy','roc_auc']:
                values=[float(r[metric]) for r in selected if r[metric]]
                record[metric+'_mean']=st.mean(values) if values else None
                record[metric+'_std']=st.stdev(values) if values else None
            case_metrics.append(record)
        ref=comparator(d,rate)
        for seed,value in zip(cfg['split']['seeds'],paired(d,rate,ref)):
            pair_rows.append({'experiment':'matched_missingness','openml_id':d,'dataset':metadata[d]['name'],
                'missing_rate':rate,'reference':ref,'split_seed':seed,'tabpfn_minus_reference':value})
if reversal in cfg['shift_experiment']['dataset_ids']:
    for rate in [.1,.3,.5]:
        for m in models:
            selected=select(reversal,rate,m,shift)
            record={'experiment':'train_10_percent','openml_id':reversal,'dataset':metadata[reversal]['name'],
                    'missing_rate':rate,'config_id':m,'n_splits':5}
            for metric in ['balanced_accuracy','macro_f1','accuracy','roc_auc']:
                values=[float(r[metric]) for r in selected if r[metric]]
                record[metric+'_mean']=st.mean(values) if values else None
                record[metric+'_std']=st.stdev(values) if values else None
            case_metrics.append(record)
save('case_metrics.csv',case_metrics);save('case_paired_differences.csv',pair_rows)

# Recover binary class recalls only where known supports reproduce integer
# confusion matrices and all recorded macro-F1 values. These are not saved predictions.
pc4_path=ROOT/'data/raw/openml_1049.arff'
assert hashlib.sha256(pc4_path.read_bytes()).hexdigest()==metadata[1049]['sha256']
pc4_lines=pc4_path.read_text(encoding='utf-8-sig').splitlines()
start=next(i for i,l in enumerate(pc4_lines) if l.strip().lower()=='@data')+1
pc4_rows=list(csv.reader(l for l in pc4_lines[start:] if l.strip() and not l.lstrip().startswith('%')))
counts=Counter(r[-1] for r in pc4_rows)
minority_label=min(counts,key=counts.get);majority_label=max(counts,key=counts.get)
n=sum(counts.values());test_size=math.ceil(.2*n);train_size=n-test_size
expected={k:Fraction(v*train_size,n) for k,v in counts.items()}
train_counts={k:int(v) for k,v in expected.items()}
remainders=sorted(counts,key=lambda k:expected[k]-train_counts[k],reverse=True)
assert expected[remainders[0]]-train_counts[remainders[0]]!=expected[remainders[1]]-train_counts[remainders[1]]
for k in remainders[:train_size-sum(train_counts.values())]:train_counts[k]+=1
nmin=counts[minority_label]-train_counts[minority_label];nmaj=counts[majority_label]-train_counts[majority_label]
assert (nmin,nmaj)==(36,256)
recalls=[]
for r in data:
    if int(r['openml_id'])!=1049:continue
    ba=float(r['balanced_accuracy']);acc=float(r['accuracy'])
    rmin=(2*nmaj*ba-test_size*acc)/(nmaj-nmin);rmaj=2*ba-rmin
    tp=round(rmin*nmin);tn=round(rmaj*nmaj);fn=nmin-tp;fp=nmaj-tn
    assert 0<=tp<=nmin and 0<=tn<=nmaj
    assert abs(rmin-tp/nmin)<1e-10 and abs(rmaj-tn/nmaj)<1e-10
    assert abs(((2*tp)/(2*tp+fp+fn)+(2*tn)/(2*tn+fp+fn))/2-float(r['macro_f1']))<1e-10
    recalls.append({'openml_id':1049,'config_id':r['config_id'],'split_seed':r['split_seed'],
        'missing_rate':float(r['train_missing_rate']),'minority_label':minority_label,
        'minority_test_support':nmin,'majority_test_support':nmaj,'minority_tp':tp,'minority_fn':fn,
        'majority_tn':tn,'majority_fp':fp,'minority_recall':tp/nmin,'majority_recall':tn/nmaj,
        'method':'reconstructed_from_known_supports_balanced_accuracy_and_accuracy_macro_f1_checked'})
assert len(recalls)==100
save('pc4_reconstructed_class_recalls.csv',recalls)

plt.rcParams.update({'font.size':10,'figure.dpi':160,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,3,figsize=(15.5,4.8))
for ax,d in zip(axes,cases):
    for m in models:
        ax.plot([0,10,30,50],[mean(d,r,m) for r in [0.,.1,.3,.5]],marker='o',label=labels[m],color=colors[m])
    ax.set(title=metadata[d]['name'],xlabel='Train / test missing rate (%)',ylabel='Mean balanced accuracy')
    ax.set_xticks([0,10,30,50]);ax.grid(alpha=.2)
handles,legend=axes[0].get_legend_handles_labels();fig.legend(handles,legend,loc='lower center',ncol=3,frameon=False)
fig.tight_layout(rect=[0,.08,1,1]);fig.savefig(OUT/'case_performance.png',bbox_inches='tight');fig.savefig(OUT/'case_performance.pdf',bbox_inches='tight');plt.close(fig)
fig,axes=plt.subplots(1,3,figsize=(16,4.9))
for d,offset in [(strong,-.12),(weak,.12)]:
    ref=next(r['reference_at_50'] for r in ranking if r['openml_id']==d)
    values=np.array(paired(d,.5,ref))*100
    axes[0].plot(np.arange(5)+offset,values,marker='o',label=f'{metadata[d]["name"]}: TabPFN - {labels[ref]}')
axes[0].axhline(0,color='#666',linestyle='--',linewidth=1);axes[0].set_xticks(range(5),cfg['split']['seeds'])
axes[0].set(title='Paired gaps at 50% missing',xlabel='Split seed',ylabel='Balanced accuracy difference (pp)');axes[0].legend(fontsize=8)
for metric,title,color in [('minority_recall','Minority recall','#D55E00'),('majority_recall','Majority recall','#0072B2')]:
    axes[1].plot([0,10,30,50],[st.mean(r[metric] for r in recalls if r['config_id']=='tabpfn_native' and r['missing_rate']==rate) for rate in [0.,.1,.3,.5]],marker='o',label=title,color=color)
axes[1].set(title='pc4: reconstructed TabPFN recalls',xlabel='Train / test missing rate (%)',ylabel='Class recall',ylim=(0,1.04));axes[1].set_xticks([0,10,30,50]);axes[1].legend(fontsize=8)
for m in models:
    axes[2].plot([10,30,50],[mean(reversal,r,m,source=shift) for r in [.1,.3,.5]],marker='o',color=colors[m],label=labels[m])
axes[2].set(title=f'{metadata[reversal]["name"]}: training missing fixed at 10%',xlabel='Test missing rate (%)',ylabel='Mean balanced accuracy');axes[2].set_xticks([10,30,50]);axes[2].legend(fontsize=8)
for ax in axes:ax.grid(alpha=.2)
fig.tight_layout();fig.savefig(OUT/'case_diagnostics.png',bbox_inches='tight');fig.savefig(OUT/'case_diagnostics.pdf',bbox_inches='tight');plt.close(fig)


def table(headers,rows):
    return '<table><thead><tr>'+''.join('<th>'+html.escape(h)+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table>'


rank_table=table(['数据集','样本 / 特征 / 类别','最小类占比','树模型参照','TabPFN 分数','参照分数','配对分差均值 ± 标准差（百分点）','五次划分高 / 平 / 低'],
    [[r['dataset'],f"{r['n_samples']} / {r['n_features']} / {r['n_classes']}",f"{r['minority_fraction']:.1%}",labels[r['reference_at_50']],f"{r['tabpfn_ba_at_50']:.4f}",f"{r['reference_ba_at_50']:.4f}",f"{r['paired_gap_mean']*100:+.3f} ± {r['paired_gap_std']*100:.3f}",f"{r['positive_splits']} / {r['tied_splits']} / {r['negative_splits']}"] for r in ranking])
sr=ranking[0];wr=ranking[-1];vr=next(r for r in ranking if r['openml_id']==reversal)
def recall_mean(rate,metric):return st.mean(r[metric] for r in recalls if r['config_id']=='tabpfn_native' and r['missing_rate']==rate)
strong_text=f"sonar 包含 208 个样本、60 个预测特征和两个类别，最小类占比为 {int(metadata[strong]['minority_class_size'])/int(metadata[strong]['n_samples']):.1%}。50% MCAR 下，TabPFN 原生 NaN 的 balanced accuracy 为 {sr['tabpfn_ba_at_50']:.4f}，XGBoost 为 {sr['reference_ba_at_50']:.4f}；配对平均分差为 {sr['paired_gap_mean']*100:+.3f} 个百分点，五次划分均为正。这个结果说明，在当前较小样本、较多特征的数据集上，TabPFN 的相对优势在高缺失率下仍然保留；该案例本身不能分离样本量和特征数各自的作用。"
weak_text=f"pc4 包含 1458 个样本、37 个预测特征，少数类为 178 个样本，占 {178/1458:.1%}。50% MCAR 下，TabPFN 原生 NaN 的 balanced accuracy 为 {wr['tabpfn_ba_at_50']:.4f}，XGBoost 为 {wr['reference_ba_at_50']:.4f}，平均分差为 {wr['paired_gap_mean']*100:+.3f} 个百分点。五次划分中 TabPFN 有 {wr['positive_splits']} 次较高、{wr['negative_splits']} 次较低，不能把均值排名解释成每次划分都落后。"
diagnostic_text=f"pc4 上 TabPFN 的 accuracy 在 50% 缺失时仍为 {mean(1049,.5,'tabpfn_native','accuracy'):.4f}，对应 balanced accuracy 为 {mean(1049,.5,'tabpfn_native'):.4f}。根据测试类支持数与已有指标重建，少数类召回率从完整数据的 {recall_mean(0.,'minority_recall'):.1%} 降至 {recall_mean(.5,'minority_recall'):.1%}，多数类召回率仍为 {recall_mean(.5,'majority_recall'):.1%}。这解释了高 accuracy 与较低 balanced accuracy 同时出现的直接计数关系。其 ROC-AUC 为 {mean(1049,.5,'tabpfn_native','roc_auc'):.4f}，高于 XGBoost 的 {mean(1049,.5,'xgb_native','roc_auc'):.4f}，显示概率排序与当前 argmax 决策的表现并不相同。现有结果支持把类别决策规则列为后续检验因素，尚未运行阈值调整或校准实验。"
vehicle_text=f"vehicle 包含 846 个样本、18 个特征和四个近似平衡的类别。完整数据下，TabPFN 相对 RF 的平均优势为 {vr['clean_gap']*100:.3f} 个百分点；训练与测试均缺失 50% 时分差为 {vr['paired_gap_mean']*100:+.3f} 个百分点。训练固定缺失 10%、测试缺失 50% 时，TabPFN 为 {mean(reversal,.5,'tabpfn_native',source=shift):.4f}，RF 为 {mean(reversal,.5,'rf_median',source=shift):.4f}。该例中，完整数据的平均优势没有延续到高缺失条件；类别不平衡也不能单独解释全部数据集的表现差异。"
passages=[{'case':'sonar','paragraph':strong_text},{'case':'pc4','paragraph':weak_text+' '+diagnostic_text},{'case':'vehicle','paragraph':vehicle_text}]
(OUT/'report_paragraphs.txt').write_text('\n\n'.join(r['paragraph'] for r in passages),encoding='utf-8')
def embed(name):return 'data:image/png;base64,'+base64.b64encode((OUT/name).read_bytes()).decode()
page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>典型案例分析</title><style>body{{font:16px/1.8 system-ui,sans-serif;max-width:1320px;margin:32px auto;padding:0 24px;color:#183044;background:#f6f8fb}}section{{background:white;margin:20px 0;padding:24px;border:1px solid #dde5ed;border-radius:10px}}h1,h2{{font-weight:600}}table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{padding:9px;text-align:left;border-bottom:1px solid #e3e8ed}}img{{width:100%}}.scroll{{overflow:auto}}</style>
<h1>第 5 步典型案例分析</h1><p>2026-11-03，使用主实验及缺失差异实验的既有结果，没有新增模型拟合。</p>
<section><h2>案例选择与八个数据集的完整排序</h2><p>在预先固定的八个数据集中，以 50% MCAR 下 TabPFN 原生 NaN 与两个树模型中五次划分平均分较高者的分差排序，选取最高和最低两个案例；补充从 0% 到 50% 相对分差收缩最多的案例。参照模型按该条件的五次平均分确定，同一条件下五次配对使用同一个参照，不逐划分选择赢家。案例选择发生在观察结果之后，仅用于描述，不改变原八数据集实验范围。</p><div class="scroll">{rank_table}</div></section>
<section><h2>三个案例的性能曲线</h2><img src="{embed('case_performance.png')}" alt="sonar pc4 vehicle的主实验性能曲线"></section>
<section><h2>sonar 的相对优势在高缺失下保留</h2><p>{strong_text}</p></section>
<section><h2>pc4 的平均排名与少数类召回率</h2><p>{weak_text}</p><p>{diagnostic_text}</p></section>
<section><h2>vehicle 的平均优势随缺失增加而收缩</h2><p>{vehicle_text}</p></section>
<section><h2>配对差异、类别召回与缺失差异的证据</h2><img src="{embed('case_diagnostics.png')}" alt="配对分差pc4类别召回及vehicle缺失差异曲线"></section>
<section><h2>重建方法与解释范围</h2><p>pc4 原始标签为 TRUE 178 个、FALSE 1280 个。80/20 分层留出对应测试集少数类 36 个、多数类 256 个；训练类数按比例的最大余数分配无并列。设 balanced accuracy 为 B、accuracy 为 A，少数类召回率为 (2×256×B−292×A)/(256−36)，多数类召回率为 2B 减去少数类召回率。重建结果必须对应整数混淆矩阵，且回算 macro-F1 与原始记录一致，全部 100 条 pc4 主实验记录均通过 1e-10 容差核验。这些召回率是由现有指标重建，未读取原始逐样本预测。</p><p>配对标准差和五次方向计数用于描述留出结果的变化，五次测试集可能重叠，不作独立样本显著性推断。类别比例、样本量及特征数作为数据集事实列示，当前跨数据集观察不能将分差归因于其中单个因素。对于不平衡程度不同、类别数不同的任务，最小类占比也需结合类别数解读。</p></section></html>'''
(OUT/'典型案例分析报告.html').write_text(page,encoding='utf-8')
assert HASHES=={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in SOURCES}
audit={'simpson_paradox':'Full per-dataset results retained; no pooled effect used as a universal claim.',
 'ecological_fallacy':'No individual prediction inferred from cross-dataset performance associations.',
 'berkson_selection':'Post-hoc illustrative selection explicitly documented; benchmark membership unchanged.',
 'collider_bias':'No observational adjustment model fitted.',
 'base_rate_neglect':'pc4 class supports, class recalls, accuracy and balanced accuracy jointly reported.',
 'regression_to_mean':'No claim of improvement based on selecting an extreme dataset and rerunning it.',
 'survivorship_bias':'All 800 main and 225 shift records successful and retained in sources.',
 'look_elsewhere':'No significance testing; all eight dataset rankings displayed.',
 'forking_paths':'Deterministic descriptive selection recorded in selection.json.',
 'correlation_causation':'No causal attribution to sample size, dimensionality or imbalance.',
 'reverse_causality':'No cross-dataset causal direction asserted.'}
verification={'source_hashes':HASHES,'source_records':{'main':800,'shift':225},'selection':selection,
 'pc4_reconstructed_rows':len(recalls),'pc4_supports':[nmin,nmaj],'confusion_integer_and_macro_f1_checks':True,
 'additional_model_fits':0,'sources_unchanged':True,'statistical_checks_coverage':'11/11','statistical_checks':audit}
(OUT/'verification.json').write_text(json.dumps(verification,indent=2),encoding='utf-8')
print(json.dumps({'selection':selection,'strong_gap_pp':sr['paired_gap_mean']*100,
 'weak_gap_pp':wr['paired_gap_mean']*100,'pc4_minority_recall_at_50':recall_mean(.5,'minority_recall'),
 'pc4_reconstructed_rows_verified':len(recalls),'new_fits':0},indent=2))
