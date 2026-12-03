"""Build a reproducible poster handoff with figures, source tables and exact tests."""
from pathlib import Path
import json, html, hashlib, shutil, csv
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import pymupdf
from analyze_significance import exact_signed_rank, holm

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'poster';FIG=OUT/'figures';TABLE=OUT/'tables';EQ=OUT/'equations';PREVIEW=OUT/'preview'
for folder in (OUT,FIG,TABLE,EQ,PREVIEW):folder.mkdir(exist_ok=True)
RES=ROOT/'results'
ext=pd.read_csv(RES/'external_validation_20261120/summary.csv')
extpairs=pd.read_csv(RES/'external_validation_20261120/paired_differences.csv')
dev=pd.read_csv(RES/'local_stability_20261120/summary.csv').rename(columns={'dataset':'openml_id'})
devpairs=pd.read_csv(RES/'local_stability_20261120/paired_differences.csv').rename(columns={'dataset':'openml_id'})
baseline=pd.read_csv(RES/'extensions/catboost_summary_overall.csv')
pilot=pd.read_csv(RES/'local_pilot_20261120/results.csv')
oldtests=pd.read_csv(RES/'significance/tests.csv')
for relative in ('external_validation_20261120','local_stability_20261120','local_pilot_20261120'):
    assert json.loads((RES/relative/'verification.json').read_text())['status']=='passed'

tests=[]
for rate in (.1,.5):
    for method,reference in [('threshold_tuned','native'),('context_ensemble','native'),('context_ensemble','native_12_estimators')]:
        selected=ext[(ext.train_missing_rate==rate)&(ext.method==method)&(ext.reference==reference)]
        p,w,r,n=exact_signed_rank(selected.delta_mean_pp.tolist())
        tests.append({'train_missing_rate':rate,'test_missing_rate':.5,'method':method,'reference':reference,
                      'n_datasets':len(selected),'n_nonzero':n,'mean_delta_pp':selected.delta_mean_pp.mean(),
                      'W':w,'rank_biserial':r,'p_exact':p})
for row,p in zip(tests,holm([r['p_exact'] for r in tests])):row['p_holm6']=p
newtests=pd.DataFrame(tests)
# Independent subset-sum check of the new exact p-values.
for t in tests:
    selected=ext[(ext.train_missing_rate==t['train_missing_rate'])&(ext.method==t['method'])&(ext.reference==t['reference'])]
    ds=[round(v,12) for v in selected.delta_mean_pp if round(v,12)!=0]
    ranks=[2*sum(abs(e)<abs(d) for e in ds)+sum(abs(e)==abs(d) for e in ds)+1 for d in ds]
    dist={0:1}
    for rank in ranks:
        updated=dict(dist)
        for s,c in dist.items():updated[s+rank]=updated.get(s+rank,0)+c
        dist=updated
    total=sum(ranks);obs=sum(r for r,d in zip(ranks,ds) if d>0)
    p=sum(c for s,c in dist.items() if abs(2*s-total)>=abs(2*obs-total))/2**len(ds)
    assert p==t['p_exact']
assert newtests.p_holm6.eq(1).all()
newtests.to_csv(TABLE/'external_significance.csv',index=False,encoding='utf-8-sig')
oldtests.to_csv(TABLE/'benchmark_significance_30_tests.csv',index=False,encoding='utf-8-sig')
ext.to_csv(TABLE/'external_effects.csv',index=False,encoding='utf-8-sig')
extpairs.to_csv(TABLE/'external_paired_differences.csv',index=False,encoding='utf-8-sig')
dev.to_csv(TABLE/'development_effects.csv',index=False,encoding='utf-8-sig')
baseline.to_csv(TABLE/'benchmark_overall.csv',index=False,encoding='utf-8-sig')
pilot.to_csv(TABLE/'preprocessing_pilot_all_methods.csv',index=False,encoding='utf-8-sig')

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                     'pdf.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'})
BLUE='#215e91';ORANGE='#ce6c32';GREY='#687886';GREEN='#388477'
def save(fig,name):
    fig.savefig(FIG/f'{name}.png',dpi=300,bbox_inches='tight')
    fig.savefig(FIG/f'{name}.pdf',bbox_inches='tight')
    plt.close(fig)

# Fig 1, a schematic: values are illustrative, not experimental measurements.
fig,axes=plt.subplots(1,2,figsize=(11,3.3))
for ax,title,values in zip(axes,['Training context: labeled examples','Query: predict the unknown label'],
                         [[['50','8.2','1'],['33','NaN','0'],['61','9.1','1']], [['47','NaN','?']]]):
    ax.axis('off');ax.set_title(title,pad=12)
    tb=ax.table(cellText=values,colLabels=['Age','Glucose','Label'],loc='center',cellLoc='center',colWidths=[.26,.30,.25])
    tb.auto_set_font_size(False);tb.set_fontsize(14);tb.scale(1,2.2)
    for (r,c),cell in tb.get_celld().items():
        cell.set_edgecolor('#d4dee6')
        if r==0:cell.set_facecolor('#e8eff5')
        if cell.get_text().get_text()=='NaN':cell.set_facecolor('#f9e4d6')
        if cell.get_text().get_text()=='?':cell.set_facecolor('#dcefe9')
fig.text(.5,.02,'Missing features are inputs. The prediction target is the class label.',ha='center',fontsize=12)
fig.tight_layout(rect=(0,.08,1,1));save(fig,'01_problem_intuition')

fig,ax=plt.subplots(figsize=(8.3,4.3))
for model,label,color in [('tabpfn_native','TabPFN',BLUE),('xgb_native','XGBoost',ORANGE),('rf_median','RF + median',GREEN),('catboost_native','CatBoost',GREY)]:
    s=baseline[baseline.config_id==model].sort_values('missing_rate')
    ax.plot(100*s.missing_rate,100*s.balanced_accuracy_mean,marker='o',label=label,color=color,lw=2)
ax.set(xlabel='MCAR missing rate (%)',ylabel='Balanced accuracy (%)',xticks=[0,10,30,50],ylim=(68,93))
ax.grid(axis='y',alpha=.2);ax.legend(frameon=False,ncol=2);fig.tight_layout();save(fig,'02_benchmark')

short={1049:'pc4 [development]',54:'vehicle [development]',1464:'blood-transfusion',1467:'climate-crashes',1462:'banknote',60:'waveform-5000'}
def effects_plot(method,ids,name,control=False):
    fig,axes=plt.subplots(1,2,figsize=(12,5.2),sharex=True,sharey=True)
    for ax,rate in zip(axes,(.5,.1)):
        ax.axvline(0,color=GREY,lw=1);ax.grid(axis='x',alpha=.17)
        for j,dataset in enumerate(ids):
            source=dev if dataset in (1049,54) else ext
            raw=devpairs if dataset in (1049,54) else extpairs
            for ref,offset,color in ([('native',-.12,BLUE),('native_12_estimators',.12,ORANGE)] if control else [('native',0,BLUE)]):
                s=source[(source.openml_id==dataset)&(source.train_missing_rate==rate)&(source.method==method)&(source.reference==ref)].iloc[0]
                if ref=='native':
                    vals=raw[(raw.openml_id==dataset)&(raw.train_missing_rate==rate)&(raw.method==method)&(raw.reference==ref)].sort_values('split_seed').delta_pp.to_numpy()
                    ax.scatter(vals,j+offset+np.linspace(-.045,.045,5),s=24,color=color,alpha=.35,zorder=2)
                ax.errorbar(s.delta_mean_pp,j+offset,xerr=s.delta_std_pp,fmt='D',ms=6,color=color,ecolor=color,capsize=3,zorder=3,
                            label=('vs native 4 estimators' if ref=='native' else 'vs native 12 estimators') if j==0 else None)
                if ref=='native':ax.annotate(f'{s.delta_mean_pp:+.2f}',(s.delta_mean_pp,j+offset),xytext=(5,9),textcoords='offset points',fontsize=9)
        ax.set_title(f'Train {int(rate*100)}% / test 50% missing')
        ax.set_yticks(range(len(ids)),[short[d] for d in ids]);ax.set_xlabel('Paired BA gain (percentage points)')
        ax.invert_yaxis() if not ax.yaxis_inverted() else None
    if control:
        fig.legend(*axes[0].get_legend_handles_labels(),frameon=False,loc='lower center',ncol=2,fontsize=9,bbox_to_anchor=(.58,-.01))
    fig.tight_layout(rect=(0,.055 if control else 0,1,1));save(fig,name)
effects_plot('threshold_tuned',[1464,1467,1462,1049],'03_threshold_effects')
effects_plot('context_ensemble',[1464,1467,1462,60,54],'04_context_effects',True)

trade=[]
fig,axes=plt.subplots(1,3,figsize=(12,4.2),sharey=True)
for ax,dataset in zip(axes,(1049,1464,1467)):
    raw=devpairs if dataset==1049 else extpairs
    rows=raw[(raw.openml_id==dataset)&(raw.train_missing_rate==.5)&(raw.method=='threshold_tuned')]
    minority=1 if dataset in (1049,1464) else 0
    before=np.mean([json.loads(v) for v in rows.reference_recalls],axis=0)*100
    after=np.mean([json.loads(v) for v in rows.method_recalls],axis=0)*100
    positions=np.arange(2)
    ax.bar(positions-.18,before[[minority,1-minority]],.36,color=BLUE,label='Default decision')
    ax.bar(positions+.18,after[[minority,1-minority]],.36,color=ORANGE,label='Validation-tuned threshold')
    ax.set_xticks(positions,['Minority','Majority']);ax.set_title(short[dataset]);ax.set_ylim(0,108)
    for x,v in zip(positions-.18,before[[minority,1-minority]]):ax.text(x,v+2,f'{v:.1f}',ha='center',fontsize=9)
    for x,v in zip(positions+.18,after[[minority,1-minority]]):ax.text(x,v+2,f'{v:.1f}',ha='center',fontsize=9)
    acc=(rows.reference_accuracy.mean(),rows.method_accuracy.mean())
    ax.set_xlabel(f'Accuracy: {acc[0]:.1f}% to {acc[1]:.1f}%',labelpad=12,fontsize=10)
    trade.append({'openml_id':dataset,'minority_before':before[minority],'minority_after':after[minority],
                  'majority_before':before[1-minority],'majority_after':after[1-minority],'accuracy_before':acc[0],'accuracy_after':acc[1]})
axes[0].set_ylabel('Recall (%)');fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False,bbox_to_anchor=(.5,1.05))
fig.tight_layout();save(fig,'05_threshold_tradeoff');pd.DataFrame(trade).to_csv(TABLE/'threshold_tradeoff.csv',index=False)

fig,ax=plt.subplots(figsize=(9,4))
pr=[]
for (dataset,rate),g in pilot.groupby(['openml_id','train_missing_rate']):
    native=g[g.method=='native'].iloc[0].balanced_accuracy
    selected=g[g.method=='selected_preprocessing'].iloc[0]
    pr.append({'dataset':dataset,'train_missing_rate':rate,'delta_pp':100*(selected.balanced_accuracy-native),'selected':selected.selected_preprocessing})
pr=pd.DataFrame(pr)
labels=[f"{short.get(int(r.dataset),'wdbc').replace(' [development]','')}  {int(r.train_missing_rate*100)}% / 50%" for r in pr.itertuples()]
ax.axvline(0,color=GREY,lw=1);ax.scatter(pr.delta_pp,range(len(pr)),s=65,color=GREEN)
ax.set_yticks(range(len(pr)),labels);ax.invert_yaxis();ax.set_xlabel('BA gain of validation-selected preprocessing (pp)')
for j,v in enumerate(pr.delta_pp):ax.annotate(f'{v:+.2f}',(v,j),xytext=(7,4),textcoords='offset points')
ax.set_xlim(-5,1.4);fig.tight_layout();save(fig,'06_preprocessing_selection');pr.to_csv(TABLE/'preprocessing_selection.csv',index=False)

fig,ax=plt.subplots(figsize=(12,5));ax.set(xlim=(0,12),ylim=(0,5));ax.axis('off')
def box(x,y,w,text,color='#e8eff5'):
    ax.add_patch(FancyBboxPatch((x,y),w,.65,boxstyle='round,pad=.06',facecolor=color,edgecolor='#b9cbd9'))
    ax.text(x+w/2,y+.325,text,ha='center',va='center',fontsize=11)
def arrow(x1,y1,x2,y2):ax.annotate('',xy=(x2,y2),xytext=(x1,y1),arrowprops={'arrowstyle':'->','color':GREY,'lw':1.5})
for y,label in [(4,'Baseline'),(2.8,'Threshold'),(1.6,'Context ensemble'),(.4,'Preprocessing selection')]:
    ax.text(0,y+.325,label,va='center',fontsize=11,color=BLUE)
box(2.1,4,2.0,'Training context + query');box(5,4,1.9,'Frozen TabPFN');box(8,4,2.1,'Class probabilities');arrow(4.2,4.325,4.9,4.325);arrow(7,4.325,7.9,4.325)
box(2.1,2.8,2.0,'Same input');box(5,2.8,1.9,'Same probabilities');box(8,2.8,2.1,'Validation-chosen cutoff','#fae8dc');arrow(4.2,3.125,4.9,3.125);arrow(7,3.125,7.9,3.125)
box(2.1,1.6,2.0,'Original / +25% / +50%');box(5,1.6,1.9,'Three TabPFN calls');box(8,1.6,2.1,'Average probabilities','#fae8dc');arrow(4.2,1.925,4.9,1.925);arrow(7,1.925,7.9,1.925)
box(2.1,.4,2.0,'Three input treatments');box(5,.4,1.9,'Validation selection');box(8,.4,2.1,'Refit selected pipeline','#e0eee9');arrow(4.2,.725,4.9,.725);arrow(7,.725,7.9,.725)
fig.text(.5,.015,'Independent alternatives; their combination has not been evaluated.',ha='center',fontsize=11)
fig.tight_layout();save(fig,'07_method_branches')

formulas={
 'tabpfn':r'p_c=q_\theta(y_*=c\mid x_*,D_{\mathrm{train}}),\quad \hat y_*=\arg\max_c p_c',
 'balanced_accuracy':r'\mathrm{BA}=\frac{1}{K}\sum_{k=1}^{K}\frac{\mathrm{TP}_k}{\mathrm{TP}_k+\mathrm{FN}_k}',
 'threshold':r't^*=\arg\max_{t\in\mathcal{T}}\mathrm{BA}_{\mathrm{val}}(t),\quad \hat y_*=\mathbf{1}[p_1\geq t^*]',
 'context':r'\bar p_c=\frac{1}{3}\sum_{b=0}^{2}q_\theta(y_*=c\mid x_*,D_{\mathrm{train}}^{(b)})',
 'preprocessing':r'a^*=\arg\max_{a\in\mathcal{A}}\mathrm{BA}_{\mathrm{val}}(a)'}
for name,formula in formulas.items():
    fig=plt.figure(figsize=(10,.75));fig.text(.02,.5,'$'+formula+'$',fontsize=22,va='center',color=BLUE)
    for suffix in ('png','svg'):fig.savefig(EQ/f'{name}.{suffix}',dpi=300,bbox_inches='tight',transparent=True,pad_inches=.05)
    plt.close(fig)
(EQ/'equations.tex').write_text('\n\n'.join(f'% {name}\n\\[{formula}\\]' for name,formula in formulas.items()),encoding='utf-8')

def table(frame,columns=None):
    frame=frame[columns] if columns else frame
    return '<table><tr>'+''.join(f'<th>{html.escape(str(c))}</th>' for c in frame.columns)+'</tr>'+''.join('<tr>'+''.join(f'<td>{html.escape(str(v))}</td>' for v in row)+'</tr>' for row in frame.itertuples(index=False,name=None))+'</table>'
def image(name):return f'<img src="{name}">'
def eq(name):return image(f'equations/{name}.png').replace('<img ','<img style="width:90%" ')
def para(t):return '<p>'+t+'</p>'
def copy(t):return '<div class="copy"><span class="tag">英文海报文案</span><p>'+html.escape(t)+'</p></div>'
pages=[]
def page(title,body):pages.append((title,body))

page('海报内容包与交接说明',
para('本包按目前已完成、核验的实验组织海报。组员可直接使用英文文案、公式和图表；中文说明负责解释逻辑、适用条件与数据来源。无需参考聊天记录。更新日期为 2026-11-21。')+
'<h2>建议海报标题</h2>'+copy('Adapting TabPFN to Missing Data and Class Imbalance')+
'<h2>整张海报的核心发现</h2>'+copy('Validation-tuned decision thresholds improve balanced accuracy on imbalanced datasets, while context ensembles provide smaller, condition-dependent gains under train-test missingness mismatch.')+
para('工作归属要明确：TabPFN 是基础模型；我们的贡献是缺失条件下的配对评估、三种轻量适应策略的比较，以及固定方法的新数据集验证。阈值调优和概率集成本身是已有技术，本项目将它们用于具体失效场景并验证效果，不宣称提出新的基础模型。')+
'<h2>三列排版与内容负责人</h2>'+table(pd.DataFrame([['左列','问题直觉、TabPFN、benchmark诊断','讲解问题和公式，核对术语'],['中列','三种独立适应方法、公平实验设计','制作流程图，确认无测试集调参'],['右列','阈值与上下文结果、外部验证','制作效果图，核对增益及对照'],['底部','统计说明、结论、参考文献','确认p值口径、作者姓名和课程信息']],columns=['位置','内容','负责事项']))+
para('建议正文总量约 650–850 个英文词，主结果图占最大面积。按课程实际尺寸调整，不把本说明书的所有细节搬上成品海报。作者姓名、学号、单位、课程、海报尺寸与logo需要组员补齐。')+
'<h2>文件如何使用</h2>'+para('figures/ 含7组300 dpi PNG及矢量PDF；equations/ 含5条公式PNG、SVG及LaTeX源码；tables/ 含所有作图数据与显著性结果。poster_content.md 为可编辑正文。文件名中的编号对应后文图号，CSV数值使用未四舍五入数据。'))

page('问题直觉与 TabPFN 基础方法',
'<h2>海报左上角应先回答什么问题</h2>'+copy('Missing values remove predictive information. Class imbalance can hide poor minority-class recall behind high accuracy. When deployment data have more missing values than training data, the prediction conditions also change. We ask whether lightweight adaptation can improve TabPFN under these conditions.')+
image('figures/01_problem_intuition.png')+
para('图1是概念示意，不是实验数据。NaN 表示输入特征缺失，问号表示待预测标签。0%缺失时也不向模型提供测试标签。本项目评价类别预测，未评价恢复缺失单元格的准确性。')+
'<h2>核心思想与公式</h2>'+eq('tabpfn')+
para('D<sub>train</sub>={(x<sub>i</sub>,y<sub>i</sub>)} 是当前训练集；x<sub>*</sub> 是查询样本；y<sub>*</sub> 是其真实类别；c 是候选类别；p<sub>c</sub> 是预测概率；ŷ<sub>*</sub> 是最终预测；q<sub>θ</sub> 是预训练预测器，θ 为参数。')+
copy('TabPFN is pretrained on synthetic datasets to learn a prediction algorithm. At inference, its pretrained parameters remain fixed and labeled training examples are supplied as context. The model uses the observed features and this context to predict class probabilities, including when inputs contain NaNs.')+
para('图注可写：Training examples act as context; query labels remain hidden. [1]。基础模型部分控制在80–100个英文词，预训练/上下文两阶段要讲清楚，不展开未在本项目研究的网络细节。'))

page('Benchmark 诊断与改进动机',
copy('Across eight datasets at 50% MCAR missingness, native TabPFN achieved 79.04% mean balanced accuracy, compared with 76.80% for XGBoost, 76.36% for RF with median imputation, and 72.38% for CatBoost. We then examined where this average advantage did not translate into reliable class decisions or robustness to missingness mismatch.')+
image('figures/02_benchmark.png').replace('<img ','<img style="width:90%" ')+
para('图2图注：Dataset-equal mean balanced accuracy across eight datasets and five repeated splits. Training and test sets share the same target MCAR missing rate. RF uses median imputation; the other models retain native NaNs. No uncertainty bars are shown. CatBoost is fixed at 100 iterations and depth 6; all models use the project’s fixed settings.')+
table(pd.DataFrame([['pc4：50%缺失时accuracy 88.29%，BA 57.04%，ROC-AUC 0.8588','决策规则与BA目标不匹配','阈值调整'],['训练10%/测试50%的表现受损','上下文与查询可见信息条件不匹配','上下文集成'],['外部插补收益随数据和条件变化','最合适的输入处理依赖任务','验证集预处理选择']],columns=['已观察证据','方法设计的解释','对应策略']))+
para('诊断数值来自原八数据集结果汇总。解释列是设计动机，其中上下文机制是待检验解释。不得写成“已证明样本量/类别比例导致失败”或“TabPFN在所有数据上更脆弱”。'))

page('三种独立适应方法',
para('三条分支分别评估，未验证将它们依次叠加。所有模型参数保持冻结；验证集来自外层训练集，外层测试标签不用于任何选择。')+
'<h2>A 阈值调整</h2>'+eq('threshold')+
copy('For binary tasks, select a decision threshold on an internal validation set to maximize balanced accuracy, then apply it to probabilities from a model refitted on the full outer training set.')+
para('T={0.05,0.06,…,0.95}，BA<sub>val</sub>为验证评分；平局选最接近0.5、再选较小阈值。1[·]为指示函数，类别1未必是少数类。概率与ROC-AUC保持不变。')+
'<h2>B 缺失上下文集成</h2>'+eq('context')+
copy('Average predictions from the original context and two additionally masked contexts. The extra masking probabilities are 25% and 50%; labels, row counts, model parameters, and query features are unchanged.')+
para('b=0为原上下文，b=1、2为两个遮蔽版本；原有NaN保留。每路4 estimators，共3路，另设原生12 estimators对照。额外遮蔽概率作用于已有观测位置，并非最终总缺失率。[4为缺失变化的理论背景，当前方案由本项目设计验证。]')+
'<h2>C 验证集预处理选择</h2>'+eq('preprocessing')+
copy('Select native NaNs, median imputation, or median imputation with missingness indicators using internal validation performance. Refit the selected pipeline on the full outer training set.')+
para('A为三种候选集合。插补器只在相应拟合子集上训练，指示器覆盖全部原始特征。三条独立流程见图7。[2,3]'))

page('实验设计与数据分工',
copy('We use paired stratified 80/20 train-test splits with seeds 11, 22, 33, 44, and 55. Methods share splits and missingness masks. Thresholds and preprocessing are selected within each outer training set. Fixed methods are then evaluated on four additional datasets not used during method development.')+
table(pd.DataFrame([['原始benchmark','8数据集，4档MCAR，5划分','比较TabPFN、树模型、预处理'],['开发诊断','pc4、vehicle及wdbc','定位问题，试验三种策略'],['重复稳定性','pc4与vehicle，5划分×2场景','检查阈值/集成的重复收益'],['外部验证','4个新数据集，5划分×2场景','方法固定后检验推广']],columns=['阶段','范围','承担的证据职责']))+
para('开发数据不是额外独立数据集，不将它们与新数据混合宣称外部验证。新数据指未参与本项目方法设计及先前评分，不保证未出现在TabPFN原论文基准中。')+
table(pd.DataFrame([['blood-transfusion',748,4,2,'23.8%'],['climate-crashes',540,18,2,'8.5%'],['banknote',1372,4,2,'44.5%'],['waveform-5000',5000,40,3,'约三类均衡']],columns=['新数据集','样本','特征','类别','少数类比例']))+
para('全部预测特征为数值、无显式原始缺失；climate排除study/run两列标识。划分后按MCAR遮蔽输入，标签不遮蔽。50%/50%指训练和测试均缺失50%；10%/50%指训练10%、测试50%。二者分开汇总。')+
para('内层使用外层训练集的75%拟合、25%验证，random_state=10000+split_seed；内层验证缺失率固定为50%。TabPFN 2.2.1、v2 checkpoint，4 estimators、low_memory、CUDA；各划分沿用原协议model_seed。主要指标为BA，补充macro-F1、accuracy、类别召回率和二分类ROC-AUC。')+
para('外部验证共40个场景、150条方法评分、190次模型调用；多分类不作二分类阈值调整。固定方法保持相同网格和遮蔽率；完整负收益保留。所有结果从保存概率独立复算。'))

page('主结果一 阈值调整的外部推广',
copy('Threshold tuning improved balanced accuracy in all five splits for both new imbalanced binary datasets under both missingness settings. At 50%/50%, gains were +8.57 percentage points on blood-transfusion and +22.73 on climate-crashes. Gains on the more balanced banknote dataset were small and inconsistent.')+
image('figures/03_threshold_effects.png')+
para('图3图注：Paired balanced-accuracy gains relative to native TabPFN. Small dots show five repeated splits; diamonds show means; error bars indicate sample SD of the five paired gains, not confidence intervals. pc4 is a development dataset; the other three datasets are held-out from project method design. No significance stars are used.')+
para('可用的大数字：blood +8.57 pp、climate +22.73 pp，均限定50%/50%场景；pc4 +20.91 pp为开发重复验证。对应10%/50%时，blood +7.22 pp、climate +21.92 pp、pc4 +20.20 pp。banknote两个场景分别为+0.47、−0.46 pp，要保留。')+
para('这部分回答“阈值收益能否推广”。它支持在本次新不平衡数据上的复现，不能写成“对所有二分类都提升”或“类别不平衡是唯一原因”。图5解释类别召回与accuracy的取舍。完整均值/标准差/胜负数见 tables/external_effects.csv。'))

page('主结果二 上下文集成的适用条件',
copy('Context ensembles were most useful under train-test missingness mismatch. At 10%/50%, gains were +1.29 pp on waveform-5000 (5/5 splits) and +1.68 pp on banknote (4/5), versus +4.80 pp on the development dataset vehicle. Matched 50%/50% missingness did not show consistent gains.')+
image('figures/04_context_effects.png')+
para('图4图注：Mean paired BA gain ± sample SD. Blue compares with native 4-estimator TabPFN; orange compares with native 12-estimator TabPFN. Light blue points show individual split gains versus the 4-estimator baseline. Vehicle is development data; all other datasets are new to project method design.')+
para('10%/50%下，waveform、banknote相对12-estimator对照分别高1.44、1.80 pp；vehicle高5.03 pp。blood相对4-estimator下降0.41 pp，climate持平。新四数据集等权平均相对4-estimator为+0.64 pp，对12-estimator为+0.82 pp。')+
para('50%/50%下，新四数据集等权平均相对4-estimator为−0.07 pp，vehicle为−1.24 pp。12-estimator是estimator数量预算对照，并非严格等时。结论应定位为部分缺失不匹配场景的条件性收益，不写成通用增强。所有遮蔽率固定，未按这些测试结果选择是否启用。'))

page('消融与类别决策的取舍',
'<h2>预处理选择保留为探索性消融</h2>'+copy('Validation-selected preprocessing did not produce stable improvements in the initial six development cases: three were unchanged and three decreased. We retain these results as an ablation rather than treating preprocessing selection as a validated universal improvement.')+
image('figures/06_preprocessing_selection.png')+
para('图6图注：Single-split development pilot across three datasets and two missingness settings. Dots indicate the test BA gain of the validation-selected treatment versus native TabPFN. No SD or significance test is shown. 此方法未做四个新数据集的外部验证，不能与主结果标成同级成熟度。')+
'<h2>阈值调整的收益与代价一起展示</h2>'+image('figures/05_threshold_tradeoff.png')+
para('图5图注：Five-split mean class recalls at 50%/50% missingness; labels below panels show accuracy before and after threshold tuning. pc4 is development data; blood and climate are new datasets. Minority class is identified separately per dataset. ROC-AUC is unchanged because probabilities are unchanged.')+
para('讲解用语：我们的目标是提高各类别召回率的平衡。blood少数类召回4.44%→70.00%，accuracy 76.00%→54.93%；climate少数类0%→66.67%，accuracy 91.67%→77.78%。应同时报告，不能说“所有指标均提高”。'))

base50=oldtests[(oldtests.family=='performance')&(oldtests.missing_rate==.5)].copy()
base_table=pd.DataFrame({'对照':base50.contrast.map({'xgb_native':'XGBoost','rf_median':'RF','catboost_native':'CatBoost'}),
                         '平均分差pp':base50.mean_delta.map(lambda v:f'{v:+.2f}'),'原始p':base50.p_exact.map(lambda v:f'{v:.4f}'),
                         'Holm全部30项':base50.p_holm_all30.map(lambda v:f'{v:.4f}')})
new_table=pd.DataFrame({'训练/测试':newtests.train_missing_rate.map(lambda v:f'{int(v*100)}%/50%'),
                       '比较':newtests.apply(lambda r:('阈值 vs 4' if r.method=='threshold_tuned' else '上下文 vs '+('4' if r.reference=='native' else '12')),axis=1),
                       '数据集/非零':newtests.apply(lambda r:f'{r.n_datasets}/{r.n_nonzero}',axis=1),
                       '原始p':newtests.p_exact.map(lambda v:f'{v:.4f}'),'Holm六项':newtests.p_holm6.map(lambda v:f'{v:.4f}')})
page('显著性结果与海报统计说明',
copy('Exact two-sided paired Wilcoxon tests use datasets as the analysis unit. Five repeated holdouts are averaged within each dataset. Holm correction is applied to all 30 benchmark comparisons and separately to six exploratory external-method comparisons. No comparison meets adjusted p < 0.05; effect sizes and split-level consistency are reported without significance stars.')+
'<h2>原benchmark的50%缺失性能比较</h2>'+table(base_table)+
para('八个数据集；上表是完整30项检验中的三行。海报统一采用全部30项Holm口径，不把组内12项校正值0.09375混入这一列。30项中最小校正p为0.234375。原始p显著不能替代校正结论。')+
'<h2>本内容包新增的外部方法检验</h2>'+table(new_table)+
para('六项为2种缺失场景×3种比较：阈值对4、上下文对4、上下文对12。阈值使用三个新二分类数据集；上下文使用四个新数据集。每数据集先汇总五个配对分差，再作精确符号秩检验。零差值剔除；并列绝对值用平均秩；穷举全部符号组合，另用子集和算法独立核验。新增统计补充属于事后探索性分析，未更改方法和数据。')+
para('五次重叠留出不是五个独立数据集；5/5提升表示重复稳定性，不等于p&lt;0.05。图中的SD不是置信区间。“未检出显著差异”也不等于证明等效。非参数检验依赖数据集独立及零假设下符号对称等条件，当前数据集数量少。')+
para('海报页脚短版可直接使用：Points denote repeated splits; error bars denote SD. Dataset-level exact Wilcoxon tests with Holm correction found no significant differences. Full p-values are provided in the accompanying results.'))

page('海报装配清单与讲解备忘',
'<h2>建议放到海报上的顺序</h2>'+para('标题与一句核心发现 → 图1问题 → TabPFN公式 → 图2整体基准与诊断 → 三种独立方法 → 实验设置 → 图3阈值外部结果 → 图4上下文条件性结果 → 图5类别取舍/图6小消融 → 统计短说明 → 结论及参考文献。版面不足时将图7作为制作参考，不一定放到成品；图6缩成小框，但保留其试跑性质。')+
'<h2>可直接粘贴的结论</h2>'+copy('Native missing-value support does not remove the need to align decisions with evaluation goals or to consider missingness mismatch. Threshold adaptation reproduced gains on two new imbalanced datasets. Context ensembles provided smaller gains on selected new datasets under mismatch. These results support targeted adaptation with validation rather than unconditional use of additional preprocessing.')+
'<h2>讲解时的简短回答</h2>'+table(pd.DataFrame([['你们训练了新的TabPFN吗？','没有，v2参数固定，改进输入上下文、预处理或概率到类别的决策。'],['先补齐再预测吗？','原生基线直接输入NaN；插补只属于候选预处理分支。'],['为什么accuracy下降还说有收益？','主指标是BA，少数类召回上升、多数类召回下降；图5展示取舍。'],['5/5胜是不是显著？','不是；划分重叠，统计单位是数据集，校正后的p未达0.05。'],['新数据集有多新？','未参与本项目方法设计和前期评分，不承诺未出现在原论文基准中。'],['上下文收益只是多跑模型吗？','与原生12 estimators另作比较；waveform和banknote在不匹配条件下仍有平均收益，二者非严格等时。']],columns=['问题','回答']))+
'<h2>参考文献</h2>'+para('[1] Hollmann et al. Accurate predictions on small data with a tabular foundation model. Nature, 2025. DOI 10.1038/s41586-024-08328-6.<br>[2] Le Morvan et al. What’s a good imputation to predict with missing values? NeurIPS, 2021. arXiv:2106.00311.<br>[3] Perez-Lebel et al. Benchmarking missing-values approaches for predictive models on health databases. GigaScience, 2022. DOI 10.1093/gigascience/giac013.<br>[4] Rockenschaub et al. Robust prediction under missingness shifts. 2024. arXiv:2406.16484.<br>[5] Demšar. Statistical Comparisons of Classifiers over Multiple Data Sets. JMLR 7, 2006.')+
para('发布前核对：姓名/课程/尺寸；图表单位与SD；开发/新数据标识；4与12 estimators对照；三方法独立而非叠加；p值采用统一校正口径；二维码只指向实际可访问的资源，不生成虚假链接。'))

# Editable HTML and Markdown, plus a rendered handoff PDF.
pages.insert(5,('术语与评价口径',
    '<h2>Balanced accuracy 的含义</h2>'+eq('balanced_accuracy')+
    para('K为类别数，TP<sub>k</sub>、FN<sub>k</sub>为第k类的真正例与假负例。BA是各类召回率的平均值；普通accuracy则是全体样本中预测正确的比例。类别不平衡时，这两个指标可能给出不同评价。')+
    '<h2>分数与增益如何计算</h2>'+para('原始CSV中的BA在0–1之间；图表分数乘100显示为百分数。配对增益百分点=100×(BA<sub>method</sub>−BA<sub>native</sub>)。每个数据集先计算五次配对增益，再报告其均值和样本标准差。跨数据集先求各数据集均值，再等权平均。不能用全部测试样本混在一起计算的分数替代这些汇总。')+
    '<h2>缺失与额外遮蔽的区别</h2>'+para('MCAR为独立随机遮蔽输入单元格。额外遮蔽25%已有观测值时，若原始训练缺失10%，期望总缺失率变为1−0.9×0.75=32.5%；额外遮蔽50%时为55%。若原始缺失50%，两路变为62.5%和75%。测试输入始终保持同一份50%缺失mask。')+
    '<h2>少数类与类别编号</h2>'+para('pc4、blood的少数类为编码1，climate的少数类为编码0。阈值公式统一作用于类别1的概率，BA调优对两类对称；不要把阈值小于0.5当作所有数据集的必需条件。climate的最佳验证阈值往往高于0.5。')+
    '<h2>稳定性与显著性</h2>'+para('五次配对增益的SD描述随机划分波动；5/5提高描述方向一致性。它们都不是显著性p值。精确Wilcoxon检验以数据集为单位，先在每个数据集内平均五次结果。SD误差线不能标作95%CI，p值也不能从图中肉眼推断。')+
    '<h2>建议放到海报的短注</h2>'+copy('BA denotes balanced accuracy. Gains are paired percentage-point differences. Error bars denote SD over five repeated splits; datasets are weighted equally.')))
css='''@font-face{font-family:CN;src:url(msyh.ttc)} @font-face{font-family:CN;src:url(msyhbd.ttc);font-weight:bold}
body{font-family:CN;font-size:10.5pt;line-height:1.5;color:#243749}h1{font-size:21pt;color:#173b58;margin:0 0 12pt}h2{font-size:12.5pt;color:#215e91;margin:11pt 0 5pt}p{margin:0 0 8pt}.copy{background:#eef4f8;padding:9pt;margin:7pt 0}.tag{font-size:8pt;color:#526d83}img{width:100%;margin:4pt 0 7pt}table{width:100%;border-collapse:collapse;font-size:8.5pt;margin:6pt 0}th,td{border-bottom:1px solid #d4dfe8;padding:5pt;text-align:left;vertical-align:top}th{background:#e8eff5;color:#173b58}.meta{font-size:8pt;color:#687886}'''
archive=pymupdf.Archive([str(OUT),r'C:\Windows\Fonts'])
for position,(title,body) in enumerate(pages):
    if title=='消融与类别决策的取舍':
        first,second=body.split('<h2>阈值调整的收益与代价一起展示</h2>')
        rows=[]
        for r in trade:
            rows.append([short[r['openml_id']],f"{r['minority_before']:.2f} → {r['minority_after']:.2f}",
                         f"{r['majority_before']:.2f} → {r['majority_after']:.2f}",f"{r['accuracy_before']:.2f} → {r['accuracy_after']:.2f}"])
        second+=table(pd.DataFrame(rows,columns=['数据集','少数类召回%','多数类召回%','Accuracy%']))
        second+=copy('Threshold adaptation targets balanced accuracy by changing the trade-off between class recalls. Improved minority recall can reduce majority recall and overall accuracy. The probability ranking and ROC-AUC remain unchanged.')
        pages[position:position+1]=[('探索性消融预处理选择',first),('阈值调整的类别取舍',second)]
        break
doc=pymupdf.open()
mdtext=['# 海报内容与组员交接包','\n所有完整排版与图表见同目录PDF；本文件保留可编辑文案和公式源码。']
for i,(title,body) in enumerate(pages):
    (OUT/f'section_{i+1:02d}.html').write_text('<h1>'+title+'</h1>'+body,encoding='utf-8')
    page_=doc.new_page(width=595.28,height=841.89)
    spare,scale=page_.insert_htmlbox(pymupdf.Rect(38,32,557,799),'<h1>'+title+'</h1>'+body,css=css,archive=archive,scale_low=1)
    assert spare>=0 and scale==1, (i+1,title,spare,scale)
    page_.draw_line((38,812),(557,812),color=(.8,.85,.89),width=.5)
    page_.insert_text((38,826),'TabPFN poster handoff | 2026-11-21',fontsize=8,color=(.35,.43,.5))
    page_.insert_text((522,826),f'{i+1:02d} / {len(pages)}',fontsize=8,color=(.35,.43,.5))
    # Export an editable, readable Markdown approximation with images and tables.
    converted=body
    import re
    def md_table(match):
        cells=[]
        for row in re.findall(r'<tr>(.*?)</tr>',match.group(0),flags=re.S):
            cells.append([html.unescape(re.sub('<[^>]+>','',cell)) for cell in re.findall(r'<t[hd]>(.*?)</t[hd]>',row,flags=re.S)])
        return '\n\n'+'\n'.join(['| '+' | '.join(cells[0])+' |','| '+' | '.join('---' for _ in cells[0])+' |']+['| '+' | '.join(row)+' |' for row in cells[1:]])+'\n\n'
    converted=re.sub(r'<table>.*?</table>',md_table,converted,flags=re.S)
    converted=re.sub(r'<img[^>]*src="([^"]+)"[^>]*>',lambda m:'\n\n![]('+m.group(1)+')\n\n',converted)
    converted=re.sub(r'<h2>(.*?)</h2>',r'\n\n### \1\n\n',converted)
    converted=converted.replace('<br>','\n').replace('</p>','\n\n').replace('</tr>','\n').replace('</td>',' | ').replace('</th>',' | ')
    converted=html.unescape(re.sub('<[^>]+>','',converted))
    mdtext.append('\n\n## '+str(i+1)+'. '+title+'\n\n'+converted)
doc.set_metadata({'title':'TabPFN 海报内容与组员交接包','subject':'文案、公式、图表、数据与统计结果'})
doc.subset_fonts()
pdf=OUT/'海报内容与组员交接说明.pdf';doc.save(pdf,garbage=4,deflate=True)
for i,p in enumerate(doc):p.get_pixmap(matrix=pymupdf.Matrix(1.3,1.3)).save(PREVIEW/f'page_{i+1:02d}.png')
(OUT/'poster_content.md').write_text('\n'.join(mdtext)+'\n\n## LaTeX公式源码\n\n'+(EQ/'equations.tex').read_text(),encoding='utf-8')
source_files=[RES/'external_validation_20261120/summary.csv',RES/'external_validation_20261120/paired_differences.csv',RES/'local_stability_20261120/summary.csv',RES/'significance/tests.csv',RES/'local_pilot_20261120/results.csv']
(OUT/'source_manifest.json').write_text(json.dumps({'source_sha256':{str(p.relative_to(ROOT)):digest for p in source_files for digest in [hashlib.sha256(p.read_bytes()).hexdigest()]},'new_tests':tests,'pdf_pages':len(doc),'figures':7,'formula_assets':5,'date':'2026-11-21'},ensure_ascii=False,indent=2),encoding='utf-8')
(OUT/'poster_copy_en.md').write_text('# Adapting TabPFN to Missing Data and Class Imbalance\n\n'+ '\n\n'.join('## '+title+'\n\n'+'\n\n'.join(html.unescape(re.sub('<[^>]+>','',p)) for p in __import__('re').findall(r'<div class="copy"><span class="tag">英文海报文案</span><p>(.*?)</p></div>',body,flags=__import__('re').S)) for title,body in pages if 'class="copy"' in body),encoding='utf-8')
print(json.dumps({'pdf':str(pdf),'pages':len(doc),'figures':7,'external_tests':tests},ensure_ascii=True,indent=2))
