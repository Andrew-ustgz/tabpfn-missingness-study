"""Independent probability-level checks and descriptive repeat-split summaries."""
import csv
import json
from collections import defaultdict
from statistics import mean, stdev
import numpy as np
from sklearn.metrics import balanced_accuracy_score, accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from run_local_stability import ROOT, OUT, digest


def main():
    import run_experiments as original
    environment=json.loads((OUT/'environment.json').read_text(encoding='utf-8'))
    paths=[ROOT/'run_local_stability.py',ROOT/'run_local_improvements.py',ROOT/'run_experiments.py',ROOT/'本机稳定性验证协议.md',ROOT/'configs/experiment.json']
    assert all(digest(p)==environment['source_hashes'][p.name] for p in paths)
    groups=defaultdict(list);details=[];case_count=0;row_count=0
    new_calls=0
    for folder in sorted(OUT.glob('*_seed*_train*_test50')):
        result=json.loads((folder/'result.json').read_text())
        assert result['status']=='success'
        rows={r['method']:r for r in result['rows']}
        base=rows['native'];dataset=base['openml_id'];index=base['split_index'];seed=base['split_seed'];rate=base['train_missing_rate']
        assert original.CONFIG['split']['seeds'][index]==seed
        train,test,ytrain,ytest,utrain,utest=original.split_data(dataset,index)
        for source,expected in result['reused_source_sha256'].items():
            assert digest(ROOT/source)==expected
        with np.load(folder/'predictions.npz') as saved:
            np.testing.assert_array_equal(saved['ytest'],ytest)
            for method,row in rows.items():
                p=saved[method];threshold=row['threshold']
                assert p.shape==(len(ytest),len(np.unique(ytrain)))
                assert np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1,atol=1e-5)
                pred=(p[:,1]>=threshold).astype(int) if threshold is not None else p.argmax(1)
                expected={'balanced_accuracy':balanced_accuracy_score(ytest,pred),'accuracy':accuracy_score(ytest,pred),
                          'macro_f1':f1_score(ytest,pred,average='macro',zero_division=0)}
                assert all(abs(row[k]-v)<1e-12 for k,v in expected.items())
                np.testing.assert_allclose(row['class_recalls'],recall_score(ytest,pred,average=None,zero_division=0))
                if dataset==1049:
                    assert abs(row['roc_auc']-roc_auc_score(ytest,p[:,1]))<1e-12
                row_count+=1
            if dataset==1049:
                selection=result['selection']
                fitting,validation=train_test_split(np.arange(len(ytrain)),test_size=.25,stratify=ytrain,random_state=10000+seed)
                np.testing.assert_array_equal(selection['inner_fitting_indices'],fitting)
                np.testing.assert_array_equal(selection['inner_validation_indices'],validation)
                assert not np.intersect1d(fitting,validation).size
                np.testing.assert_array_equal(saved['validation_labels'],ytrain[validation])
                vp=saved['validation_native']
                grid=[i/100 for i in range(5,96)]
                threshold=min(grid,key=lambda t:(-balanced_accuracy_score(ytrain[validation],vp[:,1]>=t),abs(t-.5),t))
                assert threshold==selection['threshold']==rows['threshold_tuned']['threshold']
                np.testing.assert_array_equal(saved['native'],saved['threshold_tuned'])
                comparisons=[('threshold_tuned','native')]
            else:
                member_folder=(ROOT/'results/local_pilot_20261120'/f'{dataset}_train{int(rate*100)}_test50') if index==0 else folder
                with np.load(member_folder/'test_extra25.npz') as low,np.load(member_folder/'test_extra50.npz') as high:
                    np.testing.assert_allclose(saved['context_ensemble'],(saved['native']+low['p']+high['p'])/3,rtol=0,atol=1e-12)
                comparisons=[('context_ensemble','native'),('context_ensemble','native_12_estimators')]
            for method,reference in comparisons:
                left,right=rows[method],rows[reference]
                difference=100*(left['balanced_accuracy']-right['balanced_accuracy'])
                item={'dataset':dataset,'split_seed':seed,'train_missing_rate':rate,'test_missing_rate':.5,
                      'method':method,'reference':reference,'reference_ba':100*right['balanced_accuracy'],
                      'method_ba':100*left['balanced_accuracy'],'delta_pp':difference,'threshold':left['threshold'],
                      'reference_recalls':right['class_recalls'],'method_recalls':left['class_recalls'],
                      'reference_accuracy':100*right['accuracy'],'method_accuracy':100*left['accuracy']}
                groups[dataset,rate,method,reference].append(item);details.append(item)
        new_calls+=len(result['calls']);case_count+=1
    assert case_count==20 and row_count==50 and new_calls==48
    summaries=[]
    for key,items in sorted(groups.items()):
        assert sorted(item['split_seed'] for item in items)==[11,22,33,44,55]
        d,r,m,ref=key;values=[i['delta_pp'] for i in items]
        summaries.append({'dataset':d,'train_missing_rate':r,'test_missing_rate':.5,'method':m,'reference':ref,
                          'n_splits':5,'reference_ba_mean':mean(i['reference_ba'] for i in items),
                          'method_ba_mean':mean(i['method_ba'] for i in items),'delta_mean_pp':mean(values),
                          'delta_std_pp':stdev(values),'delta_min_pp':min(values),'delta_max_pp':max(values),
                          'positive':sum(v>1e-10 for v in values),'tied':sum(abs(v)<=1e-10 for v in values),
                          'negative':sum(v < -1e-10 for v in values)})
    for name,rows in [('summary.csv',summaries),('paired_differences.csv',details)]:
        with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    names={1049:'pc4',54:'vehicle'}
    lines=['# pc4 与 vehicle 的五次随机划分稳定性结果','','每个数据集采用 seed=11、22、33、44、55 的五次分层重复留出；seed=11 复用首轮概率，另外四次是新增实验。模型参数、遮蔽强度和阈值选择规则在新增评分前固定。',
           '', '## 五次划分的平均效果','','| 数据集 | 训练/测试缺失 | 方法 | 对照 | 对照平均 BA | 方法平均 BA | 平均增益 ± 标准差 | 最小/最大增益 | 正/平/负 |',
           '|---|---|---|---|---:|---:|---:|---:|---:|']
    labels={'native':'原生4 estimators','threshold_tuned':'验证集阈值调整','context_ensemble':'三路上下文集成','native_12_estimators':'原生12 estimators'}
    for s in summaries:
        lines.append(f"| {names[s['dataset']]} | {int(s['train_missing_rate']*100)}%/50% | {labels[s['method']]} | {labels[s['reference']]} | {s['reference_ba_mean']:.2f} | {s['method_ba_mean']:.2f} | {s['delta_mean_pp']:+.2f} ± {s['delta_std_pp']:.2f} | {s['delta_min_pp']:+.2f} / {s['delta_max_pp']:+.2f} | {s['positive']}/{s['tied']}/{s['negative']} |")
    lines += ['', 'BA 为 balanced accuracy（%）；增益为同一划分下的分差，单位为百分点。标准差是五个配对分差的样本标准差，用于描述划分波动。',
              '', '## 每个划分的增益','','| 数据集 | 训练/测试缺失 | 对照 | seed11 | seed22 | seed33 | seed44 | seed55 |','|---|---|---|---:|---:|---:|---:|---:|']
    for key,items in sorted(groups.items()):
        d,r,m,ref=key
        lines.append(f'| {names[d]} | {int(r*100)}%/50% | {labels[ref]} | '+' | '.join(f"{i['delta_pp']:+.2f}" for i in sorted(items,key=lambda i:i['split_seed']))+' |')
    lines += ['', '## pc4 阈值与类别召回率','','| 训练/测试缺失 | seed | 阈值 | 原生少数类召回 | 调整后少数类召回 | 原生多数类召回 | 调整后多数类召回 | 原生accuracy | 调整后accuracy |',
              '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for i in sorted((r for r in details if r['dataset']==1049),key=lambda r:(r['train_missing_rate'],r['split_seed'])):
        lines.append(f"| {int(i['train_missing_rate']*100)}%/50% | {i['split_seed']} | {i['threshold']:.2f} | {100*i['reference_recalls'][1]:.2f} | {100*i['method_recalls'][1]:.2f} | {100*i['reference_recalls'][0]:.2f} | {100*i['method_recalls'][0]:.2f} | {i['reference_accuracy']:.2f} | {i['method_accuracy']:.2f} |")
    lines += ['', '## 解释范围与复核','','本轮衡量固定两个数据集上的重复划分稳定性。五次留出使用的原始样本重叠，不能把它们当作五个独立数据集进行显著性检验；两个缺失场景也不作为独立重复合并。首轮用于挑选研究方向，本轮仍属于开发阶段；跨数据集推广需要额外留出数据集。pc4 的阈值是在每个划分的训练集内部选择，阈值与集成参数均未按外层测试分数重新选择。',
              '', '核验通过：20 个场景、50 条评分、48 次新增模型调用；原始数据与划分经既有协议检查，首轮引用文件哈希匹配，内层索引和标签一致且无交叠；全部指标、阈值选择与集成概率均从保存概率独立复算。完整数据见 results.csv、paired_differences.csv、summary.csv，环境及代码哈希见 environment.json。']
    (OUT/'五划分稳定性报告.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (OUT/'verification.json').write_text(json.dumps({'status':'passed','cases':20,'rows':50,'new_model_calls':48,'reused_cases':4,'source_hashes_verified':True,'all_metrics_recomputed':True,'thresholds_and_ensembles_verified':True,'split_indices_verified':True},indent=2),encoding='utf-8')
    print(json.dumps(summaries,ensure_ascii=True,indent=2))


if __name__=='__main__':
    main()
