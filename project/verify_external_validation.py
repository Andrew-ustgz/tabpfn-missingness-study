"""Recompute external validation results and report every fixed dataset."""
import csv
import json
from collections import defaultdict
from statistics import mean, stdev
import numpy as np
from scipy.io import arff
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score,accuracy_score,f1_score,recall_score,roc_auc_score
from run_external_validation import ROOT,DATA,OUT,CONFIG,digest


def main():
    entries={e['openml_id']:e for e in json.loads((DATA/'manifest.json').read_text(encoding='utf-8'))}
    audit=json.loads((DATA/'selection_audit.json').read_text())
    assert not set(audit['previously_scored_ids']).intersection(entries)
    environment=json.loads((OUT/'environment.json').read_text(encoding='utf-8'))
    assert all(digest(ROOT/path)==sha for path,sha in environment['source_hashes'].items())
    groups=defaultdict(list);details=[];counts={'cases':0,'rows':0,'calls':0}
    for folder in sorted(OUT.glob('*_seed*_train*_test50')):
        result=json.loads((folder/'result.json').read_text());assert result['status']=='success'
        rows={r['method']:r for r in result['rows']};base=rows['native']
        dataset=base['openml_id'];entry=entries[dataset];seed=base['split_seed'];index=base['split_index'];rate=base['train_missing_rate']
        assert seed==CONFIG['split']['seeds'][index]
        raw_path=DATA/f'openml_{dataset}.arff';assert digest(raw_path)==entry['sha256']
        raw,_=arff.loadarff(raw_path);y=LabelEncoder().fit_transform(raw[entry['target']])
        assert all(name in raw.dtype.names for name in entry['columns'])
        assert entry['n_features']==len(entry['columns'])
        if dataset==1467:assert entry['excluded_columns']==['V1','V2'] and entry['n_features']==18
        train,test=train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=seed)
        comparisons=[('context_ensemble','native'),('context_ensemble','native_12_estimators')]
        with np.load(folder/'predictions.npz') as saved:
            np.testing.assert_array_equal(saved['outer_train_indices'],train)
            np.testing.assert_array_equal(saved['outer_test_indices'],test)
            np.testing.assert_array_equal(saved['ytest'],y[test])
            assert not np.intersect1d(train,test).size
            for method,row in rows.items():
                p=saved[method];threshold=row['threshold']
                assert p.shape==(len(test),entry['n_classes'])
                assert np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1,atol=1e-5)
                pred=(p[:,1]>=threshold).astype(int) if threshold is not None else p.argmax(1)
                expected={'balanced_accuracy':balanced_accuracy_score(y[test],pred),'accuracy':accuracy_score(y[test],pred),'macro_f1':f1_score(y[test],pred,average='macro',zero_division=0)}
                assert all(abs(row[k]-v)<1e-12 for k,v in expected.items())
                np.testing.assert_allclose(row['class_recalls'],recall_score(y[test],pred,average=None,zero_division=0))
                if entry['n_classes']==2:assert abs(row['roc_auc']-roc_auc_score(y[test],p[:,1]))<1e-12
                counts['rows']+=1
            with np.load(folder/'test_extra25.npz') as low,np.load(folder/'test_extra50.npz') as high:
                np.testing.assert_allclose(saved['context_ensemble'],(saved['native']+low['p']+high['p'])/3,rtol=0,atol=1e-12)
            if entry['n_classes']==2:
                fitting,validation=train_test_split(np.arange(len(train)),test_size=.25,stratify=y[train],random_state=10000+seed)
                selection=result['selection']
                np.testing.assert_array_equal(selection['inner_fitting_indices'],fitting)
                np.testing.assert_array_equal(selection['inner_validation_indices'],validation)
                assert not np.intersect1d(fitting,validation).size
                np.testing.assert_array_equal(saved['validation_labels'],y[train][validation])
                vp=saved['validation_native']
                threshold=min((i/100 for i in range(5,96)),key=lambda t:(-balanced_accuracy_score(y[train][validation],vp[:,1]>=t),abs(t-.5),t))
                assert threshold==selection['threshold']==rows['threshold_tuned']['threshold']
                np.testing.assert_array_equal(saved['threshold_tuned'],saved['native'])
                comparisons.append(('threshold_tuned','native'))
            for method,reference in comparisons:
                left,right=rows[method],rows[reference]
                item={'openml_id':dataset,'dataset':entry['name'],'split_seed':seed,'train_missing_rate':rate,'test_missing_rate':.5,
                      'method':method,'reference':reference,'reference_ba':100*right['balanced_accuracy'],
                      'method_ba':100*left['balanced_accuracy'],'delta_pp':100*(left['balanced_accuracy']-right['balanced_accuracy']),
                      'threshold':left['threshold'],'minority_class_index':int(np.argmin(entry['class_counts'])),
                      'reference_recalls':right['class_recalls'],'method_recalls':left['class_recalls'],
                      'reference_accuracy':100*right['accuracy'],'method_accuracy':100*left['accuracy']}
                details.append(item);groups[dataset,rate,method,reference].append(item)
        counts['cases']+=1;counts['calls']+=len(result['calls'])
    assert counts=={'cases':40,'rows':150,'calls':190},counts
    summary=[]
    for key,items in sorted(groups.items()):
        dataset,rate,method,reference=key
        assert sorted(i['split_seed'] for i in items)==[11,22,33,44,55]
        values=[i['delta_pp'] for i in items]
        summary.append({'openml_id':dataset,'dataset':entries[dataset]['name'],'train_missing_rate':rate,'test_missing_rate':.5,
                        'method':method,'reference':reference,'reference_ba_mean':mean(i['reference_ba'] for i in items),
                        'method_ba_mean':mean(i['method_ba'] for i in items),'delta_mean_pp':mean(values),'delta_std_pp':stdev(values),
                        'delta_min_pp':min(values),'delta_max_pp':max(values),'positive':sum(v>1e-10 for v in values),
                        'tied':sum(abs(v)<=1e-10 for v in values),'negative':sum(v < -1e-10 for v in values)})
    for name,rows in [('summary.csv',summary),('paired_differences.csv',details)]:
        with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    aggregate=[]
    for rate in (.1,.5):
        for method,reference in [('threshold_tuned','native'),('context_ensemble','native'),('context_ensemble','native_12_estimators')]:
            selected=[s for s in summary if s['train_missing_rate']==rate and s['method']==method and s['reference']==reference]
            aggregate.append({'train_missing_rate':rate,'method':method,'reference':reference,'n_datasets':len(selected),
                              'equal_dataset_mean_delta_pp':mean(s['delta_mean_pp'] for s in selected),
                              'positive_dataset_means':sum(s['delta_mean_pp']>1e-10 for s in selected),
                              'negative_dataset_means':sum(s['delta_mean_pp'] < -1e-10 for s in selected)})
    (OUT/'aggregate.json').write_text(json.dumps(aggregate,indent=2))
    labels={'threshold_tuned':'阈值调整','context_ensemble':'上下文集成','native':'原生4 estimators','native_12_estimators':'原生12 estimators'}
    lines=['# 四个新数据集的外部验证结果','','方法在查看新测试分数前固定；不按得分替换数据集或改变阈值、遮蔽率、集成权重。每数据集五次分层随机划分、两个缺失场景。',
           '', '## 主要发现', '',
           '阈值调整在两个新的不平衡数据集 blood-transfusion 与 climate 中均复现收益，两种缺失场景均为五次全部提高。blood 的平均增益为 7.22–8.57 个百分点，climate 为 21.92–22.73 个百分点。较均衡的 banknote 上，平均变化为 −0.46 和 +0.47 个百分点，方向有升有降。',
           '', '上下文集成在训练缺失 10%、测试缺失 50% 时，对 waveform 平均提高 1.29 个百分点（5/5），banknote 提高 1.68 个百分点（4/5），blood 下降 0.41 个百分点，climate 持平。waveform、banknote 相对普通12-estimator对照分别提高 1.44、1.80 个百分点，不能将这两项收益简单归于增加 estimator 数量。四数据集等权平均增益为 +0.64 个百分点。训练测试均缺失 50% 时，等权平均为 −0.07 个百分点，没有稳定收益。',
           '', '阈值调整改善的是 balanced accuracy 与类别召回率平衡，不改变 ROC-AUC。50%/50% 时，blood 少数类平均召回率从 4.44% 升到 70.00%，普通 accuracy 从 76.00% 降到 54.93%；climate 少数类召回率从 0.00% 升到 66.67%，accuracy 从 91.67% 降到 77.78%。这些代价必须与 BA 增益一起解释。现有外部证据支持将阈值调整用于验证类别失衡下的决策改进，将上下文集成定位为缺失不匹配场景的条件性策略；不支持无条件为所有数据启用两种方法。','',
           '## 新数据集信息','','| 数据集 | OpenML ID | 样本数 | 特征数 | 类别数 | 各类别样本数 |','|---|---:|---:|---:|---:|---|']
    for e in entries.values():lines.append(f"| {e['name']} | {e['openml_id']} | {e['n_samples']} | {e['n_features']} | {e['n_classes']} | {e['class_counts']} |")
    lines += ['', 'climate 的 V1、V2 为 study/run 标识列，按官方描述预先排除。其少数类为编码 0，其余二分类的少数类为编码 1；类别召回率按各数据集实际类别比例解释。四个数据集都未参与本项目既有方法设计和评分，不保证未出现在 TabPFN 原论文基准中。']
    for method in ('threshold_tuned','context_ensemble'):
        lines += ['',f'## {labels[method]}相对原生模型','','| 数据集 | 训练/测试缺失 | 原生平均 BA | 方法平均 BA | 增益 ± 标准差 | 最小/最大增益 | 正/平/负 |','|---|---|---:|---:|---:|---:|---:|']
        for s in summary:
            if s['method']!=method or s['reference']!='native':continue
            lines.append(f"| {s['dataset']} | {int(s['train_missing_rate']*100)}%/50% | {s['reference_ba_mean']:.2f} | {s['method_ba_mean']:.2f} | {s['delta_mean_pp']:+.2f} ± {s['delta_std_pp']:.2f} | {s['delta_min_pp']:+.2f} / {s['delta_max_pp']:+.2f} | {s['positive']}/{s['tied']}/{s['negative']} |")
    lines += ['', '## 上下文集成相对普通12-estimator对照','','| 数据集 | 训练/测试缺失 | 平均增益 | 正/平/负 |','|---|---|---:|---:|']
    for s in summary:
        if s['reference']=='native_12_estimators':lines.append(f"| {s['dataset']} | {int(s['train_missing_rate']*100)}%/50% | {s['delta_mean_pp']:+.2f} | {s['positive']}/{s['tied']}/{s['negative']} |")
    lines += ['', '## 数据集等权汇总','','| 方法 | 对照 | 训练/测试缺失 | 新数据集数 | 平均增益 | 平均分提高的数据集数 |','|---|---|---|---:|---:|---:|']
    for a in aggregate:lines.append(f"| {labels[a['method']]} | {labels[a['reference']]} | {int(a['train_missing_rate']*100)}%/50% | {a['n_datasets']} | {a['equal_dataset_mean_delta_pp']:+.2f} | {a['positive_dataset_means']}/{a['n_datasets']} |")
    lines += ['', 'BA 为 balanced accuracy（%），增益为配对分差的百分点；标准差为五次配对增益的样本标准差。阈值调整不改变预测概率和 ROC-AUC，其类别召回率及 accuracy 的取舍保存在 paired_differences.csv。',
              '', '## 解释范围与复核','','完整保留所有数据集和负收益。五次划分使用的原始样本重叠，不按独立数据集作显著性推断；两个缺失场景分别汇总。这里是固定方法的项目外部数据验证，仍不能代表所有领域。',
              '', '已独立核验 40 场景、150 条评分、190 次模型调用；全部数据和代码哈希、先前数据集排除记录、外层及内层索引、标签、阈值选择、三路集成、所有分类指标均通过。完整输出位于当前目录 results.csv、summary.csv、paired_differences.csv、aggregate.json、environment.json 及各场景 predictions.npz。']
    (OUT/'新数据集外部验证报告.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (OUT/'verification.json').write_text(json.dumps({'status':'passed',**counts,'datasets':4,'source_hashes_verified':True,'new_datasets_confirmed':True,'all_probabilities_and_metrics_verified':True,'thresholds_and_splits_verified':True},indent=2))
    print(json.dumps({'aggregate':aggregate,'dataset_effects':summary},ensure_ascii=True,indent=2))


if __name__=='__main__':main()
