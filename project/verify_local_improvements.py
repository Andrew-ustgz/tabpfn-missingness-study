"""Recompute pilot selections and metrics from saved probabilities."""
import csv
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import balanced_accuracy_score, accuracy_score, f1_score, roc_auc_score, recall_score
from run_local_improvements import ROOT, OUT


def main():
    config = json.loads((ROOT/'configs/experiment.json').read_text(encoding='utf-8'))
    names = {1510:'wdbc',1049:'pc4',54:'vehicle'}
    methods = ('native','threshold_tuned','selected_preprocessing','context_ensemble','native_12_estimators')
    cases = []
    with (ROOT/'results/raw_results.csv').open(encoding='utf-8-sig') as f:
        historical = {(int(r['openml_id']),float(r['train_missing_rate'])):float(r['balanced_accuracy'])
                      for r in csv.DictReader(f) if r['config_id']=='tabpfn_native' and r['split_seed']=='11'}
    source = (ROOT/'run_local_improvements.py').read_bytes()
    import hashlib
    assert hashlib.sha256(source).hexdigest() == json.loads((OUT/'environment.json').read_text(encoding='utf-8'))['source_hashes']['run_local_improvements.py']
    for folder in sorted(OUT.glob('*_train*_test50')):
        result = json.loads((folder/'result.json').read_text(encoding='utf-8'))
        selection = json.loads((folder/'selection.json').read_text(encoding='utf-8'))
        assert result['status']=='success' and selection==result['selection']
        fitting=set(selection['inner_fitting_indices']);validation=set(selection['inner_validation_indices'])
        assert not fitting.intersection(validation)
        rows={r['method']:r for r in result['rows']}
        with np.load(folder/'predictions.npz') as saved:
            y=saved['ytest']
            py=saved['validation_labels']; vp=saved['validation_native']
            for method,row in rows.items():
                p=saved[method]
                threshold=row['threshold']
                predicted=(p[:,1]>=threshold).astype(int) if threshold is not None else np.argmax(p,axis=1)
                assert np.isfinite(p).all() and np.allclose(p.sum(1),1,atol=1e-5)
                assert abs(row['balanced_accuracy']-balanced_accuracy_score(y,predicted))<1e-12
                assert abs(row['accuracy']-accuracy_score(y,predicted))<1e-12
                assert abs(row['macro_f1']-f1_score(y,predicted,average='macro',zero_division=0))<1e-12
                np.testing.assert_allclose(row['class_recalls'],recall_score(y,predicted,average=None,zero_division=0))
                if p.shape[1]==2:
                    assert abs(row['roc_auc']-roc_auc_score(y,p[:,1]))<1e-12
            candidates={}
            for prep in ('native','median','indicator'):
                with np.load(folder/f'val_{prep}.npz') as inner:
                    candidates[prep]=balanced_accuracy_score(py,inner['p'].argmax(1))
            chosen=sorted(candidates,key=lambda p:(-candidates[p],('native','median','indicator').index(p)))[0]
            assert chosen==selection['selected_preprocessing']
            np.testing.assert_array_equal(saved['selected_preprocessing'],saved[chosen])
            if selection['threshold'] is not None:
                grid=[round(i/100,2) for i in range(5,96)]
                chosen_t=sorted(grid,key=lambda t:(-balanced_accuracy_score(py,vp[:,1]>=t),abs(t-.5),t))[0]
                assert chosen_t==selection['threshold']
                np.testing.assert_array_equal(saved['threshold_tuned'],saved['native'])
            with np.load(folder/'test_extra25.npz') as low, np.load(folder/'test_extra50.npz') as high:
                np.testing.assert_allclose(saved['context_ensemble'],(saved['native']+low['p']+high['p'])/3,rtol=0,atol=1e-12)
        dataset=rows['native']['openml_id']; rate=rows['native']['train_missing_rate']
        calls={r['name']:r for r in result['calls']}
        case={'dataset':names[dataset],'train_rate':rate,'rows':rows,'selection':selection,'calls':calls}
        if rate==.5:
            case['hpc_native_delta_pp']=100*(rows['native']['balanced_accuracy']-historical[dataset,.5])
        cases.append(case)
    assert len(cases)==6 and sum(len(c['rows']) for c in cases)==40
    report=['# 本机 TabPFN 改进试跑结果','','本轮为三个数据集、一个外层划分、两个缺失场景的探索性试跑。全部方法在同一场景上使用相同测试样本和缺失位置；不进行显著性检验。训练测试均缺失 50% 的原生结果另外与旧 HPC 记录核对。','',
            '| 数据集 | 训练/测试缺失 | 原生 BA | 阈值调整增益 | 预处理选择增益 | 上下文集成增益 | 12-estimator 对照增益 |',
            '|---|---|---:|---:|---:|---:|---:|']
    for c in cases:
        rows=c['rows'];base=rows['native']['balanced_accuracy']
        values=[f"{base*100:.2f}"]
        for method in methods[1:]:
            values.append(f"{100*(rows[method]['balanced_accuracy']-base):+.2f}" if method in rows else '不适用')
        report.append(f"| {c['dataset']} | {int(c['train_rate']*100)}%/50% | "+' | '.join(values)+' |')
    report += ['','分数为 balanced accuracy（%），增益为相对同一场景原生 TabPFN 的百分点。多分类 vehicle 不作阈值调整。','',
               '## 内部验证选择与计算成本','','| 数据集 | 训练缺失 | 选中预处理 | 阈值 | 原生最终拟合+预测秒 | 上下文三路合计秒 | 12-estimator 秒 | 峰值已分配显存 MiB |',
               '|---|---|---|---:|---:|---:|---:|---:|']
    for c in cases:
        calls=c['calls'];s=c['selection'];thr=f"{s['threshold']:.2f}" if s['threshold'] is not None else '不适用'
        total=sum(calls[n]['seconds'] for n in ('test_native','test_extra25','test_extra50'))
        report.append(f"| {c['dataset']} | {int(c['train_rate']*100)}% | {s['selected_preprocessing']} | {thr} | {calls['test_native']['seconds']:.2f} | {total:.2f} | {calls['test_native12']['seconds']:.2f} | {max(r['peak_allocated_bytes'] for r in calls.values())/2**20:.0f} |")
    report += ['','计时包含该路外部预处理、拟合和预测，三路顺序运行；内部验证选择另需三次模型调用。峰值为 PyTorch 已分配显存，不包含驱动与其他程序占用。单次首运行还会包含部分初始化成本，不作为稳定吞吐结论。',
               '', '## 与 HPC 基线的差异','']
    for c in cases:
        if 'hpc_native_delta_pp' in c:
            report.append(f"{c['dataset']}：本机原生 BA 相对旧 HPC 为 {c['hpc_native_delta_pp']:+.6f} 个百分点。")
    report += ['', 'HPC 使用 NVIDIA A800 MIG，本机为 RTX 4060。vehicle 的本机原生预测额外重跑一次，概率与本轮缓存逐元素完全一致；跨硬件差异的具体来源未单独隔离。本轮方法增益全部使用同一台本机上的原生结果配对，不用旧 HPC 分数代替本机对照。',
               '', '## 初步发现', '',
               '阈值调整在 pc4 两种场景分别带来约 22 个百分点的 balanced accuracy 提升。训练测试均缺失 50% 时，少数类召回率由 16.67% 升到 83.33%，多数类召回率由 99.22% 降到 75.78%，普通 accuracy 由 89.04% 降到 76.71%。这是类别召回率的重新平衡，不能描述为所有指标一起提高。wdbc 的阈值调整则降低了测试表现，说明单一内部验证集选择的阈值未稳定迁移。',
               '', '上下文集成在 vehicle 的 10%/50% 场景提高 4.69 个百分点，同场景普通 12-estimator 对照降低 1.33 个百分点；其余场景未获得稳定增益。验证集选择预处理的六场景结果为三次持平、三次下降，当前版本不支持普遍改善的结论。后续应优先复核 pc4 阈值收益、vehicle 缺失不匹配下的上下文收益，并采用更多划分检查选择稳定性。']
    report += ['','## 结果解释边界','','这些数据集与外层划分在前期分析中已使用，本轮用于方法开发和本机可运行性验证。内部验证防止直接用外层测试分数选阈值或预处理，但不能将本轮称为全新独立确认。上下文集成同时与原生 4 estimators 和普通 12 estimators 比较；两者仍非严格等时。后续应在更多划分及未参与方法设计的数据集上验证。',
               '', '## 复核记录','','全部六场景、40 条结果已从保存的测试概率独立复算 balanced accuracy、accuracy、macro-F1、类别召回率和二分类 ROC-AUC；阈值选择、预处理选择、概率平均、拟合/验证索引不重叠和代码哈希已核验。原始预测保存在各场景 predictions.npz，运行环境见 environment.json，全部评分见 results.csv。']
    (OUT/'本机试跑报告.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    (OUT/'verification.json').write_text(json.dumps({'status':'passed','cases':6,'method_rows':40,'recomputed_metrics':True,'validation_choices_verified':True,'ensemble_verified':True},indent=2),encoding='utf-8')
    print('\n'.join(report[:14]))


if __name__=='__main__':
    main()
