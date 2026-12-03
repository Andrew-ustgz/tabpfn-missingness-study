"""Train at 10% MCAR; evaluate the same fitted model at 10/30/50%."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import run_experiments as core

OUT=Path('results/shift')
CFG=core.CONFIG
SHIFT=CFG['shift_experiment']


def baselines():
    with Path(CFG['results']['file']).open(encoding='utf-8',newline='') as f:
        return {(int(r['openml_id']),int(r['split_seed']),r['config_id']):r for r in csv.DictReader(f)
                if float(r['train_missing_rate'])==SHIFT['train_missing_rate']
                and float(r['test_missing_rate'])==SHIFT['train_missing_rate']
                and int(r['openml_id']) in SHIFT['dataset_ids']}


def fit_preprocessor(a,method):
    import numpy as np
    from sklearn.impute import SimpleImputer
    if method=='native_nan':
        return a,lambda b:b
    imputer=SimpleImputer(strategy='median',keep_empty_features=True).fit(a)
    def transform(b):
        values=imputer.transform(b)
        return np.column_stack([values,np.isnan(b)]) if method=='median_all_indicators' else values
    return transform(a),transform


def path_for(job):
    return OUT/'groups'/f'{job[0]}_{job[1]}_{job[2]}.json'


def evaluate(job):
    import numpy as np
    import torch
    from sklearn.metrics import balanced_accuracy_score,f1_score,accuracy_score,roc_auc_score
    d,i,m=job
    spec=CFG['model_configs'][m]
    seed=CFG['split']['seeds'][i]
    baseline=baselines()[d,seed,spec['id']]
    assert baseline['status']=='success' and baseline['config_sha256']==core.CONFIG_HASH
    a,b,ya,yb,ua,ub=core.split_data(d,i)
    a=a.copy()
    a[ua<SHIFT['train_missing_rate']]=np.nan
    assert float((ua<.1).mean())==float(baseline['realized_train_missing_rate'])
    assert np.all((ub<.1)<=(ub<.3)) and np.all((ub<.3)<=(ub<.5))
    params=dict(CFG['models'][spec['model']]['params'])
    params['random_state']=CFG['model_seeds'][i]
    cuda=spec['model']=='tabpfn'
    if cuda:
        from tabpfn import TabPFNClassifier
        assert torch.cuda.is_available()
        warm=torch.ones((32,32),device='cuda')
        warm@warm
        torch.cuda.synchronize()
        model=TabPFNClassifier(**params)
    elif spec['model']=='random_forest':
        from sklearn.ensemble import RandomForestClassifier
        model=RandomForestClassifier(**params)
    else:
        from xgboost import XGBClassifier
        model_cfg=CFG['models']['xgboost']
        params['objective']=model_cfg['binary_objective' if len(np.unique(ya))==2 else 'multiclass_objective']
        model=XGBClassifier(**params)
    def stamp():
        if cuda: torch.cuda.synchronize()
        return time.perf_counter()
    t0=stamp()
    a,transform=fit_preprocessor(a,spec['preprocessing'])
    t1=stamp()
    model.fit(a,ya)
    t2=stamp()
    evaluations=[]
    for rate in SHIFT['test_missing_rates']:
        test=b.copy()
        test[ub<rate]=np.nan
        start=stamp()
        test=transform(test)
        transformed=stamp()
        proba=model.predict_proba(test)
        finish=stamp()
        assert proba.shape==(len(yb),len(model.classes_))
        assert np.isfinite(proba).all() and np.allclose(proba.sum(axis=1),1,atol=1e-4)
        pred=model.classes_[np.argmax(proba,axis=1)]
        row={'test_missing_rate':rate,'balanced_accuracy':float(balanced_accuracy_score(yb,pred)),
             'macro_f1':float(f1_score(yb,pred,average='macro',zero_division=0)),
             'accuracy':float(accuracy_score(yb,pred)),
             'roc_auc':float(roc_auc_score(yb,proba[:,list(model.classes_).index(1)])) if len(model.classes_)==2 else None,
             'realized_test_missing_rate':float((ub<rate).mean()),
             'test_transform_seconds':transformed-start,'predict_seconds':finish-transformed}
        if rate==SHIFT['train_missing_rate']:
            for metric in ['balanced_accuracy','macro_f1','accuracy','roc_auc']:
                if row[metric] is not None:
                    assert abs(row[metric]-float(baseline[metric]))<1e-10, f'Baseline mismatch: {d}/{seed}/{spec["id"]}/{metric}'
            assert row['realized_test_missing_rate']==float(baseline['realized_test_missing_rate'])
        evaluations.append(row)
    return {'job':job,'config_sha256':core.CONFIG_HASH,'status':'success',
            'realized_train_missing_rate':float((ua<.1).mean()),
            'preprocess_fit_seconds':t1-t0,'fit_seconds_once':t2-t1,
            'baseline_validation_passed':True,'model_params':model.get_params(),
            'evaluations':evaluations}


def export():
    base=baselines()
    rows=[]
    for d in SHIFT['dataset_ids']:
        for i,seed in enumerate(CFG['split']['seeds']):
            for m,spec in enumerate(CFG['model_configs']):
                group=json.loads(path_for([d,i,m]).read_text())
                assert group['status']=='success' and group['baseline_validation_passed']
                assert group['config_sha256']==core.CONFIG_HASH
                baseline=base[d,seed,spec['id']]
                for result in group['evaluations']:
                    rate=result['test_missing_rate']
                    old=rate==SHIFT['train_missing_rate']
                    source=baseline if old else result
                    metrics={k:source[k] for k in ['balanced_accuracy','macro_f1','accuracy','roc_auc']}
                    rows.append({'protocol_version':CFG['protocol_version'],'config_sha256':core.CONFIG_HASH,
                        'experiment':'train_test_missingness_shift','openml_id':d,'data_sha256':baseline['data_sha256'],
                        'split_seed':seed,'mask_seed':baseline['mask_seed'],'model_seed':baseline['model_seed'],
                        'train_missing_rate':SHIFT['train_missing_rate'],'test_missing_rate':rate,
                        'realized_train_missing_rate':group['realized_train_missing_rate'],
                        'realized_test_missing_rate':source['realized_test_missing_rate'],'config_id':spec['id'],
                        **metrics,'row_origin':'main_reused' if old else 'new_prediction',
                        'training_group_id':path_for([d,i,m]).stem,'status':'success',
                        'test_transform_seconds':'' if old else result['test_transform_seconds'],
                        'predict_seconds':source['predict_seconds']})
    assert len(rows)==225
    with (OUT/'raw_results.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    check={'groups':75,'model_refits':75,'main_rows_reused':75,'additional_test_conditions':150,
           'baseline_validation_predictions':75,'predictions_this_run':225,
           'baseline_validations_passed':75,'raw_rows':225,'complete':True,'config_sha256':core.CONFIG_HASH}
    (OUT/'completion.json').write_text(json.dumps(check,indent=2),encoding='utf-8')
    print(json.dumps(check),flush=True)


def run():
    OUT.mkdir(exist_ok=True)
    jobs=[[d,i,m] for d in SHIFT['dataset_ids'] for i in range(5) for m in range(5)]
    for count,job in enumerate(jobs,1):
        path=path_for(job)
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():
            saved=json.loads(path.read_text())
            assert saved['status']=='success','Existing failure requires inspection before retry'
            continue
        try:
            child=subprocess.run([sys.executable,__file__,'--job',json.dumps(job)],capture_output=True,text=True,
                timeout=CFG['execution']['timeout_seconds_per_fit_predict'])
            path.with_suffix('.log').write_text(child.stdout+child.stderr,encoding='utf-8')
            assert child.returncode==0 and path.exists(),child.stderr[-3000:]
            saved=json.loads(path.read_text())
            assert saved['status']=='success',saved.get('error_message','worker failed')
        except subprocess.TimeoutExpired:
            path.write_text(json.dumps({'job':job,'status':'timeout'}))
            raise
        if count%5==0: print(f'shift: {count}/75 fitted groups complete',flush=True)
    export()


def check():
    import numpy as np
    import torch
    import importlib.metadata as md
    import os
    a=np.array([[1.,np.nan],[3.,np.nan]])
    _,transform=fit_preprocessor(a,'median_all_indicators')
    assert transform(np.array([[np.nan,99.]])).tolist()==[[2.,99.,1.,0.]]
    assert transform(np.array([[100.,np.nan]])).tolist()==[[100.,0.,0.,1.]]
    assert transform(np.array([[np.nan,np.nan]])).tolist()==[[2.,0.,1.,1.]]
    assert len(baselines())==75
    model=CFG['models']['tabpfn']
    assert hashlib.sha256((Path('models')/model['checkpoint_file']).read_bytes()).hexdigest()==model['checkpoint_sha256']
    packages={n:md.version(n) for n in ['torch','tabpfn','scikit-learn','xgboost','numpy','scipy','pandas']}
    for name,package in [('tabpfn','tabpfn'),('random_forest','scikit-learn'),('xgboost','xgboost')]:
        assert packages[package]==CFG['models'][name]['package_version']
    assert packages['numpy']=='2.1.3' and packages['torch']=='2.5.1+cu124'
    assert sys.version_info[:3]==(3,12,5) and torch.cuda.is_available()
    OUT.mkdir(exist_ok=True)
    snapshot={'python':sys.version,'packages':packages,'gpu':torch.cuda.get_device_name(0),
              'host':os.uname().nodename,'config_sha256':core.CONFIG_HASH,
              'main_raw_sha256':hashlib.sha256(Path(CFG['results']['file']).read_bytes()).hexdigest(),
              'runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'self_check':'passed'}
    (OUT/'environment_hpc.json').write_text(json.dumps(snapshot,indent=2),encoding='utf-8')
    print('Shift checks passed: frozen train imputer, unseen test missingness, 75 reusable baselines, checkpoint hash.')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--job');parser.add_argument('--check',action='store_true');args=parser.parse_args()
    if args.check: check()
    elif args.job:
        job=json.loads(args.job);path=path_for(job);path.parent.mkdir(parents=True,exist_ok=True)
        try: result=evaluate(job)
        except Exception as e:
            import traceback
            traceback.print_exc();result={'job':job,'status':'failed','error_type':type(e).__name__,'error_message':str(e)}
        temp=path.with_suffix('.tmp');temp.write_text(json.dumps(result,default=str,indent=2),encoding='utf-8');temp.replace(path)
        if result['status']!='success': raise SystemExit(1)
    else: run()
