"""Frozen CatBoost baseline and observed-driver missingness extension."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import run_experiments as core
from run_shift import fit_preprocessor

EXT=json.loads(Path('configs/extensions.json').read_text(encoding='utf-8'))
EHASH=hashlib.sha256(Path('configs/extensions.json').read_bytes()).hexdigest()
assert core.CONFIG_HASH==EXT['base_config_sha256']
OUT=Path('results/extensions')
SPECS=core.CONFIG['model_configs']+[{'id':'catboost_native','model':'catboost','preprocessing':'native_nan'}]


def read(path):
    with Path(path).open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))


def write(name,rows):
    with (OUT/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=sorted(set().union(*(r.keys() for r in rows))))
        w.writeheader();w.writerows(rows)


def mask_digest(mask):
    return hashlib.sha256(mask.tobytes()).hexdigest()


def mask_path(d,i,rate):
    return OUT/'masks'/f'{d}_{i}_{int(rate*100)}.npz'


def make_masks(d,i,rate):
    import numpy as np
    a,b,_,_,ua,ub=core.split_data(d,i)
    assert np.ptp(a[:,0])>0,'Predefined observed driver is constant'
    sorted_anchor=np.sort(a[:,0])
    def z(values):
        return (np.searchsorted(sorted_anchor,values,side='left')+np.searchsorted(sorted_anchor,values,side='right'))/len(sorted_anchor)-1
    za,zb=z(a[:,0]),z(b[:,0])
    result={'extension_sha256':EHASH,'z_train':za,'z_test':zb}
    profile=[]
    for partition,uniform,driver in [('train',ua,za),('test',ub,zb)]:
        eligible=uniform[:,1:]
        count=int(rate*eligible.size)
        for mechanism,strength in [('mcar_anchor',0.),('mar_like',EXT['mechanism']['strength'])]:
            priority=-np.log(np.clip(eligible,np.nextafter(0.,1.),1.))*np.exp(-strength*driver[:,None])
            flat=np.zeros(eligible.size,dtype=bool)
            flat[np.argsort(priority,axis=None,kind='stable')[:count]]=True
            mask=np.column_stack([np.zeros(len(driver),dtype=bool),flat.reshape(eligible.shape)])
            assert not mask[:,0].any() and mask.sum()==count
            result[f'{mechanism}_{partition}']=mask
            row_rate=mask[:,1:].mean(axis=1)
            correlation=float(np.corrcoef(driver,row_rate)[0,1]) if np.std(row_rate)>0 else 0.
            profile.append({'openml_id':d,'split_seed':core.CONFIG['split']['seeds'][i],
                'missing_rate':rate,'partition':partition,'mechanism':mechanism,'eligible_cells':eligible.size,
                'missing_cells':count,'realized_eligible_rate':float(flat.mean()),'realized_full_rate':float(mask.mean()),
                'driver_missingness_correlation':correlation,'mask_sha256':mask_digest(mask)})
    path=mask_path(d,i,rate);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        with np.load(path) as old:
            assert str(old['extension_sha256'])==EHASH
            for key,value in result.items():assert np.array_equal(old[key],value)
    else:np.savez_compressed(path,**result)
    return profile


def result_path(job):
    kind,d,i,rate,m,mechanism=job
    return OUT/'jobs'/f'{kind}_{d}_{i}_{int(rate*100)}_{m}_{mechanism}.json'


def evaluate(job):
    import numpy as np
    import torch
    from sklearn.metrics import balanced_accuracy_score,f1_score,accuracy_score,roc_auc_score
    kind,d,i,rate,m,mechanism=job
    spec=SPECS[m];a,b,ya,yb,ua,ub=core.split_data(d,i)
    if kind=='catboost':ma,mb=ua<rate,ub<rate
    else:
        with np.load(mask_path(d,i,rate)) as masks:
            assert str(masks['extension_sha256'])==EHASH
            ma=masks[f'{mechanism}_train'];mb=masks[f'{mechanism}_test']
    a,b=a.copy(),b.copy();a[ma],b[mb]=np.nan,np.nan
    seed=core.CONFIG['model_seeds'][i]
    cuda=spec['model']=='tabpfn'
    if spec['model']=='catboost':
        from catboost import CatBoostClassifier
        params=dict(EXT['catboost']['params']);params.update(random_seed=seed,loss_function='Logloss' if len(np.unique(ya))==2 else 'MultiClass')
        model=CatBoostClassifier(**params)
    else:
        params=dict(core.CONFIG['models'][spec['model']]['params']);params['random_state']=seed
        if cuda:
            from tabpfn import TabPFNClassifier
            assert torch.cuda.is_available()
            warm=torch.ones((32,32),device='cuda');warm@warm;torch.cuda.synchronize()
            model=TabPFNClassifier(**params)
        elif spec['model']=='random_forest':
            from sklearn.ensemble import RandomForestClassifier
            model=RandomForestClassifier(**params)
        else:
            from xgboost import XGBClassifier
            config=core.CONFIG['models']['xgboost'];params['objective']=config['binary_objective' if len(np.unique(ya))==2 else 'multiclass_objective']
            model=XGBClassifier(**params)
    def stamp():
        if cuda:torch.cuda.synchronize()
        return time.perf_counter()
    t0=stamp();a,transform=fit_preprocessor(a,spec['preprocessing']);b=transform(b);t1=stamp()
    model.fit(a,ya);t2=stamp();proba=model.predict_proba(b);t3=stamp()
    assert np.isfinite(proba).all() and proba.shape==(len(yb),len(model.classes_)) and np.allclose(proba.sum(axis=1),1,atol=1e-4)
    pred=model.classes_[np.argmax(proba,axis=1)]
    record={'extension_sha256':EHASH,'config_sha256':core.CONFIG_HASH,'extension_version':EXT['extension_version'],
        'experiment':kind,'mechanism':mechanism,'openml_id':d,'split_seed':core.CONFIG['split']['seeds'][i],
        'mask_seed':core.CONFIG['missingness']['mask_seeds'][i],'model_seed':seed,'missing_rate':rate,
        'config_id':spec['id'],'data_sha256':core.manifest()[d]['sha256'],'row_origin':'new_fit',
        'balanced_accuracy':float(balanced_accuracy_score(yb,pred)),
        'macro_f1':float(f1_score(yb,pred,average='macro',zero_division=0)),
        'accuracy':float(accuracy_score(yb,pred)),'roc_auc':float(roc_auc_score(yb,proba[:,list(model.classes_).index(1)])) if len(model.classes_)==2 else None,
        'preprocess_seconds':t1-t0,'fit_seconds':t2-t1,'predict_seconds':t3-t2,
        'realized_train_full_rate':float(ma.mean()),'realized_test_full_rate':float(mb.mean()),
        'train_mask_sha256':mask_digest(ma),'test_mask_sha256':mask_digest(mb),'status':'success'}
    if kind=='mechanism':
        record.update(realized_train_eligible_rate=float(ma[:,1:].mean()),realized_test_eligible_rate=float(mb[:,1:].mean()))
    return {'job':job,'status':'success','extension_sha256':EHASH,'result':record,
            'model_params':model.get_all_params() if spec['model']=='catboost' else model.get_params()}


def jobs():
    base=[['catboost',d,i,r,5,'original_mcar'] for d in EXT['catboost']['dataset_ids'] for i in range(5) for r in [0.,.1,.3,.5]]
    mechanism=[['mechanism',d,i,r,m,mech] for d in EXT['mechanism']['dataset_ids'] for i in range(5)
               for r in [.1,.3,.5] for mech in ['mcar_anchor','mar_like'] for m in range(6)]
    return base+mechanism


def export():
    records=[]
    for job in jobs():
        saved=json.loads(result_path(job).read_text());assert saved['status']=='success' and saved['extension_sha256']==EHASH
        records.append(saved['result'])
    cat=[r for r in records if r['experiment']=='catboost'];mechanism=[r for r in records if r['experiment']=='mechanism']
    source=read(core.CONFIG['results']['file'])
    clean={(int(r['openml_id']),int(r['split_seed']),r['config_id']):r for r in source if float(r['train_missing_rate'])==0}
    clean.update({(r['openml_id'],r['split_seed'],r['config_id']):r for r in cat if r['missing_rate']==0})
    for d in EXT['mechanism']['dataset_ids']:
        for i,seed in enumerate(core.CONFIG['split']['seeds']):
            for spec in SPECS:
                old=clean[d,seed,spec['id']]
                for mech in ['mcar_anchor','mar_like']:
                    row={'extension_sha256':EHASH,'config_sha256':core.CONFIG_HASH,'extension_version':EXT['extension_version'],
                         'experiment':'mechanism','mechanism':mech,'openml_id':d,'split_seed':seed,
                         'mask_seed':core.CONFIG['missingness']['mask_seeds'][i],'model_seed':core.CONFIG['model_seeds'][i],
                         'missing_rate':0.,'config_id':spec['id'],'data_sha256':old['data_sha256'],
                         'row_origin':'clean_reused','status':'success','realized_train_full_rate':0.,'realized_test_full_rate':0.,
                         'realized_train_eligible_rate':0.,'realized_test_eligible_rate':0.}
                    row.update({k:old[k] for k in ['balanced_accuracy','macro_f1','accuracy','roc_auc']})
                    mechanism.append(row)
    assert len(cat)==160 and len(mechanism)==720
    write('catboost_raw_results.csv',cat);write('mechanism_raw_results.csv',mechanism)
    completion={'complete':True,'new_fits':700,'catboost_fits':160,'mechanism_new_fits':540,
                'mechanism_clean_reused_rows':180,'mechanism_condition_rows':720,'extension_sha256':EHASH}
    (OUT/'completion.json').write_text(json.dumps(completion,indent=2),encoding='utf-8')
    print(json.dumps(completion),flush=True)


def check():
    import numpy as np
    import importlib.metadata as md
    import torch,os
    assert md.version('catboost')==EXT['catboost']['version']
    for name,package in [('tabpfn','tabpfn'),('random_forest','scikit-learn'),('xgboost','xgboost')]:
        assert md.version(package)==core.CONFIG['models'][name]['package_version']
    assert md.version('numpy')=='2.1.3' and torch.cuda.is_available()
    OUT.mkdir(exist_ok=True);profiles=[]
    for d in EXT['mechanism']['dataset_ids']:
        for i in range(5):
            previous=None
            for rate in [.1,.3,.5]:
                profiles.extend(make_masks(d,i,rate))
                with np.load(mask_path(d,i,rate)) as current:
                    masks={k:current[k] for k in current.files if k.startswith(('mcar_anchor','mar_like'))}
                if previous is not None:
                    for key in masks:assert np.all(previous[key]<=masks[key])
                previous=masks
    write('mask_profiles.csv',profiles)
    main_sha=hashlib.sha256(Path(core.CONFIG['results']['file']).read_bytes()).hexdigest()
    snapshot={'extension_sha256':EHASH,'base_config_sha256':core.CONFIG_HASH,'main_raw_sha256':main_sha,
              'python':sys.version,'host':os.uname().nodename,'gpu':torch.cuda.get_device_name(0),
              'packages':{p:md.version(p) for p in ['catboost','torch','tabpfn','scikit-learn','xgboost','numpy','scipy','pandas']},
              'mask_checks':'exact counts, protected driver, shared uniforms, nested masks passed'}
    (OUT/'environment_hpc.json').write_text(json.dumps(snapshot,indent=2),encoding='utf-8')
    print('Extension environment and all 45 paired mask conditions verified.',flush=True)


def run():
    for number,job in enumerate(jobs(),1):
        path=result_path(job);path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():
            old=json.loads(path.read_text());assert old['status']=='success' and old['extension_sha256']==EHASH
            continue
        try:
            child=subprocess.run([sys.executable,__file__,'--job',json.dumps(job)],capture_output=True,text=True,timeout=600)
            path.with_suffix('.log').write_text(child.stdout+child.stderr,encoding='utf-8')
            assert child.returncode==0 and path.exists(),child.stderr[-3000:]
            saved=json.loads(path.read_text());assert saved['status']=='success',saved
        except subprocess.TimeoutExpired:
            path.write_text(json.dumps({'job':job,'status':'timeout'}));raise
        if number%10==0:print(f'extensions: {number}/700 fits complete',flush=True)
    export()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--check',action='store_true');parser.add_argument('--job');args=parser.parse_args()
    if args.check:check()
    elif args.job:
        job=json.loads(args.job);path=result_path(job);path.parent.mkdir(parents=True,exist_ok=True)
        try:saved=evaluate(job)
        except Exception as e:
            import traceback
            traceback.print_exc();saved={'job':job,'status':'failed','error_type':type(e).__name__,'error_message':str(e)}
        temp=path.with_suffix('.tmp');temp.write_text(json.dumps(saved,default=str,indent=2),encoding='utf-8');temp.replace(path)
        if saved['status']!='success':raise SystemExit(1)
    else:run()
