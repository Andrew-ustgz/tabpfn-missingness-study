"""Frozen-method evaluation on four new project datasets."""
import os
os.environ.setdefault('TABPFN_DISABLE_TELEMETRY','1')
os.environ.setdefault('HF_HUB_OFFLINE','1')
import csv
import gc
import importlib.metadata as md
import json
from pathlib import Path
import sys
import time
import numpy as np
from run_local_improvements import ROOT, choose_threshold, augment_context, digest, metrics

DATA=ROOT/'data/external_validation'
OUT=ROOT/'results/external_validation_20261120'
CONFIG=json.loads((ROOT/'configs/experiment.json').read_text(encoding='utf-8'))


def load_entry(entry):
    from scipy.io import arff
    from sklearn.preprocessing import LabelEncoder
    path=DATA/f"openml_{entry['openml_id']}.arff"
    assert digest(path)==entry['sha256']
    raw,_=arff.loadarff(path)
    x=np.column_stack([raw[c] for c in entry['columns']]).astype(np.float64)
    y=LabelEncoder().fit_transform(raw[entry['target']])
    assert x.shape==(entry['n_samples'],entry['n_features']) and np.isfinite(x).all()
    np.testing.assert_array_equal(np.bincount(y),entry['class_counts'])
    return x,y


def split_entry(entry,index):
    from sklearn.model_selection import train_test_split
    x,y=load_entry(entry)
    seed=CONFIG['split']['seeds'][index];mask_seed=CONFIG['missingness']['mask_seeds'][index]
    train,test=train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=seed)
    assert not np.intersect1d(train,test).size
    uniforms=[np.random.Generator(np.random.PCG64(np.random.SeedSequence([entry['openml_id'],seed,mask_seed,part]))).random(x[ids].shape) for part,ids in enumerate((train,test))]
    return x[train],x[test],y[train],y[test],*uniforms,train,test


def main():
    import torch
    from tabpfn import TabPFNClassifier
    from sklearn.model_selection import train_test_split
    entries=json.loads((DATA/'manifest.json').read_text(encoding='utf-8'))
    assert [e['openml_id'] for e in entries]==[1464,1467,1462,60]
    checkpoint=ROOT/CONFIG['models']['tabpfn']['params']['model_path']
    pilot_env=json.loads((ROOT/'results/local_pilot_20261120/environment.json').read_text(encoding='utf-8'))
    assert torch.cuda.is_available() and digest(checkpoint)==pilot_env['checkpoint_sha256']
    for name,version in pilot_env['packages'].items():assert md.version(name)==version
    source_paths=[Path(__file__),ROOT/'run_local_improvements.py',ROOT/'新数据集外部验证协议.md',DATA/'manifest.json',DATA/'selection_audit.json',ROOT/'configs/experiment.json']
    signature={str(p.relative_to(ROOT)):digest(p) for p in source_paths}
    OUT.mkdir(exist_ok=True)
    env={'device':torch.cuda.get_device_name(),'cuda':torch.version.cuda,'python':sys.version,'packages':pilot_env['packages'],
         'checkpoint_sha256':digest(checkpoint),'source_hashes':signature}
    if (OUT/'environment.json').exists():assert json.loads((OUT/'environment.json').read_text())['source_hashes']==signature
    (OUT/'environment.json').write_text(json.dumps(env,ensure_ascii=False,indent=2),encoding='utf-8')
    torch.set_num_threads(4)
    warm=torch.ones((32,32),device='cuda');warm@warm;torch.cuda.synchronize();del warm
    all_rows=[]
    for entry in entries:
        dataset=entry['openml_id'];binary=entry['n_classes']==2
        for index,seed in enumerate(CONFIG['split']['seeds']):
            train,test,ytrain,ytest,utrain,utest,train_ids,test_ids=split_entry(entry,index)
            for rate in (.5,.1):
                case=f'{dataset}_seed{seed}_train{int(rate*100)}_test50'
                folder=OUT/case;folder.mkdir(exist_ok=True)
                result_path=folder/'result.json'
                if result_path.exists():all_rows.extend(json.loads(result_path.read_text())['rows']);continue
                context=train.copy();context[utrain<rate]=np.nan
                target=test.copy();target[utest<.5]=np.nan
                calls=[]
                def predict(name,a,ya,b,estimators=4,extra=0.):
                    cached=folder/f'{name}.npz'
                    if cached.exists():
                        with np.load(cached) as saved:p=saved['p'];elapsed=float(saved['elapsed']);peak=int(saved['peak'])
                    else:
                        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
                        aa=augment_context(a,extra,20261120+dataset+1000*index) if extra else a
                        model=TabPFNClassifier(device='cuda',n_estimators=estimators,fit_mode='low_memory',n_jobs=1,
                                               random_state=CONFIG['model_seeds'][index],model_path=checkpoint)
                        model.fit(aa,ya)
                        np.testing.assert_array_equal(model.classes_,np.arange(entry['n_classes']))
                        p=np.asarray(model.predict_proba(b));torch.cuda.synchronize()
                        elapsed=time.perf_counter()-start;peak=torch.cuda.max_memory_allocated()
                        del model,aa;gc.collect();torch.cuda.empty_cache()
                        np.savez_compressed(cached,p=p,elapsed=elapsed,peak=peak)
                    assert p.shape==(len(b),entry['n_classes'])
                    assert np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1,atol=1e-5)
                    calls.append({'name':name,'seconds':elapsed,'peak_allocated_bytes':peak})
                    return p
                threshold=None;selection={};extras={}
                if binary:
                    fitting,validation=train_test_split(np.arange(len(ytrain)),test_size=.25,stratify=ytrain,random_state=10000+seed)
                    assert not np.intersect1d(fitting,validation).size
                    val=train[validation].copy();val[utrain[validation]<.5]=np.nan
                    vp=predict('validation_native',context[fitting],ytrain[fitting],val)
                    threshold=choose_threshold(ytrain[validation],vp[:,1])
                    selection={'threshold':threshold,'inner_fitting_indices':fitting.tolist(),'inner_validation_indices':validation.tolist()}
                    extras={'validation_labels':ytrain[validation],'validation_native':vp}
                (folder/'selection.json').write_text(json.dumps(selection,indent=2),encoding='utf-8')
                native=predict('test_native',context,ytrain,target)
                low=predict('test_extra25',context,ytrain,target,extra=.25)
                high=predict('test_extra50',context,ytrain,target,extra=.5)
                control=predict('test_native12',context,ytrain,target,estimators=12)
                probabilities={'native':native,'context_ensemble':(native+low+high)/3,'native_12_estimators':control}
                if binary:probabilities['threshold_tuned']=native
                rows=[{'case':case,'openml_id':dataset,'dataset':entry['name'],'split_index':index,'split_seed':seed,
                       'train_missing_rate':rate,'test_missing_rate':.5,'method':method,
                       'threshold':threshold if method=='threshold_tuned' else None,
                       **metrics(ytest,p,threshold if method=='threshold_tuned' else None)} for method,p in probabilities.items()]
                np.savez_compressed(folder/'predictions.npz',ytest=ytest,outer_train_indices=train_ids,outer_test_indices=test_ids,**probabilities,**extras)
                result_path.write_text(json.dumps({'status':'success','rows':rows,'selection':selection,'calls':calls},indent=2),encoding='utf-8')
                all_rows.extend(rows)
        print(json.dumps({'completed_dataset':entry['name'],'scenarios':10},ensure_ascii=True),flush=True)
    assert len(all_rows)==150
    with (OUT/'results.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(all_rows[0]));writer.writeheader();writer.writerows(all_rows)
    (OUT/'completion.json').write_text(json.dumps({'status':'success','datasets':4,'cases':40,'rows':150},indent=2))


if __name__=='__main__':
    main()
