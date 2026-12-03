"""Incremental repeat-split validation; pilot outputs remain immutable."""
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

OUT=ROOT/'results/local_stability_20261120'
PILOT=ROOT/'results/local_pilot_20261120'


def main():
    import torch
    from tabpfn import TabPFNClassifier
    from sklearn.model_selection import train_test_split
    import run_experiments as original
    config=original.CONFIG
    checkpoint=ROOT/config['models']['tabpfn']['params']['model_path']
    assert torch.cuda.is_available() and digest(checkpoint)==config['models']['tabpfn']['checkpoint_sha256']
    pilot_env=json.loads((PILOT/'environment.json').read_text(encoding='utf-8'))
    for package,version in pilot_env['packages'].items():
        assert md.version(package)==version
    assert digest(ROOT/'run_local_improvements.py')==pilot_env['source_hashes']['run_local_improvements.py']
    sources=[Path(__file__),ROOT/'run_local_improvements.py',ROOT/'run_experiments.py',ROOT/'本机稳定性验证协议.md',ROOT/'configs/experiment.json']
    signature={p.name:digest(p) for p in sources}
    OUT.mkdir(exist_ok=True)
    environment={**pilot_env,'source_hashes':signature,'split_seeds':config['split']['seeds']}
    if (OUT/'environment.json').exists():
        assert json.loads((OUT/'environment.json').read_text(encoding='utf-8'))['source_hashes']==signature
    (OUT/'environment.json').write_text(json.dumps(environment,ensure_ascii=False,indent=2),encoding='utf-8')
    torch.set_num_threads(4)
    warm=torch.ones((32,32),device='cuda');warm@warm;torch.cuda.synchronize();del warm
    all_rows=[]
    for dataset in (1049,54):
        methods=('native','threshold_tuned') if dataset==1049 else ('native','context_ensemble','native_12_estimators')
        for index,seed in enumerate(config['split']['seeds']):
            train,test,ytrain,ytest,utrain,utest=original.split_data(dataset,index)
            for rate in (.5,.1):
                case=f'{dataset}_seed{seed}_train{int(rate*100)}_test50'
                folder=OUT/case;folder.mkdir(exist_ok=True)
                result_path=folder/'result.json'
                if result_path.exists():
                    all_rows.extend(json.loads(result_path.read_text())['rows']);continue
                calls=[]
                if index==0:
                    old=PILOT/f'{dataset}_train{int(rate*100)}_test50'
                    prior=json.loads((old/'result.json').read_text())
                    rows=[{**r,'case':case,'origin':'pilot_reused'} for r in prior['rows'] if r['method'] in methods]
                    with np.load(old/'predictions.npz') as saved:
                        np.testing.assert_array_equal(saved['ytest'],ytest)
                        probabilities={method:saved[method] for method in methods}
                        extras={'validation_labels':saved['validation_labels'],'validation_native':saved['validation_native']} if dataset==1049 else {}
                    selection=prior['selection'] if dataset==1049 else {}
                    reused_sources={str(p.relative_to(ROOT)):digest(p) for p in (old/'result.json',old/'predictions.npz',old/'selection.json')}
                else:
                    context=train.copy();context[utrain<rate]=np.nan
                    target=test.copy();target[utest<.5]=np.nan
                    def predict(name,a,ya,b,estimators=4,extra=0.):
                        cached=folder/f'{name}.npz'
                        if cached.exists():
                            with np.load(cached) as saved:
                                p=saved['p'];elapsed=float(saved['elapsed']);peak=int(saved['peak'])
                        else:
                            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
                            start=time.perf_counter()
                            aa=augment_context(a,extra,20261120+dataset+1000*index) if extra else a
                            model=TabPFNClassifier(device='cuda',n_estimators=estimators,fit_mode='low_memory',n_jobs=1,
                                                   random_state=config['model_seeds'][index],model_path=checkpoint)
                            model.fit(aa,ya)
                            assert np.array_equal(model.classes_,np.arange(len(np.unique(ytrain))))
                            p=np.asarray(model.predict_proba(b));torch.cuda.synchronize()
                            elapsed=time.perf_counter()-start;peak=torch.cuda.max_memory_allocated()
                            del model,aa;gc.collect();torch.cuda.empty_cache()
                            np.savez_compressed(cached,p=p,elapsed=elapsed,peak=peak)
                        assert p.shape==(len(b),len(np.unique(ytrain)))
                        assert np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1,atol=1e-5)
                        calls.append({'name':name,'seconds':elapsed,'peak_allocated_bytes':peak})
                        return p
                    threshold=None;selection={};extras={}
                    if dataset==1049:
                        fitting,validation=train_test_split(np.arange(len(ytrain)),test_size=.25,stratify=ytrain,random_state=10000+seed)
                        assert not np.intersect1d(fitting,validation).size
                        val=train[validation].copy();val[utrain[validation]<.5]=np.nan
                        vp=predict('validation_native',context[fitting],ytrain[fitting],val)
                        threshold=choose_threshold(ytrain[validation],vp[:,1])
                        selection={'threshold':threshold,'inner_fitting_indices':fitting.tolist(),'inner_validation_indices':validation.tolist()}
                        extras={'validation_labels':ytrain[validation],'validation_native':vp}
                    # Save decisions before any outer test prediction.
                    (folder/'selection.json').write_text(json.dumps(selection,indent=2),encoding='utf-8')
                    native=predict('test_native',context,ytrain,target)
                    probabilities={'native':native}
                    if dataset==1049:
                        probabilities['threshold_tuned']=native
                    else:
                        low=predict('test_extra25',context,ytrain,target,extra=.25)
                        high=predict('test_extra50',context,ytrain,target,extra=.5)
                        probabilities['context_ensemble']=(native+low+high)/3
                        probabilities['native_12_estimators']=predict('test_native12',context,ytrain,target,estimators=12)
                    rows=[{'case':case,'openml_id':dataset,'split_seed':seed,'split_index':index,
                           'train_missing_rate':rate,'test_missing_rate':.5,'method':method,
                           'threshold':threshold if method=='threshold_tuned' else None,'origin':'new_fit',
                           **metrics(ytest,p,threshold if method=='threshold_tuned' else None)} for method,p in probabilities.items()]
                    reused_sources={}
                for row in rows:
                    row.pop('selected_preprocessing',None)
                    row['split_index']=index
                np.savez_compressed(folder/'predictions.npz',ytest=ytest,**probabilities,**extras)
                result={'status':'success','rows':rows,'selection':selection,'calls':calls,'reused_source_sha256':reused_sources}
                result_path.write_text(json.dumps(result,indent=2),encoding='utf-8')
                all_rows.extend(rows)
                base=next(r['balanced_accuracy'] for r in rows if r['method']=='native')
                print(json.dumps({'case':case,'origin':rows[0]['origin'],'deltas_pp':{r['method']:round(100*(r['balanced_accuracy']-base),3) for r in rows}},ensure_ascii=True),flush=True)
    assert len(all_rows)==50
    with (OUT/'results.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(all_rows[0]));writer.writeheader();writer.writerows(all_rows)
    (OUT/'completion.json').write_text(json.dumps({'status':'success','cases':20,'reused_cases':4,'new_cases':16,'rows':50},indent=2))


if __name__=='__main__':
    main()
