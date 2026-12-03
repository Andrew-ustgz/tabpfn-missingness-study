"""Independent checks of saved indices, weighted rank boundaries and scores."""
from bisect import bisect_left,bisect_right
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics as st

import numpy as np

ROOT=Path(__file__).resolve().parent;OUT=ROOT/'results/extensions'
CFG=json.loads((ROOT/'configs/experiment.json').read_text(encoding='utf-8'))
EXT=json.loads((ROOT/'configs/extensions.json').read_text(encoding='utf-8'))
EHASH=hashlib.sha256((ROOT/'configs/extensions.json').read_bytes()).hexdigest()
environment=json.loads((OUT/'environment_hpc.json').read_text())
assert environment['checkpoint_sha256']==CFG['models']['tabpfn']['checkpoint_sha256']


def read(path):
    with path.open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))


metadata={int(r['openml_id']):r for r in read(ROOT/'configs/datasets.csv')}
original=read(ROOT/'results/raw_results.csv');cat=read(OUT/'catboost_raw_results.csv');mech=read(OUT/'mechanism_raw_results.csv')
assert len(cat)==160 and len(mech)==720
assert all(r['config_id']=='catboost_native' for r in cat)
assert all(r['status']=='success' and r['extension_sha256']==EHASH for r in cat+mech)
names=EXT['mechanism']['model_configs'];seeds=CFG['split']['seeds'];rates=[0.,.1,.3,.5]
assert {(int(r['openml_id']),int(r['split_seed']),float(r['missing_rate'])) for r in cat}==set(itertools.product(EXT['catboost']['dataset_ids'],seeds,rates))
mk={(r['mechanism'],int(r['openml_id']),int(r['split_seed']),r['config_id'],float(r['missing_rate'])) for r in mech}
assert len(mk)==720 and mk==set(itertools.product(EXT['mechanism']['mechanisms'],EXT['mechanism']['dataset_ids'],seeds,names,rates))
indices=json.loads((OUT/'split_indices.json').read_text())
mask_lookup={};verified=0
for d in EXT['mechanism']['dataset_ids']:
    path=ROOT/f'data/raw/openml_{d}.arff'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==metadata[d]['sha256']
    lines=path.read_text(encoding='utf-8-sig').splitlines();start=next(i for i,l in enumerate(lines) if l.strip().lower()=='@data')+1
    raw=list(csv.reader(l for l in lines[start:] if l.strip() and not l.lstrip().startswith('%')))
    anchor=np.array([float(r[0]) for r in raw]);p=int(metadata[d]['n_features'])
    for i,seed in enumerate(seeds):
        split=indices[f'{d}_{i}'];train,test=split['train'],split['test']
        assert not set(train)&set(test) and sorted(train+test)==list(range(len(raw)))
        training_sorted=sorted(anchor[train].tolist())
        driver={part:np.array([(bisect_left(training_sorted,float(v))+bisect_right(training_sorted,float(v)))/len(train)-1 for v in anchor[which]])
                for part,which in [('train',train),('test',test)]}
        previous={}
        for rate in [.1,.3,.5]:
            with np.load(OUT/f'masks/{d}_{i}_{int(rate*100)}.npz') as saved:
                assert str(saved['extension_sha256'])==EHASH
                for code,part,which in [(0,'train',train),(1,'test',test)]:
                    z=driver[part];assert np.allclose(z,saved['z_'+part],rtol=0,atol=1e-14)
                    rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([d,seed,CFG['missingness']['mask_seeds'][i],code])))
                    u=rng.random((len(which),p));eligible=u[:,1:];k=math.floor(rate*eligible.size)
                    for mechanism,strength in [('mcar_anchor',0.),('mar_like',EXT['mechanism']['strength'])]:
                        mask=saved[mechanism+'_'+part]
                        assert not mask[:,0].any() and int(mask.sum())==k
                        # Alternative arithmetic and a rank-boundary check avoid
                        # repeating the generator's argsort implementation.
                        score=-np.log(eligible)/np.exp(strength*z[:,None]);selected=mask[:,1:]
                        assert score[selected].max()<=score[~selected].min()+1e-12
                        key=mechanism,part
                        if key in previous:assert np.all(previous[key]<=mask)
                        previous[key]=mask.copy()
                        mask_lookup[d,seed,rate,mechanism,part]=(hashlib.sha256(mask.tobytes()).hexdigest(),float(mask.mean()),float(selected.mean()))
                verified+=1
for r in mech:
    d,seed,rate=int(r['openml_id']),int(r['split_seed']),float(r['missing_rate'])
    if rate==0:continue
    for part in ['train','test']:
        digest,full,eligible=mask_lookup[d,seed,rate,r['mechanism'],part]
        assert r[part+'_mask_sha256']==digest
        assert abs(float(r['realized_'+part+'_full_rate'])-full)<1e-14
        assert abs(float(r['realized_'+part+'_eligible_rate'])-eligible)<1e-14
for r in cat:
    d,seed,rate=int(r['openml_id']),int(r['split_seed']),float(r['missing_rate']);i=seeds.index(seed)
    n=int(metadata[d]['n_samples']);p=int(metadata[d]['n_features']);test=math.ceil(.2*n)
    for part,code,count in [('train',0,n-test),('test',1,test)]:
        rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([d,seed,CFG['missingness']['mask_seeds'][i],code])))
        mask=rng.random((count,p))<rate
        assert hashlib.sha256(mask.tobytes()).hexdigest()==r[part+'_mask_sha256']
        assert abs(float(r['realized_'+part+'_full_rate'])-float(mask.mean()))<1e-14
base={(int(r['openml_id']),int(r['split_seed']),r['config_id']):r for r in original if float(r['train_missing_rate'])==0}
base.update({(int(r['openml_id']),int(r['split_seed']),r['config_id']):r for r in cat if float(r['missing_rate'])==0})
for r in cat+mech:
    d,seed=int(r['openml_id']),int(r['split_seed']);i=seeds.index(seed)
    assert int(r['mask_seed'])==CFG['missingness']['mask_seeds'][i] and int(r['model_seed'])==CFG['model_seeds'][i]
    assert r['data_sha256']==metadata[d]['sha256']
    for metric in ['balanced_accuracy','macro_f1','accuracy']:
        assert math.isfinite(float(r[metric])) and 0<=float(r[metric])<=1
    if int(metadata[d]['n_classes'])==2:assert 0<=float(r['roc_auc'])<=1
    else:assert not r['roc_auc']
    if r.get('row_origin')=='clean_reused':
        ref=base[d,seed,r['config_id']]
        for metric in ['balanced_accuracy','macro_f1','accuracy','roc_auc']:
            assert (not r[metric] and not ref[metric]) or abs(float(r[metric])-float(ref[metric]))<1e-14
assert sum(r['row_origin']=='clean_reused' for r in mech)==180
combined=original+cat
for file,source,group_keys,rate_key in [('catboost_summary_by_dataset.csv',combined,['openml_id','config_id'],'train_missing_rate'),
                                     ('mechanism_summary_by_dataset.csv',mech,['mechanism','openml_id','config_id'],'missing_rate')]:
    for r in read(OUT/file):
        selected=[x for x in source if all(x[k]==r[k] for k in group_keys) and float(x.get('missing_rate') or x[rate_key])==float(r['missing_rate'])]
        values=[float(x['balanced_accuracy']) for x in selected]
        assert len(values)==int(r['n'])==5
        assert abs(st.mean(values)-float(r['balanced_accuracy_mean']))<1e-12
        assert abs(st.stdev(values)-float(r['balanced_accuracy_std']))<1e-12
mi={(r['mechanism'],r['openml_id'],r['split_seed'],r['config_id'],r['missing_rate']):r for r in mech}
for r in read(OUT/'mechanism_paired_results.csv'):
    key=r['openml_id'],r['split_seed'],r['config_id'],r['missing_rate']
    assert abs(float(r['delta_balanced_accuracy'])-(float(mi['mar_like',*key]['balanced_accuracy'])-float(mi['mcar_anchor',*key]['balanced_accuracy'])))<1e-12
preprocessing=read(OUT/'preprocessing_paired_results.csv')
assert len(preprocessing)==240
for r in preprocessing:
    key=r['mechanism'],r['openml_id'],r['split_seed']
    treatment=mi[*key,r['config_id'],r['missing_rate']]
    reference=mi[*key,'tabpfn_native',r['missing_rate']]
    assert abs(float(r['preprocessing_delta_ba'])-(float(treatment['balanced_accuracy'])-float(reference['balanced_accuracy'])))<1e-12
jobs=[json.loads(p.read_text()) for p in (OUT/'jobs').glob('*.json')]
expected_jobs={('catboost',d,i,r,5,'original_mcar') for d in EXT['catboost']['dataset_ids'] for i in range(5) for r in rates}
expected_jobs|={('mechanism',d,i,r,m,mechanism) for d in EXT['mechanism']['dataset_ids'] for i in range(5)
                for r in [.1,.3,.5] for m in range(6) for mechanism in EXT['mechanism']['mechanisms']}
assert len(jobs)==700 and {tuple(j['job']) for j in jobs}==expected_jobs
assert all(j['status']=='success' and j['extension_sha256']==EHASH for j in jobs)
for j in jobs:
    if j['result']['config_id']=='catboost_native':
        params=j['model_params']
        assert params['iterations']==100 and params['depth']==6 and params['nan_mode']=='Min' and params['task_type']=='CPU'
        assert params['random_seed']==CFG['model_seeds'][j['job'][2]]
assert json.loads((OUT/'pipeline_exit.json').read_text())['exit_code']==0
v=json.loads((OUT/'verification.json').read_text())
assert hashlib.sha256((ROOT/'results/raw_results.csv').read_bytes()).hexdigest()==v['main_raw_sha256']
v.update(independent_45_driver_and_mask_conditions_verified=True,independent_160_original_mcar_masks_verified=True,
         independent_700_jobs_and_scores_verified=True,independent_summaries_and_paired_differences_verified=True,
         independent_clean_reuse_verified=True,independent_240_preprocessing_pairs_verified=True)
(OUT/'verification.json').write_text(json.dumps(v,indent=2),encoding='utf-8')
print(json.dumps(v,indent=2))
