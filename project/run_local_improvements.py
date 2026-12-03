"""Local, validation-selected TabPFN pilot. See 本机改进试跑协议.md."""
import os
os.environ.setdefault('TABPFN_DISABLE_TELEMETRY', '1')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
import csv
import gc
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results' / 'local_pilot_20261120'
PREPS = ('native', 'median', 'indicator')


def choose_threshold(y, probabilities):
    from sklearn.metrics import balanced_accuracy_score
    candidates = np.round(np.arange(.05, .951, .01), 2)
    scores = [balanced_accuracy_score(y, probabilities >= threshold) for threshold in candidates]
    return float(min(zip(candidates, scores), key=lambda pair: (-pair[1], abs(pair[0]-.5), pair[0]))[0])


def choose_preprocessing(y, predictions):
    from sklearn.metrics import balanced_accuracy_score
    return max(PREPS, key=lambda name: balanced_accuracy_score(y, np.argmax(predictions[name], axis=1)))


def augment_context(x, rate, seed):
    result = x.copy()
    result[np.random.default_rng(seed).random(x.shape) < rate] = np.nan
    return result


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics(y, p, threshold=None):
    from sklearn.metrics import balanced_accuracy_score, accuracy_score, f1_score, roc_auc_score, recall_score
    predicted = (p[:, 1] >= threshold).astype(int) if threshold is not None else np.argmax(p, axis=1)
    return {'balanced_accuracy': float(balanced_accuracy_score(y, predicted)),
            'macro_f1': float(f1_score(y, predicted, average='macro', zero_division=0)),
            'accuracy': float(accuracy_score(y, predicted)),
            'roc_auc': float(roc_auc_score(y, p[:, 1])) if p.shape[1] == 2 else None,
            'class_recalls': recall_score(y, predicted, labels=np.arange(p.shape[1]), average=None, zero_division=0).tolist()}


def main():
    import torch
    from sklearn.model_selection import train_test_split
    from tabpfn import TabPFNClassifier
    import run_experiments as original
    config = original.CONFIG
    checkpoint = ROOT / config['models']['tabpfn']['params']['model_path']
    assert digest(checkpoint) == config['models']['tabpfn']['checkpoint_sha256']
    assert torch.cuda.is_available() and torch.version.cuda == '12.4'
    expected = {'torch': '2.5.1+cu124', 'tabpfn': '2.2.1', 'numpy': '2.1.3', 'scikit-learn': '1.6.1', 'scipy': '1.15.3'}
    assert all(metadata.version(name) == version for name, version in expected.items())
    signature = {p.name: digest(p) for p in [Path(__file__), ROOT/'本机改进试跑协议.md', ROOT/'run_experiments.py', ROOT/'configs/experiment.json']}
    OUT.mkdir(parents=True, exist_ok=True)
    env_path = OUT / 'environment.json'
    environment = {'python': sys.version, 'executable': sys.executable, 'packages': expected,
                   'device': torch.cuda.get_device_name(), 'cuda': torch.version.cuda,
                   'checkpoint_sha256': digest(checkpoint), 'source_hashes': signature}
    if env_path.exists():
        assert json.loads(env_path.read_text(encoding='utf-8'))['source_hashes'] == signature
    env_path.write_text(json.dumps(environment, ensure_ascii=False, indent=2), encoding='utf-8')
    torch.set_num_threads(4)
    warm = torch.ones((32,32),device='cuda'); warm @ warm; torch.cuda.synchronize()
    del warm
    all_rows = []
    for dataset in (1510, 1049, 54):
        train, test, ytrain, ytest, utrain, utest = original.split_data(dataset, 0)
        ids = np.arange(len(ytrain))
        fitting, validation = train_test_split(ids, test_size=.25, random_state=10011, stratify=ytrain)
        assert len(np.intersect1d(fitting, validation)) == 0
        for train_rate in (.5, .1):
            case = f'{dataset}_train{int(train_rate*100)}_test50'
            folder = OUT / case
            folder.mkdir(exist_ok=True)
            completed = folder/'result.json'
            if completed.exists():
                all_rows.extend(json.loads(completed.read_text(encoding='utf-8'))['rows'])
                continue
            context = train.copy(); context[utrain < train_rate] = np.nan
            target = test.copy(); target[utest < .5] = np.nan
            inner_x = context[fitting]
            val_x = train[validation].copy(); val_x[utrain[validation] < .5] = np.nan
            logs = []

            def predict(name, a, ya, b, prep='native', estimators=4, extra=0.):
                cached = folder/f'{name}.npz'
                if cached.exists():
                    with np.load(cached) as saved:
                        p = saved['p']; elapsed = float(saved['elapsed']); peak = int(saved['peak'])
                else:
                    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
                    start = time.perf_counter()
                    aa = augment_context(a, extra, 20261120+dataset) if extra else a
                    kind = {'native':'native_nan','median':'median','indicator':'median_all_indicators'}[prep]
                    aa, bb = original.preprocess(aa, b, kind)
                    model = TabPFNClassifier(device='cuda', n_estimators=estimators, fit_mode='low_memory',
                                             n_jobs=1, random_state=101, model_path=checkpoint)
                    model.fit(aa, ya)
                    assert np.array_equal(model.classes_, np.arange(len(np.unique(ytrain))))
                    p = np.asarray(model.predict_proba(bb))
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter()-start
                    peak = torch.cuda.max_memory_allocated()
                    del model, aa, bb
                    gc.collect(); torch.cuda.empty_cache()
                    np.savez_compressed(cached, p=p, elapsed=elapsed, peak=peak)
                assert p.shape == (len(b),len(np.unique(ytrain)))
                assert np.isfinite(p).all() and (p >= 0).all() and np.allclose(p.sum(1),1,atol=1e-5)
                logs.append({'name':name,'seconds':elapsed,'peak_allocated_bytes':peak})
                return p

            val_predictions = {prep: predict(f'val_{prep}', inner_x, ytrain[fitting], val_x, prep=prep) for prep in PREPS}
            selection = choose_preprocessing(ytrain[validation], val_predictions)
            threshold = choose_threshold(ytrain[validation], val_predictions['native'][:,1]) if len(np.unique(ytrain)) == 2 else None
            # Fix the selection before any outer test prediction is computed.
            decisions = {'selected_preprocessing':selection, 'threshold':threshold,
                         'validation_scores':{p:metrics(ytrain[validation],pred)['balanced_accuracy'] for p,pred in val_predictions.items()},
                         'inner_fitting_indices':fitting.tolist(), 'inner_validation_indices':validation.tolist()}
            (folder/'selection.json').write_text(json.dumps(decisions, indent=2), encoding='utf-8')
            test_predictions = {prep:predict(f'test_{prep}',context,ytrain,target,prep=prep) for prep in PREPS}
            extra1 = predict('test_extra25',context,ytrain,target,extra=.25)
            extra2 = predict('test_extra50',context,ytrain,target,extra=.5)
            ensemble = (test_predictions['native']+extra1+extra2)/3
            compute_control = predict('test_native12',context,ytrain,target,estimators=12)
            values = {'native':test_predictions['native'], 'selected_preprocessing':test_predictions[selection],
                      'median':test_predictions['median'], 'indicator':test_predictions['indicator'],
                      'context_ensemble':ensemble, 'native_12_estimators':compute_control}
            if threshold is not None:
                values['threshold_tuned'] = test_predictions['native']
            rows = []
            for method, p in values.items():
                row = {'case':case,'openml_id':dataset,'split_seed':11,'train_missing_rate':train_rate,
                       'test_missing_rate':.5,'method':method, 'selected_preprocessing':selection,
                       'threshold':threshold if method=='threshold_tuned' else None,
                       **metrics(ytest,p,threshold if method=='threshold_tuned' else None)}
                rows.append(row)
            np.savez_compressed(folder/'predictions.npz', ytest=ytest, validation_labels=ytrain[validation],
                                validation_native=val_predictions['native'], **values)
            result = {'rows':rows,'calls':logs,'selection':decisions,'status':'success'}
            completed.write_text(json.dumps(result,indent=2),encoding='utf-8')
            all_rows.extend(rows)
            baseline = rows[0]['balanced_accuracy']
            print(json.dumps({'case':case,'native_ba':round(baseline,4),
                  'deltas_pp':{r['method']:round(100*(r['balanced_accuracy']-baseline),3) for r in rows},
                  'gpu_peak_MiB':round(max(v['peak_allocated_bytes'] for v in logs)/2**20)},ensure_ascii=True),flush=True)
    assert len(all_rows)==40
    with (OUT/'results.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(all_rows[0]))
        writer.writeheader();writer.writerows(all_rows)
    (OUT/'completion.json').write_text(json.dumps({'status':'success','cases':6,'rows':len(all_rows)},indent=2),encoding='utf-8')
    print('Pilot complete: 6 cases, 40 method results.',flush=True)


if __name__=='__main__':
    try:
        main()
    except Exception as error:
        OUT.mkdir(parents=True,exist_ok=True)
        (OUT/'failure.json').write_text(json.dumps({'type':type(error).__name__,'message':str(error)},indent=2),encoding='utf-8')
        raise
