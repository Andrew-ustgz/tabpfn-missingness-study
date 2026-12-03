"""Run the frozen MCAR protocol. Execute from the project directory."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ.setdefault('TABPFN_DISABLE_TELEMETRY', '1')
os.environ.setdefault('MPLBACKEND', 'Agg')
ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
CONFIG = json.loads(Path('configs/experiment.json').read_text(encoding='utf-8'))
CONFIG_HASH = hashlib.sha256(Path('configs/experiment.json').read_bytes()).hexdigest()


def manifest():
    with open(CONFIG['dataset_manifest'], encoding='utf-8', newline='') as f:
        return {int(r['openml_id']): r for r in csv.DictReader(f)}


def load_data(dataset_id):
    import numpy as np
    from scipy.io import arff
    from sklearn.preprocessing import LabelEncoder
    entry = manifest()[dataset_id]
    path = Path(f'data/raw/openml_{dataset_id}.arff')
    assert hashlib.sha256(path.read_bytes()).hexdigest() == entry['sha256']
    data, _ = arff.loadarff(path)
    names = [n for n in data.dtype.names if n != entry['target']]
    x = np.column_stack([data[n] for n in names]).astype(np.float64)
    encoder = LabelEncoder()
    y = encoder.fit_transform(data[entry['target']])
    assert x.shape == (int(entry['n_samples']), int(entry['n_features']))
    assert np.isfinite(x).all() and len(encoder.classes_) == int(entry['n_classes'])
    return x, y, [str(v.decode() if isinstance(v, bytes) else v) for v in encoder.classes_]


def split_data(dataset_id, index):
    import numpy as np
    from sklearn.model_selection import train_test_split
    x, y, labels = load_data(dataset_id)
    seed = CONFIG['split']['seeds'][index]
    mask_seed = CONFIG['missingness']['mask_seeds'][index]
    path = Path(f'results/inputs/{dataset_id}_{seed}.npz')
    path.parent.mkdir(parents=True, exist_ok=True)
    train, test = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=seed)
    uniforms = [np.random.Generator(np.random.PCG64(np.random.SeedSequence(
        [dataset_id, seed, mask_seed, partition]))).random(x[indices].shape)
        for partition, indices in enumerate([train, test])]
    assert len(np.intersect1d(train, test)) == 0
    if not path.exists():
        np.savez_compressed(path, train=train, test=test, u_train=uniforms[0], u_test=uniforms[1],
                            labels=labels, config_sha256=CONFIG_HASH)
    else:
        with np.load(path) as saved:
            assert str(saved['config_sha256']) == CONFIG_HASH
            for name, expected in zip(['train', 'test', 'u_train', 'u_test'], [train, test, *uniforms]):
                assert np.array_equal(saved[name], expected)
    return x[train], x[test], y[train], y[test], *uniforms


def preprocess(train, test, method):
    import numpy as np
    from sklearn.impute import SimpleImputer
    if method == 'native_nan':
        return train, test
    imputer = SimpleImputer(strategy='median', keep_empty_features=True)
    a, b = imputer.fit_transform(train), imputer.transform(test)
    if method == 'median_all_indicators':
        a, b = np.column_stack([a, np.isnan(train)]), np.column_stack([b, np.isnan(test)])
    return a, b


def evaluate(task):
    import numpy as np
    import torch
    from sklearn.metrics import balanced_accuracy_score, f1_score, accuracy_score, roc_auc_score
    dataset_id, index, rate, config_index = task
    spec = CONFIG['model_configs'][config_index]
    a, b, ya, yb, ua, ub = split_data(dataset_id, index)
    a, b = a.copy(), b.copy()
    a[ua < rate], b[ub < rate] = np.nan, np.nan
    model_spec = CONFIG['models'][spec['model']]
    params = dict(model_spec['params'])
    params['random_state'] = CONFIG['model_seeds'][index]
    uses_cuda = spec['model'] == 'tabpfn'
    if uses_cuda:
        from tabpfn import TabPFNClassifier
        assert torch.cuda.is_available(), 'CUDA unavailable'
        # Exclude CUDA context initialization from the timing.
        warm = torch.ones((32, 32), device='cuda')
        warm @ warm
        torch.cuda.synchronize()
        model = TabPFNClassifier(**params)
    elif spec['model'] == 'random_forest':
        from sklearn.ensemble import RandomForestClassifier
        model = RandomForestClassifier(**params)
    else:
        from xgboost import XGBClassifier
        params['objective'] = model_spec['binary_objective' if len(np.unique(ya)) == 2 else 'multiclass_objective']
        model = XGBClassifier(**params)
    def stamp():
        if uses_cuda:
            torch.cuda.synchronize()
        return time.perf_counter()
    t0 = stamp()
    a, b = preprocess(a, b, spec['preprocessing'])
    t1 = stamp()
    model.fit(a, ya)
    t2 = stamp()
    probabilities = model.predict_proba(b)
    t3 = stamp()
    assert probabilities.shape == (len(yb), len(model.classes_))
    assert np.isfinite(probabilities).all() and np.allclose(probabilities.sum(axis=1), 1, atol=1e-4)
    pred = model.classes_[np.argmax(probabilities, axis=1)]
    result = {
        'balanced_accuracy': float(balanced_accuracy_score(yb, pred)),
        'macro_f1': float(f1_score(yb, pred, average='macro', zero_division=0)),
        'accuracy': float(accuracy_score(yb, pred)),
        'roc_auc': float(roc_auc_score(yb, probabilities[:, list(model.classes_).index(1)])) if len(model.classes_) == 2 else None,
        'preprocess_seconds': t1-t0, 'fit_seconds': t2-t1, 'predict_seconds': t3-t2,
        'realized_train_missing_rate': float(np.isnan(a[:, :int(manifest()[dataset_id]['n_features'])]).mean()) if spec['preprocessing']=='native_nan' else float((ua < rate).mean()),
        'realized_test_missing_rate': float((ub < rate).mean()), 'status': 'success',
        'error_type': '', 'error_message': ''}
    params_path = Path(f'results/model_params/{dataset_id}_{index}_{spec["id"]}.json')
    params_path.parent.mkdir(parents=True, exist_ok=True)
    params_path.write_text(json.dumps(model.get_params(), default=str, indent=2), encoding='utf-8')
    return result


def result_path(task):
    dataset_id, index, rate, config_index = task
    return Path(f'results/tasks/{CONFIG_HASH[:12]}/{dataset_id}_{index}_{int(rate*100)}_{config_index}.json')


def run(stage):
    ids = CONFIG['development_dataset_ids'] if stage == 'development' else CONFIG['main_dataset_ids']
    indices = CONFIG['split']['development_seed_indices'] if stage == 'development' else range(5)
    tasks = [(d, i, r, m) for d in ids for i in indices for r in CONFIG['missingness']['rates'] for m in range(5)]
    for count, task in enumerate(tasks, 1):
        path = result_path(task)
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        task_arg = json.dumps(task)
        try:
            outcome = subprocess.run([sys.executable, __file__, '--task', task_arg],
                capture_output=True, text=True, timeout=CONFIG['execution']['timeout_seconds_per_fit_predict'])
            if not path.exists():
                result = {'status': 'failed', 'error_type': 'WorkerExit', 'error_message': outcome.stderr[-6000:]}
                path.write_text(json.dumps({'task': task, 'config_sha256': CONFIG_HASH, **result}, indent=2))
            log = path.with_suffix('.log')
            log.write_text(outcome.stdout + outcome.stderr, encoding='utf-8')
        except subprocess.TimeoutExpired:
            path.write_text(json.dumps({'task': task, 'config_sha256': CONFIG_HASH, 'status': 'timeout',
                'error_type': 'TimeoutExpired', 'error_message': '600 second worker budget exceeded'}, indent=2))
        if count % 10 == 0 or count == len(tasks):
            print(f'{stage}: {count}/{len(tasks)} tasks processed', flush=True)
    export_results()
    selected = [json.loads(result_path(t).read_text()) for t in tasks]
    statuses = {s: sum(r['status'] == s for r in selected) for s in ['success','failed','timeout']}
    print(json.dumps({'stage': stage, 'counts': statuses}), flush=True)
    if statuses['success'] != len(tasks):
        raise SystemExit('Some tasks failed; inspect task logs before continuing.')


def export_results():
    rows = []
    entries = manifest()
    for path in sorted(Path(f'results/tasks/{CONFIG_HASH[:12]}').glob('*.json')):
        r = json.loads(path.read_text())
        assert r['config_sha256'] == CONFIG_HASH
        d, i, rate, m = r.pop('task')
        r.update(protocol_version=CONFIG['protocol_version'], experiment='main', openml_id=d,
                 data_sha256=entries[d]['sha256'], split_seed=CONFIG['split']['seeds'][i],
                 mask_seed=CONFIG['missingness']['mask_seeds'][i], model_seed=CONFIG['model_seeds'][i],
                 train_missing_rate=rate, test_missing_rate=rate, config_id=CONFIG['model_configs'][m]['id'])
        rows.append(r)
    path = Path(CONFIG['results']['file'])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=CONFIG['results']['required_columns'])
        writer.writeheader()
        writer.writerows(rows)


def self_check():
    import numpy as np
    import torch
    import importlib.metadata as md
    # Includes a wholly missing column and deliberately different test values.
    a = np.array([[1., np.nan], [3., np.nan]])
    b = np.array([[np.nan, 99.]])
    aa, bb = preprocess(a, b, 'median_all_indicators')
    assert aa.shape == (2,4) and bb.shape == (1,4)
    assert bb[0].tolist() == [2.,99.,1.,0.]
    assert aa[:,1].tolist() == [0.,0.]
    for d in CONFIG['main_dataset_ids']:
        *_, ua, ub = split_data(d, 0)
        assert np.all((ua < .1) <= (ua < .3)) and not np.array_equal(ua, ub)
    model = CONFIG['models']['tabpfn']
    assert hashlib.sha256((Path('models')/model['checkpoint_file']).read_bytes()).hexdigest() == model['checkpoint_sha256']
    assert torch.cuda.is_available(), 'CUDA unavailable'
    packages = {n: md.version(n) for n in ['torch','tabpfn','scikit-learn','xgboost','numpy','pandas','scipy']}
    for name, package in [('tabpfn','tabpfn'),('random_forest','scikit-learn'),('xgboost','xgboost')]:
        assert packages[package] == CONFIG['models'][name]['package_version']
    assert sys.version_info[:3] == (3,12,5)
    snapshot = {'packages':packages,'python':sys.version,'gpu':torch.cuda.get_device_name(0),
                'vram_bytes':torch.cuda.get_device_properties(0).total_memory,'cuda':torch.version.cuda,
                'host':os.uname().nodename if hasattr(os,'uname') else os.environ.get('COMPUTERNAME'),
                'config_sha256':CONFIG_HASH,'self_check':'passed'}
    Path('results').mkdir(exist_ok=True)
    Path('results/environment_hpc.json').write_text(json.dumps(snapshot,indent=2),encoding='utf-8')
    print(json.dumps(snapshot,indent=2),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['check','development','main','export'])
    parser.add_argument('--task')
    args = parser.parse_args()
    if args.task:
        task = json.loads(args.task)
        path = result_path(task)
        try:
            outcome = evaluate(task)
        except Exception as e:
            import traceback
            traceback.print_exc()
            outcome = {'status':'failed','error_type':type(e).__name__,'error_message':str(e)}
        path.parent.mkdir(parents=True,exist_ok=True)
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps({'task':task,'config_sha256':CONFIG_HASH,**outcome},indent=2),encoding='utf-8')
        temporary.replace(path)
    elif args.stage == 'check':
        self_check()
    elif args.stage == 'export':
        export_results()
    elif args.stage:
        run(args.stage)
    else:
        parser.error('--stage or --task required')
