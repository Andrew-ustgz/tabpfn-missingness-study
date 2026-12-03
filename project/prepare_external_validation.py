"""Fetch fixed OpenML candidates and validate data before any model scoring."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import requests
import numpy as np
from scipy.io import arff
from sklearn.preprocessing import LabelEncoder

ROOT=Path(__file__).resolve().parent
DEST=ROOT/'data/external_validation'
CANDIDATES={1464:'blood-transfusion-service-center',1467:'climate-model-simulation-crashes',1462:'banknote-authentication',60:'waveform-5000'}


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    DEST.mkdir(parents=True,exist_ok=True)
    previously_scored=set()
    for path in (ROOT/'results').rglob('*.csv'):
        if 'external_validation' in str(path):continue
        with path.open(encoding='utf-8-sig',newline='') as f:
            reader=csv.DictReader(f)
            if 'openml_id' in (reader.fieldnames or []) and any('balanced_accuracy' in col or col=='delta_ba_mean' for col in reader.fieldnames):
                for row in reader:
                    try:previously_scored.add(int(row['openml_id']))
                    except (ValueError,KeyError):pass
    assert not previously_scored.intersection(CANDIDATES)
    manifest=[]
    for dataset,expected_name in CANDIDATES.items():
        sources={}
        for kind,url in [('description',f'https://www.openml.org/api/v1/json/data/{dataset}'),('features',f'https://www.openml.org/api/v1/json/data/features/{dataset}')]:
            path=DEST/f'{dataset}_{kind}.json'
            if not path.exists():
                response=requests.get(url,timeout=50);response.raise_for_status();response.json();path.write_bytes(response.content)
            sources[kind]=json.loads(path.read_text(encoding='utf-8'))
        description=sources['description']['data_set_description']
        assert description['name'].lower()==expected_name.lower() and int(description['version'])==1
        target=description['default_target_attribute'];assert ',' not in target
        path=DEST/f'openml_{dataset}.arff'
        if not path.exists():
            response=requests.get(description['url'],timeout=60);response.raise_for_status();path.write_bytes(response.content)
        data,_=arff.loadarff(path)
        features=sources['features']['data_features']['feature']
        excluded={target}
        for feature in features:
            if str(feature.get('is_ignore','false')).lower()=='true' or str(feature.get('is_row_identifier','false')).lower()=='true':excluded.add(feature['name'])
        if dataset==1467:
            # Official description identifies columns 1/2 as study/run IDs.
            assert data.dtype.names[:2]==('V1','V2')
            excluded.update(('V1','V2'))
        columns=[name for name in data.dtype.names if name not in excluded]
        x=np.column_stack([data[name] for name in columns]).astype(np.float64)
        encoder=LabelEncoder();y=encoder.fit_transform(data[target])
        assert np.isfinite(x).all() and 2<=len(encoder.classes_)<=10
        counts=np.bincount(y);assert counts.min()>=20
        labels=[label.decode() if isinstance(label,bytes) else str(label) for label in encoder.classes_]
        row={'openml_id':dataset,'name':expected_name,'version':1,'target':target,'n_samples':len(y),'n_features':x.shape[1],
             'n_classes':len(counts),'class_counts':counts.tolist(),'labels':labels,'columns':columns,'excluded_columns':sorted(excluded-{target}),
             'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'source_url':description['url'],'reference_url':f'https://www.openml.org/d/{dataset}'}
        manifest.append(row)
        print(json.dumps({k:row[k] for k in ('openml_id','name','n_samples','n_features','class_counts','excluded_columns')},ensure_ascii=False),flush=True)
    (DEST/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    (DEST/'selection_audit.json').write_text(json.dumps({'previously_scored_ids':sorted(previously_scored),'fixed_new_ids':list(CANDIDATES),'overlap':[]},indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
