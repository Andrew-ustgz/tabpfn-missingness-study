"""Exploratory dataset-level exact paired tests; standard library only."""
import csv
import hashlib
import itertools
import json
from collections import defaultdict
from math import comb
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results' / 'significance'
MODELS = ['tabpfn_native', 'xgb_native', 'rf_median', 'catboost_native']
NAMES = {'tabpfn_native': 'TabPFN', 'xgb_native': 'XGBoost', 'rf_median': 'RF', 'catboost_native': 'CatBoost', 'tabpfn_median': '中位数插补', 'tabpfn_median_indicator': '插补加指示器'}


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def exact_signed_rank(differences):
    # Round only to resolve arithmetic noise in zero/tie detection.
    nonzero = [round(d, 12) for d in differences if round(d, 12) != 0]
    if not nonzero:
        return 1.0, 0.0, 0.0, 0
    order = sorted(range(len(nonzero)), key=lambda i: abs(nonzero[i]))
    ranks = [0.] * len(nonzero)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and abs(nonzero[order[j]]) == abs(nonzero[order[i]]):
            j += 1
        for k in order[i:j]:
            ranks[k] = (i + 1 + j) / 2
        i = j
    total = sum(ranks)
    positive = sum(r for d, r in zip(nonzero, ranks) if d > 0)
    observed = abs(positive - total / 2)
    extreme = sum(abs(sum(r * s for r, s in zip(ranks, signs)) - total / 2) >= observed - 1e-10
                  for signs in itertools.product((0, 1), repeat=len(nonzero)))
    return extreme / (2 ** len(nonzero)), min(positive, total - positive), (2 * positive - total) / total, len(nonzero)


def holm(ps):
    result = [0.] * len(ps)
    running = 0.
    for rank, i in enumerate(sorted(range(len(ps)), key=ps.__getitem__)):
        running = max(running, min(1., ps[i] * (len(ps) - rank)))
        result[i] = running
    return result


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    assert exact_signed_rank([1] * 8)[0] == 2 / 256
    assert exact_signed_rank([0] * 8)[0] == 1
    assert exact_signed_rank([-1, 1])[0] == 1
    assert exact_signed_rank([0, 1, 2])[0] == .5
    assert holm([.01, .04, .03]) == [.03, .06, .06]
    sources = [ROOT / 'results/raw_results.csv', ROOT / 'results/extensions/catboost_raw_results.csv']
    scores, seeds, hashes = {}, defaultdict(set), {}
    for path in sources:
        for row in read(path):
            assert row['status'] == 'success'
            rate = float(row.get('train_missing_rate') or row['missing_rate'])
            if row.get('test_missing_rate'):
                assert float(row['test_missing_rate']) == rate
            dataset, split = int(row['openml_id']), int(row['split_seed'])
            key = (dataset, split, rate, row['config_id'])
            assert key not in scores, key
            scores[key] = float(row['balanced_accuracy'])
            seeds[dataset].add(split)
            identity = (row['data_sha256'], int(row['mask_seed']), int(row['model_seed']))
            shared_key = (dataset, split, rate)
            assert shared_key not in hashes or hashes[shared_key] == identity
            hashes[shared_key] = identity
    assert len(scores) == 960 and len(seeds) == 8
    assert all(s == {11, 22, 33, 44, 55} for s in seeds.values())
    names = {int(r['openml_id']): r['dataset'] for r in read(ROOT / 'results/cases/all_dataset_ranking.csv')}
    tests, paired = [], []

    def compare(family, label, rate, effect):
        values = [mean(effect(dataset, split) for split in sorted(seeds[dataset])) for dataset in sorted(seeds)]
        p, statistic, rbc, effective_n = exact_signed_rank(values)
        pos = sum(round(v, 12) > 0 for v in values)
        neg = sum(round(v, 12) < 0 for v in values)
        sign_p = min(1., 2 * sum(comb(effective_n, k) for k in range(min(pos, neg) + 1)) / 2 ** effective_n) if effective_n else 1.
        test_id = f'{family}_{label}_{rate:g}'
        tests.append(dict(test_id=test_id, family=family, contrast=label, missing_rate=rate,
                          n_datasets=8, n_nonzero=effective_n, mean_delta=mean(values), median_delta=median(values),
                          positive=pos, tied=8-pos-neg, negative=neg, statistic=statistic,
                          rank_biserial=rbc, p_exact=p, sign_p_sensitivity=sign_p))
        for dataset, value in zip(sorted(seeds), values):
            paired.append(dict(test_id=test_id, openml_id=dataset, dataset=names[dataset], delta=value))

    def score(d, s, r, model):
        return scores[d, s, r, model]

    for rate in (0., .1, .3, .5):
        for model in MODELS[1:]:
            compare('performance', model, rate, lambda d,s:100*(score(d,s,rate,'tabpfn_native')-score(d,s,rate,model)))
    for rate in (.1, .3, .5):
        for model in MODELS[1:]:
            # Positive means TabPFN has a larger relative loss from its own clean baseline.
            compare('relative_degradation', model, rate,
                    lambda d,s:100*((1-score(d,s,rate,'tabpfn_native')/score(d,s,0.,'tabpfn_native'))-(1-score(d,s,rate,model)/score(d,s,0.,model))))
    contrasts = [('median_vs_native','tabpfn_median','tabpfn_native'),
                 ('indicator_vs_native','tabpfn_median_indicator','tabpfn_native'),
                 ('indicator_vs_median','tabpfn_median_indicator','tabpfn_median')]
    for rate in (.1,.3,.5):
        for label, left, right in contrasts:
            compare('preprocessing', label, rate, lambda d,s:100*(score(d,s,rate,left)-score(d,s,rate,right)))
    assert len(tests) == 30
    for family in {r['family'] for r in tests}:
        group = [r for r in tests if r['family'] == family]
        for row, p in zip(group, holm([r['p_exact'] for r in group])):
            row['p_holm_family'] = p
    for row, p in zip(tests, holm([r['p_exact'] for r in tests])):
        row['p_holm_all30'] = p
    OUT.mkdir(exist_ok=True)
    write_csv(OUT / 'tests.csv', tests)
    write_csv(OUT / 'dataset_paired_differences.csv', paired)
    audit = dict(status='ANALYZED', source_rows=len(scores), tests=len(tests), paired_differences=len(paired),
                 source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                 method='two-sided exact signed-rank sign enumeration; zeros discarded; tied absolute differences assigned average ranks; deltas rounded to 12 decimal places for ranks only',
                 correction='Holm within performance(12), relative_degradation(9), preprocessing(9); also Holm across all 30',
                 scope='post-hoc exploratory; dataset is analysis unit; five overlapping repeated holdouts averaged within dataset; sign-test p-values are unadjusted sensitivity checks',
                 fallacy_checks='11/11 reviewed; selection/generalization, post-hoc multiplicity and causal attribution limits documented in report')
    (OUT / 'analysis_metadata.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
    print('family | contrast | rate | mean_delta | wins/ties/losses | p | Holm_family | Holm_all30')
    for r in tests:
        print(f"{r['family']} | {r['contrast']} | {r['missing_rate']:g} | {r['mean_delta']:+.4f} | {r['positive']}/{r['tied']}/{r['negative']} | {r['p_exact']:.6f} | {r['p_holm_family']:.6f} | {r['p_holm_all30']:.6f}")


if __name__ == '__main__':
    main()
