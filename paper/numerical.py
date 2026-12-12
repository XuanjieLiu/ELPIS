"""Recompute the matched experiments from query-level records (standard library only)."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from deduction import path_closure

HERE = Path(__file__).resolve().parent
DATA = HERE / 'results'
PAIRS = {(a, b) for a in range(21) for b in range(21-a)}
RUNS = range(1, 21)
MAIN = ['dots_elpis_train_30pct', 'dots_no_symmetry_train_30pct',
        'dots_recon_train_30pct', 'dots_ceiling_matched']
LAWS = {'order_a': ('A',), 'order_b': ('B',), 'main': ('A', 'B'),
        'mixed': ('Mixed',), 'all': ('A', 'B', 'Mixed')}
METRICS = ['addition', 'interpolation', 'orderliness', 'subtraction', 'unresolved']


def check(condition, message):
    if not condition:
        raise ValueError(message)


def write(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def load(name, root=None, sweep=False):
    if root is None:
        path = DATA / (name + ('-sweep.json' if sweep else '.json'))
        records = json.loads(path.read_text())
    else:
        folder = root / name / 'PIPELINE_EVAL'
        if sweep:
            records = json.loads((folder / 'addition_sweep.json').read_text())
        else:
            records = [json.loads((folder / f'run_{i:02d}.json').read_text()) for i in RUNS]
    check([r['run'] for r in records] == list(RUNS), f'Missing or duplicate runs for {name}')
    return records


def score(rows, pairs, ids=None, scale=1):
    check(len(rows) == len(pairs) and {(a, b) for a, b, _, _ in rows} == pairs,
          'Duplicate or mismatched test queries')
    if ids is not None:
        check(all((a+b) % scale == 0 and target == ids[(a+b)//scale]
                  for a,b,pred,target in rows), 'Incorrect encoded target')
    return sum(pred == target for a,b,pred,target in rows) / len(rows)


def deduce(train, laws=('A', 'B')):
    closed = path_closure({pair: sum(pair) for pair in train}, laws)
    check(all(k in PAIRS and sum(k) == v for k, v in closed.items()), 'Invalid deduced entry')
    return PAIRS - closed.keys()


def sweep_curves(out, root=None):
    scores, coverage, splits = [], [], []
    reference, previous = {}, defaultdict(set)
    index = {}
    if root is None:
        with (DATA/'sweep-checkpoints.csv').open(newline='') as stream:
            for row in csv.DictReader(stream):
                key = row['experiment'], int(row['run'])
                check(key not in index, f'Duplicate sweep checkpoint: {key}')
                index[key] = row
    for pct in range(10, 100, 10):
        neural = [load(f'dots_{model}_train_{pct}pct', root, True)
                  for model in ('elpis', 'no_symmetry')]
        acc, deduction = [[], []], []
        for run, pair in enumerate(zip(*neural), 1):
            train = set(map(tuple, pair[0]['observed']))
            test = PAIRS - train
            check(previous[run] <= train <= PAIRS and len(train) == 231*pct//100,
                  f'Unexpected training split for run {run}, {pct}%')
            previous[run] = train
            unknown = deduce(train)
            deduction.append(100*(len(test)-len(unknown))/len(test))
            for j, record in enumerate(pair):
                check(record['split_seed'] == 20251005+run and record['train_ratio'] == pct/100
                      and set(map(tuple, record['observed'])) == train, 'Unpaired runs')
                if root is None:
                    model = ('elpis', 'no_symmetry')[j]
                    entry = index.pop((f'dots_{model}_train_{pct}pct', run))
                    check(all(entry[k] == str(record[k]) for k in ('checkpoint', 'checkpoint_sha256', 'split_seed')),
                          f'Mismatched sweep checkpoint for {model}, {pct}%, run {run}')
                acc[j].append(100*score(record['predictions_addition'], test))
            if pct == 30:
                reference[run] = (train, unknown, pair)
            splits.append(dict(train_pct=pct, run=run, observed=len(train), heldout=len(test),
                               deduced=len(test)-len(unknown), elpis_pct=acc[0][-1],
                               no_symmetry_pct=acc[1][-1], deduction_pct=deduction[-1]))
        scores.append(dict(train_pct=pct, elpis_mean_pct=mean(acc[0]), elpis_sd_pp=stdev(acc[0]),
                           no_symmetry_mean_pct=mean(acc[1]), no_symmetry_sd_pp=stdev(acc[1])))
        coverage.append(dict(train_pct=pct, closure_mean_pct=mean(deduction), closure_sd_pp=stdev(deduction)))
    check(not index, 'Unexpected rows in sweep checkpoint index')
    write(out/'addition-generalization.csv', scores)
    write(out/'addition-closure.csv', coverage)
    write(out/'figure2-runs.csv', splits)
    print('Fig. 2B at 30% (ELPIS, without symmetry, deduction):',
          *(f'{v:.1f}%' for v in (scores[2]['elpis_mean_pct'], scores[2]['no_symmetry_mean_pct'],
                                   coverage[2]['closure_mean_pct'])))
    return reference


def orderliness(points):
    # Test both directions. An adjacent point must be uniquely nearest among
    # all points still ahead of the current one in the chosen direction.
    good = 0
    for path in (points, points[::-1]):
        for i, (x, y) in enumerate(path[:-1]):
            ds = [(x-u)**2 + (y-v)**2 for u, v in path[i+1:]]
            good += all(ds[0] < other for other in ds[1:])
    return good / (2*(len(points)-1))


def matched_row(record, seen, unknown):
    held = PAIRS - seen
    run = record['run']
    check(record['split_seed'] == 20251005+run and set(map(tuple, record['observed'])) == seen
          and set(map(tuple, record['heldout'])) == held, f'Unmatched split at run {run}')
    # Doubled coordinates avoid floating point round-off during deduplication.
    probes = {(2*a+d, 2*b-d) for a, b in seen for d in (-1, 1)
              if 0 < 2*a+d < 40 and 0 < 2*b-d < 40}
    ids = record['integer_code_ids']
    addition = record['predictions_addition']
    acc = score(addition, held, ids)
    interp = score(record['predictions_interpolation_train_neighbors'], probes, ids, 2)
    unresolved = score([r for r in addition if tuple(r[:2]) in unknown], unknown, ids)
    ordered = orderliness(record['integer_embeddings'])
    check(acc == record['heldout_hard'] and interp == record['interpolation_train_neighbors_hard']
          and ordered == record['orderliness'], f'Metric mismatch at run {run}')
    check(record['head_epoch'] == 20000 and record['subtraction_total'] == 79, 'Incomplete head')
    return dict(run=run, addition=acc, interpolation=interp, interpolation_n=len(probes),
                orderliness=ordered, subtraction=record['subtraction_correct']/79,
                unresolved=unresolved, unresolved_n=len(unknown))


def summarize(name, rows, fields):
    summary = {'experiment': name}
    for key in fields:
        values = [r[key] for r in rows]
        summary[key] = mean(values)
        summary[key+'_sd'] = stdev(values)
    return summary


def matched_tables(out, root=None):
    ref = sweep_curves(out, root)
    check(sum(len(x[1]) for x in ref.values()) == 540, 'Unexpected unresolved set size')
    detailed, tables, laws = [], [], []
    with (out/'map-data.tex').open('w') as tex:
        for index, name in enumerate(MAIN):
            records = load(name, root)
            rows = []
            for r in records:
                seen, unknown, sweep = ref[r['run']]
                if index < 2:
                    other = sweep[index]
                    check(all(r[k] == other[k] for k in ('checkpoint_sha256','predictions_addition')),
                          f'Fig. 2 and Table 1 differ: {name}, run {r["run"]}')
                rows.append(matched_row(r, seen, unknown))
            tables.append(summarize(name, rows, METRICS))
            detailed.extend(dict(experiment=name, **r) for r in rows)
            label, color = [('ELPIS','elpis'), ('Without symmetry','without'),
                            ('Reconstruction only','recon'), ('Full-data ceiling','ceiling')][index]
            r = records[0]
            levels = ','.join(f'{x:.8f}' for x, in sorted(r['codebook']))
            points = ','.join(f'{x:.8f}/{y:.8f}' for x, y in r['integer_embeddings'])
            print(r'\codemap' + ''.join('{'+s+'}' for s in
                  (f'{3.8*index:.2f}',label,color,levels,points)), file=tex)
    write(out/'table1.csv', tables)
    write(out/'table1-runs.csv', detailed)
    for r in tables:
        print('Table 1', r['experiment'], *(f"{r[k]:.4f} ± {r[k+'_sd']:.4f}" for k in METRICS[:4]))
    rows_all = []
    for group, rules in LAWS.items():
        name = 'dots_ablation_'+group
        rows = []
        for r in load(name, root):
            seen, unknown, _ = ref[r['run']]
            row = matched_row(r, seen, unknown)
            # Common A+B mask for A.7. In A.8 each rule gets its own closure.
            own = unknown if group == 'main' else deduce(seen, rules)
            row['deduction'] = (162-len(own))/162
            rows.append(row)
        rows_all.extend(dict(experiment=name, **r) for r in rows)
        laws.append(summarize(name, rows, METRICS+['deduction']))
    write(out/'ablation-runs.csv', rows_all)
    write(out/'table-a7.csv', [{k:v for k,v in r.items() if not k.startswith('deduction')} for r in laws])
    write(out/'table-a8.csv', [{k:r[k] for k in ('experiment','deduction','deduction_sd')} for r in laws])
    print('A.7–8, 540 shared unresolved cases. Main ELPIS and refit:',
          *(f"{r['unresolved']:.1%}" for r in (tables[0], laws[2])))
