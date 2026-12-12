"""Rebuild the reported statistics without a GPU or private checkpoints."""
import argparse
import csv
import json
import shutil
from collections import Counter, defaultdict
from statistics import mean, pstdev, stdev
from pathlib import Path

from deduction import path_closure
from numerical import DATA, HERE, PAIRS, check, matched_tables, summarize, write
from parity import comparison_splits


def read(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def patterns(out):
    groups = defaultdict(list)
    for r in read(DATA/'visual-patterns.csv'):
        groups[r['experiment']].append(r)
    check(len(groups) == 16, 'Expected four conditions per visual pattern')
    rows = []
    for name, runs in groups.items():
        check([int(x['run']) for x in runs] == list(range(1,21)), f'Incomplete group: {name}')
        keys = list(runs[0])[3:]
        values = [{k:float(r[k]) for k in keys} for r in runs]
        rows.append(summarize(name, values, keys))
    write(out/'tables-a3-a6.csv', rows)
    print('A.3–A.6: 16 conditions, 320 runs')


def icons(out):
    # Table A.1 uses the recorded validation scores at the selected epoch.
    records = json.loads((DATA/'icon-records.json').read_text())
    log = {k: dict(x.split(': ') for x in v) for k,v in records.items()}
    runs = []
    for i in range(1,21):
        name = f'exp_{i}'
        train = float(log['Train_record_accuracy'][name])
        runs.append(dict(run=name, epoch=log['ckpts'][name], train=train,
                         seen=float(log['Val_record_accuracy'][name]),
                         unseen=float(log['Val_ood_record_accuracy'][name]), retained=train>0.4))
    write(out/'table-a1.csv', runs)
    # Table 2 re-evaluates those adapters on a common set of paired layouts.
    retained = [r['run'] for r in runs if r['retained']]
    paired = json.loads((DATA/'icon-paired.json').read_text())
    check(len(retained)==10 and paired['val_n_label_counts_all'] == paired['ood_n_label_counts_all'],
          'Inconsistent icon layouts or retained runs')
    rows = []
    for split, group in [('val', 'seen'),('ood', 'unseen')]:
        scores = paired[split+'_label_acc']
        overall = paired[split+'_overall_acc']
        check(set(scores) == set(overall) == set(retained), 'Incorrect set of adapters')
        counts = paired[split+'_n_label_counts_all']
        total = sum(counts.values())
        check(total == 2048 * 3, 'Incomplete paired layouts')
        for run, accuracy in overall.items():
            correct = sum(scores[run][str(float(k))] * count for k, count in counts.items())
            check(abs(correct/total - accuracy) < 1e-10, f'Inconsistent count accuracy: {run}, {split}')
        for label in range(11):
            values = [scores[k][str(float(label))] if label else overall[k] for k in retained]
            rows.append(dict(group=group, number=label or 'overall', mean=mean(values), sd=pstdev(values)))
        print('Table 2', group, f'{mean(overall.values()):.1%} ± {pstdev(overall.values()):.1%}')
    freq = paired['val_n_label_ratios_all']
    for label in range(11):
        value = freq[str(label)] if label else sum(p*p for p in freq.values())
        rows.append(dict(group='random', number=label or 'overall', mean=value, sd=''))
    write(out/'table2.csv', rows)


def music(out):
    folder = HERE.parent/'music/experiments/transition/results/final_1119/source_csv'
    curves, table = [], []
    for keys in (3, 6):
        for split in ('ood','val'):
            path, = folder.glob(f'major_sax_val{keys}_transition_{split}_*.csv')
            records = read(path)
            for method in ('symm0.2', 'nosymm'):
                raw = [r for r in records if method in r['model_id']]
                # The archived plot used every matching row. The table used the
                # last checkpoint per directory and collapsed exact metric duplicates.
                last = {r['model_id'].split('/')[0]:r for r in raw}
                unique = list({tuple(float(x) for k,x in r.items() if k!='model_id'):r
                               for r in last.values()}.values())
                for domain in ('x','z'):
                    for step in range(5):
                        col = f'future_pred_acc_{domain}_{step}'
                        def point(rows):
                            values = [float(r[col]) for r in rows]
                            return dict(keys=keys, split=split, method=method, domain=domain,
                                        step=step+1, rows=len(rows), mean=mean(values), sd=stdev(values))
                        curves.append(point(raw))
                        if domain == 'x':
                            table.append(point(unique))
    write(out/'figure5-and-b1.csv', curves)
    write(out/'table3.csv', table)
    print('Table 3, OOD rows by key count and method:',
          [(r['keys'],r['method'],r['rows']) for r in table if r['split']=='ood' and r['step']==1])


def parity(out):
    full, fixed, control = comparison_splits()
    check({(int(r['a']),int(r['b'])):int(r['result']) for r in read(DATA/'parity-train.csv')} == control,
          'Parity training manifest disagrees with constructed split')
    closed = path_closure(control)
    check(path_closure(fixed) == full and len(closed) == 176 and
          PAIRS-closed.keys() == {(a,b) for a,b in PAIRS if a%2 and b%2}, 'Parity closure mismatch')
    groups = defaultdict(list)
    for r in read(DATA/'parity-predictions.csv'):
        groups[int(r['seed'])].append(r)
    summary = {int(r['seed']):r for r in read(DATA/'parity-summary.csv')}
    check(set(groups)==set(summary)==set(range(2027,2047)), 'Incomplete parity runs')
    result = []
    for seed, rows in groups.items():
        pairs = {(int(r['a']),int(r['b'])) for r in rows}
        ids = {int(r['ordinary']):int(r['ordinary_code']) for r in rows}
        check(pairs==PAIRS and len(rows)==231 and len(set(ids.values()))==21, 'Incomplete parity table')
        counts = Counter()
        for r in rows:
            pair = int(r['a']),int(r['b'])
            group = 'observed' if pair in control else 'forced' if pair in closed else 'ambiguous'
            s, pred = sum(pair), int(r['predicted_code'])
            check(group==r['group'] and ids[s]==int(r['ordinary_code']), 'Mismatched parity query')
            counts[group] += int(pred==ids[s])
            if group=='ambiguous':
                counts['no_carry'] += int(pred==ids[s-2])
                counts['minus_one'] += int(pred==ids[s-1])
                counts['plus_one'] += int(pred==ids.get(s+1))
                counts['unoccupied'] += int(pred not in ids.values())
        for k,ref in [('observed','observed_correct'),('forced','forced_correct'),
                      ('ambiguous','ordinary_only'),('no_carry','no_carry_only')]:
            check(counts[k] == int(summary[seed][ref]), f'Inconsistent parity scores at {seed}')
        result.append(dict(seed=seed, **counts))
    write(out/'parity-counts.csv', result)
    print('A.11, matches out of 1,100 odd–odd queries:',
          {k:sum(r[k] for r in result) for k in ('ambiguous','no_carry','minus_one','plus_one','unoccupied')})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=HERE/'output')
    parser.add_argument('--exp-root', type=Path,
                        help='Use a complete new sweep, Table 1 and ablations from vision/VQ/exp')
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    matched_tables(out, args.exp_root)
    for path in (HERE/'figures').glob('*.tex'):
        shutil.copyfile(path, out/path.name)
    if args.exp_root is None:
        patterns(out)
        icons(out)
        music(out)
        parity(out)
    print('Wrote',out)


if __name__ == '__main__':
    main()
