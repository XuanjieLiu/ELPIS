"""Paired icon adaptation evaluation for Table 2, after statistic_batch.py."""
import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.append(str(Path(__file__).resolve().parents[1]))
from experiment_registry import load_experiment_config, resolve_experiment_name
from train_align import AlignTrain
from synthData.SynthImgsDataset import init_test_online_synth_dataloaders_paired


def selected_runs(folder):
    records = json.loads((folder / 'all_results_details.json').read_text())
    checkpoints = dict(item.split(': ') for item in records['ckpts'])
    for item in records['Train_record_accuracy']:
        name, value = item.split(': ')
        if float(value) > 0.4:
            yield name, folder / name.split('_')[-1] / f'checkpoint_{checkpoints[name]}.pt'


@torch.no_grad()
def extract_features(model, loader):
    # Every adapter uses the same frozen DINO encoder and paired scenes.
    features, labels, icons = [], [], []
    for batch in loader:
        a, b, c, la, lb, lc, obj = model.databatch2imgs(batch)
        features.extend(model.model_vision(x) for x in (a, b, c))
        labels.extend(np.concatenate((la, lb, lc)))
        icons.extend(list(obj)*3)
    return features, labels, icons


@torch.no_grad()
def evaluate(model, data):
    features, labels, icons = data
    model.model_proj.eval()
    codes = torch.cat([model.vq_layer(model.model_proj(x))[0] for x in features])
    preds = model.embs2label(codes)
    hits = np.asarray(preds) == np.asarray(labels)

    def accuracy_by(group):
        group = np.asarray(group)
        return {str(value): float(hits[group == value].mean()) for value in np.unique(group)}

    counts = dict(sorted(Counter(map(int, labels)).items()))
    return dict(label_acc=accuracy_by(list(map(float, labels))), obj_acc=accuracy_by(icons),
                overall_acc=float(hits.mean())), counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', nargs='?', default='icon_alignment')
    parser.add_argument('--samples', type=int, default=2048)
    parser.add_argument('--seed', type=int, default=0, help='Seed for a new set of paired scenes')
    parser.add_argument('--run', type=int, help='Evaluate a single retained run')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--reference-codes', type=Path,
                        help='Frozen integer prototypes for legacy adapters trained with another base')
    args = parser.parse_args()
    if args.samples < 1 or ((args.run is not None or args.samples != 2048) and not args.output):
        parser.error('Use positive sample counts and provide --output for a partial evaluation.')
    name = resolve_experiment_name(args.experiment, 'LM_align')
    folder = Path(__file__).resolve().parent / 'exp' / name
    runs = {k: p for k, p in selected_runs(folder)
            if args.run is None or k == f'exp_{args.run}'}
    if not runs:
        parser.error('No requested run meets the training accuracy threshold.')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    loaders = init_test_online_synth_dataloaders_paired(args.samples)
    config = load_experiment_config(name, 'LM_align', 'config')
    model = AlignTrain(config, init_loaders=False)
    if config['vision_model'] != 'dino':
        parser.error('Paired feature reuse requires the frozen DINO encoder.')
    if args.reference_codes:
        reference = json.loads(args.reference_codes.read_text())
        bank = torch.tensor(reference['integer_embeddings'], dtype=torch.float32)[model.codes]
        target = model.vq_layer.embeddings.weight
        if bank.shape != target.shape or len(bank.unique(dim=0)) != len(bank):
            parser.error('Invalid reference embeddings for the selected codebook.')
        # This evaluation only decodes icons. The addition network is not used.
        with torch.no_grad():
            target.copy_(bank)
    data = [extract_features(model, loader) for loader in loaders]
    result = {'seed': args.seed, 'integer_prototypes': model.vq_layer.embeddings.weight.tolist()}
    for run, path in runs.items():
        model.load_model(str(path))
        for split, split_data in zip(('val', 'ood'), data):
            metrics, counts = evaluate(model, split_data)
            for metric, value in metrics.items():
                result.setdefault(f'{split}_{metric}', {})[run] = value
            if counts != result.setdefault(f'{split}_n_label_counts_all', counts):
                raise ValueError('Label counts changed across runs')
            result[f'{split}_n_label_ratios_all'] = {k: v / sum(counts.values()) for k,v in counts.items()}
        if result['val_n_label_counts_all'] != result['ood_n_label_counts_all']:
            raise ValueError('Seen and unseen labels disagree')
        print(run, result['val_overall_acc'][run], result['ood_overall_acc'][run])
    output = args.output or folder / 'eval_results.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
