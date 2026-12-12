"""Evaluate preselected parity models on CPU. Pass --run SEED CHECKPOINT once per run."""
import argparse
import csv
import hashlib
import os
from collections import Counter, defaultdict
from pathlib import Path
import runpy
import sys


def hash_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def verify_training_manifest(path, expected_pairs):
    with path.open(newline='') as stream:
        records = list(csv.DictReader(stream))
    submitted = [(int(r['a']), int(r['b'])) for r in records]
    if len(submitted) != 68 or set(submitted) != set(expected_pairs):
        raise ValueError('Training manifest differs from the Appendix A.11 parity control')


def score_outputs(seed, checkpoint, all_pairs, observed, closure, prototype_codes, outputs):
    occupants = defaultdict(list)
    for count, code in enumerate(prototype_codes):
        occupants[code].append(count)
    rows = []
    partition = Counter()
    outcomes = Counter()
    exact = Counter()
    collision_queries = 0
    shared_predicted_codes = 0
    for (a, b), prediction in zip(all_pairs, outputs):
        target = a + b
        ordinary_code = prototype_codes[target]
        group = 'observed' if (a, b) in observed else 'forced' if (a, b) in closure else 'ambiguous'
        partition[group] += 1
        ordinary_hit = prediction == ordinary_code
        exact[group] += ordinary_hit
        candidates = occupants.get(prediction, [])
        alt = alt_code = alt_hit = target_collision = outcome = ''
        if group == 'ambiguous':
            assert a % 2 == b % 2 == 1
            alt = target - 2
            alt_code = prototype_codes[alt]
            target_collision = int(alt_code == ordinary_code)
            collision_queries += target_collision
            shared_predicted_codes += len(candidates) > 1
            alt_hit = int(prediction == alt_code)
            if ordinary_hit and alt_hit:
                outcome = 'both_same_code'
            elif ordinary_hit:
                outcome = 'ordinary_only'
            elif alt_hit:
                outcome = 'no_carry_only'
            elif candidates:
                outcome = 'other_familiar'
            else:
                outcome = 'unoccupied'
            outcomes[outcome] += 1
        rows.append(dict(seed=seed, checkpoint=checkpoint.name, a=a, b=b, group=group,
                         ordinary=target, no_carry=alt, predicted_code=prediction,
                         ordinary_code=ordinary_code, no_carry_code=alt_code,
                         exact_ordinary=int(ordinary_hit), exact_no_carry=alt_hit,
                         target_code_collision=target_collision, ambiguous_outcome=outcome,
                         predicted_count_candidates='|'.join(map(str, candidates))))
    assert partition == {'observed': 68, 'forced': 108, 'ambiguous': 55}
    assert sum(outcomes.values()) == 55
    summary = dict(seed=seed, checkpoint=checkpoint.name, checkpoint_sha256=hash_file(checkpoint),
                   distinct_prototype_codes=len(occupants), observed_n=68,
                   observed_correct=exact['observed'], forced_n=108, forced_correct=exact['forced'],
                   ambiguous_n=55, target_code_collisions=collision_queries,
                   ambiguous_predictions_with_multiple_labels=shared_predicted_codes)
    for key in ('ordinary_only','no_carry_only','both_same_code','other_familiar','unoccupied'):
        summary[key] = outcomes[key]
    return rows, summary


def write_table(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def read_split(root):
    import torch
    import numpy as np
    from PIL import Image

    images = {}
    hashes = {}
    splits = {}
    for name in ("train", "test_1", "test_2"):
        pairs = set()
        for path in sorted((root / name).iterdir()):
            a, b = map(int, path.name.split("-")[:2])
            assert (a, b) not in pairs
            pairs.add((a, b))
            for position, number in zip("abc", (a, b, a + b)):
                with Image.open(path / f"{position}-{number}.png") as img:
                    rgb = np.asarray(img.convert("RGB"))
                digest = hashlib.sha256(rgb.tobytes()).digest()
                prior_digest = hashes.setdefault(number, digest)
                assert prior_digest == digest
                images[number] = rgb
        splits[name] = pairs
    assert len(hashes) == len(set(hashes.values())) == 21
    train = splits["train"]
    held_out = splits["test_1"] | splits["test_2"]
    assert len(train) == 68 and len(held_out) == 163 and not (train & held_out)
    assert train | held_out == {(a, b) for a in range(21) for b in range(21 - a)}
    ordered = np.stack([images[n] for n in range(21)])
    tensor = torch.from_numpy(ordered).permute(0, 3, 1, 2).contiguous().float() / 255.0
    return tensor, train, sorted(held_out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--vision-root', type=Path, default=Path(__file__).resolve().parents[1] / 'vision')
    parser.add_argument('--run', nargs=2, action='append', required=True, metavar=('SEED','CHECKPOINT'))
    parser.add_argument('--train-pairs', type=Path)
    parser.add_argument('--config', type=Path, help='Defaults to the dots_elpis model configuration')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    import torch
    sys.path[:0] = [str(args.vision_root.resolve() / 'VQ'),
                    str(args.vision_root.resolve())]
    from deduction import path_closure
    from parity import comparison_splits
    from VQVAE import VQVAE

    full, fixed, observed = comparison_splits()
    closure = path_closure(observed)
    assert len(set(closure) - set(observed)) == 108
    assert all(full[pair] == value for pair, value in closure.items())
    assert set(full) - set(closure) == {(a,b) for a,b in full if a % 2 and b % 2}
    if args.train_pairs:
        verify_training_manifest(args.train_pairs, observed)
    image_dir = args.vision_root / 'dataset/single_style_pairs(0,20)_tripleSet'
    images, source_train, _ = read_split(image_dir)
    assert set(fixed) == set(source_train)
    config_path = args.config or args.vision_root / 'VQ/exp/dots_elpis/train_config.py'
    model = VQVAE(runpy.run_path(str(config_path))['CONFIG']).cpu().eval()
    pairs = sorted(full)
    a, b = torch.tensor(pairs).T
    predictions, summaries = [], []
    seeds = set()
    with torch.inference_mode():
        for seed, name in args.run:
            if seed in seeds:
                raise ValueError(f'Duplicate seed {seed}')
            seeds.add(seed)
            path = Path(name)
            model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
            codes = model.batch_encode_to_z(images)[0]
            ids = model.find_indices(codes, False).reshape(-1).long().tolist()
            computed = model.plus(codes[a], codes[b])[0]
            outputs = model.find_indices(computed, False).reshape(-1).long().tolist()
            assert len(ids) == 21 and len(outputs) == len(pairs) == 231
            entries, summary = score_outputs(seed, path, pairs, observed, closure, ids, outputs)
            predictions.extend(entries)
            summaries.append(summary)
    args.out.mkdir(parents=True, exist_ok=True)
    write_table(args.out / 'predictions.csv', predictions)
    write_table(args.out / 'summary.csv', summaries)


if __name__ == '__main__':
    main()
