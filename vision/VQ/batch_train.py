import sys
import os
import argparse
sys.path.append('{}{}'.format(os.path.dirname(os.path.abspath(__file__)), '/../'))
import random
import numpy as np
import torch
from train import is_need_train, PlusTrainer
from experiment_registry import load_experiment_config, resolve_experiment_name

parser = argparse.ArgumentParser(description='Train the selected experiments.')
parser.add_argument('run_names', nargs='+')
parser.add_argument('--smoke-test', action='store_true',
                    help='Run one optimizer step per run in a temporary directory, then clean up.')
parser.add_argument('--run', type=int, help='Only train this repetition (one-based).')
args = parser.parse_args()

EXP_ROOT_PATH = '{}{}'.format(os.path.dirname(os.path.abspath(__file__)), '/exp')
sys.path.append(EXP_ROOT_PATH)
EXP_NAME_LIST = [resolve_experiment_name(name) for name in args.run_names]
# EXP_NUM_LIST = [str(i) for i in range(1, 21)]
if __name__ == '__main__':
    print(f'Experiment names: {EXP_NAME_LIST}')
    for exp_name in EXP_NAME_LIST:
        exp_path = os.path.join(EXP_ROOT_PATH, exp_name)
        os.chdir(exp_path)
        print(f'Exp path: {exp_path}')
        config = load_experiment_config(exp_name)
        base = config
        runs = range(1, base.get('num_repeats', 20) + 1)
        if args.run is not None and args.run not in runs:
            parser.error(f'Run must be between 1 and {len(runs)}')
        for run in ([args.run] if args.run else [1] if args.smoke_test else runs):
            config = base.copy()
            if base.get('random_split_seed') is not None:
                config['random_split_seed'] = base['random_split_seed'] + run
            if 'initialization_seed' in base:
                seed = base['initialization_seed'] + run
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
            print(f"Run {run}, split seed {config.get('random_split_seed')}")
            if args.smoke_test:
                from smoke_train import smoke_train_step
                smoke_train_step(config, exp_name)
                continue
            sub_exp_path = os.path.join(exp_path, str(run))
            os.makedirs(sub_exp_path, exist_ok=True)
            print(f'Sub-Exp path: {sub_exp_path}')
            os.chdir(sub_exp_path)
            if is_need_train(config):
                trainer = PlusTrainer(config)
                trainer.train()
            os.chdir(exp_path)
