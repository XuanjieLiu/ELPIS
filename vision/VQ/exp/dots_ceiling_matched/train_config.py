from pathlib import Path
from runpy import run_path

base = Path(__file__).resolve().parents[1] / 'dots_full_data'
CONFIG = run_path(str(base / 'train_config.py'))['CONFIG']
CONFIG['eval_config'] = {
    'pipeline_result_path': 'PIPELINE_EVAL',
    'matched_pairs': {'ratio': 0.3, 'seed': 20251005},
    'optimal_checkpoint_finding_config': {
        'record_name': 'Train_record.txt',
        'keys': ['plus_recon', 'plus_z', 'loss_oper', 'loss_ED'],
        'iter_after': 0.3,
    },
}
