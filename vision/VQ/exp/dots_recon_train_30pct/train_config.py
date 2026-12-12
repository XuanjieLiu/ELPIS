from pathlib import Path
from runpy import run_path

base = Path(__file__).resolve().parents[1] / 'dots_no_symmetry_train_30pct'
CONFIG = run_path(str(base / 'train_config.py'))['CONFIG']
CONFIG.update(initialization_seed=2026120800, is_save_img=False,
              plus_by_embedding=False, plus_by_zcode=False,
              operator_latent_weight=0., operator_image_weight=0.,
              symmetry_weight=0., operator_vq_weight=0.)
CONFIG['eval_config']['optimal_checkpoint_finding_config'].update(keys=['loss_ED'], iter_after=0.1)
