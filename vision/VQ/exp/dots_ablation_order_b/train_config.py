from pathlib import Path
from runpy import run_path

base = Path(__file__).resolve().parents[1] / 'dots_elpis_train_30pct'
CONFIG = run_path(str(base / 'train_config.py'))['CONFIG']
# Use the explicit switches read by PlusTrainer.associative_loss.
CONFIG.update(initialization_seed=2026121100, is_save_img=False, is_full_symm=False,
              is_symm1=False, is_symm2=True, is_assoc=False)
