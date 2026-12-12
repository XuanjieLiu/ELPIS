from pathlib import Path
from runpy import run_path

base = Path(__file__).resolve().parents[1] / 'dots_elpis_train_30pct'
CONFIG = run_path(str(base / 'other_tasks_config.py'))['CONFIG']
CONFIG[0]["initialization_seed"] = 2026121100
