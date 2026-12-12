# Visual numerical reasoning

To check the paper results without training, run `python paper/reproduce.py`
from the repository root. To train models, use this directory as the working
directory and follow the [reproduction guide](REPRODUCING.md).

- [Experiment index](EXPERIMENTS.md) identifies the configurations used in each comparison.
- [Data and checksums](DATA.md) covers the bundled fixed images and online generation.
- [Configuration reference](CONFIGURATION.md) covers training parameters and loss terms.

## Run one check

After [environment setup](REPRODUCING.md#1-environment), run one optimizer
update on a CUDA device. Temporary outputs are removed automatically.

```bash
python VQ/batch_train.py dots_elpis_train_30pct --smoke-test
```

## Main entry points

| Path | Purpose |
| --- | --- |
| `VQ/exp/<experiment>/` | Training and subtraction configurations |
| `VQ/batch_train.py` | Train the visual model |
| `VQ/batch_other_task_eval.py` | Train a subtraction readout on the frozen representation |
| `VQ/eval_pipeline.py --addition-sweep` | Score held-out ordered pairs at each training fraction |
| `VQ/eval_pipeline.py` | Evaluate matched models, symmetry ablations or additional visual patterns |
| `LM_align/batch_train.py` | Train icon adapters |
| `LM_align/statistic_batch.py` | Select epochs and report training-time metrics |
| `LM_align/evaler.py` | Evaluate retained adapters on paired layouts |
| `reproduction/` | Experiment lists, data manifests and generation tools |
