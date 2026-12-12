# Reproducing the numerical experiments

Run commands from `ELPIS/vision` in an environment with the required dependencies.
Use a CUDA GPU for training and the smoke checks.

## 1. Environment

The reference environment uses Python 3.10.14, PyTorch 2.4.0+cu121 and
torchvision 0.19.0+cu121. Additional dependencies are listed in
[requirements.txt](requirements.txt).

Create a conda environment and install the dependencies:

```bash
conda create -y -n elpis python=3.10.14
conda activate elpis
python -m pip install torch==2.4.0 torchvision==0.19.0 \
  --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
export MPLBACKEND=Agg
```

W&B is disabled by default; online logging is optional and uses externally
configured credentials.

## 2. Data and assets

The [dataset manifest](reproduction/datasets.txt) lists the 14 included directories.
Paths are derived from each configuration's location.
The repository includes the dataset. Check it with
`python reproduction/data_bundle.py verify`. For optional generation or
extraction from a separate data bundle, see [DATA.md](DATA.md).

- The main experiments draw random partitions of the 231 ordered dot-array
  pairs. At 30%, 69 pairs are observed and 162 are held out.
- The additional visual formats have separate fixed splits.
- Blue-dot subtraction uses 152 training and 79 held-out pairs.
- Icon images are generated online with the bundled emoji font.

On first use, the DINO loader downloads the official ViT-S/8 weights and caches
them under the PyTorch Hub cache (`TORCH_HOME` controls its location). Subsequent
runs reuse the cached file. For offline use, prepopulate the cache on a connected
machine or call `load_dino_vit_s8(checkpoint_path=...)` with a local checkpoint.
The official download URL and pinned SHA-256 prefix are in
[`loader_dino.py`](LM_align/loader_dino.py).

The [icon configuration](LM_align/exp/icon_alignment/config.py) first looks
for `VQ/exp/dots_elpis/1/checkpoint_48000.pt` and falls back to the bundled
example under `LM_align/checkpoints/vqsps/`. Change the experiment and
checkpoint fields together to train with another numerical model. The
[asset manifest](reproduction/lm_align_assets.txt) lists both the bundled
example and the font.

## 3. Fast execution checks

A check of one addition minibatch requires no trained checkpoint:

```bash
python VQ/batch_train.py dots_elpis_train_30pct --smoke-test
```

It runs one loss calculation, backward pass and Adam update, checks finite values and
changed parameters, and removes its temporary outputs. To check all eight dataset
representatives:

```bash
bash reproduction/smoke_train.sh
```

A subtraction check needs addition repetition 1's selected checkpoint and training
record:

```bash
python VQ/batch_other_task_eval.py dots_elpis_train_30pct --smoke-test
```

It performs one training and one evaluation minibatch in a temporary directory;
the supplied pretrained inputs are retained.

## 4. Addition, subtraction and evaluation

### One matched repetition

Use an initially empty run directory. Each of the following commands depends
on the preceding one. They train one visual model, fit one subtraction
readout and evaluate both.

```bash
name=dots_elpis_train_30pct
python VQ/batch_train.py "$name" --run 1
python VQ/batch_other_task_eval.py "$name" --run 1
python VQ/eval_pipeline.py "$name" --run 1
```

The per-run result is `VQ/exp/dots_elpis_train_30pct/PIPELINE_EVAL/run_01.json`.
Omit `--run` to process all 20 repetitions and produce the group summaries.
A full matched run has 50,001 visual updates and 20,001 readout epochs.
Training can resume from the saved state. Both batch trainers recreate Adam
on restart.

### Complete sweep, matched models and ablations

Run the following stages in order in Bash. The two 30% sweep groups are
reused directly for Table 1. The five ablations are separate refits. The
commands cover 25 visual groups with 20 repetitions each and can take
substantial GPU time. You can distribute training over groups and repetitions.
Once all required checkpoints exist, run the evaluation commands without
`--run` to produce complete outputs.

```bash
python VQ/batch_train.py $(cat reproduction/fig2b_runs.txt)
python VQ/batch_train.py dots_recon_train_30pct dots_ceiling_matched \
  dots_ablation_order_a dots_ablation_order_b dots_ablation_main dots_ablation_mixed dots_ablation_all
python VQ/batch_other_task_eval.py $(cat reproduction/matched_runs.txt)
python VQ/eval_pipeline.py --addition-sweep $(cat reproduction/fig2b_runs.txt)
python VQ/eval_pipeline.py $(cat reproduction/matched_runs.txt)
python ../paper/reproduce.py --exp-root VQ/exp --out ../paper/output/retrained
python ../paper/figures/plot_interpolation.py --results VQ/exp \
  --output ../paper/output/retrained/interpolation-trajectories.pdf
```

Re-evaluation uses the same seeded split as training. `--addition-sweep`
writes `PIPELINE_EVAL/addition_sweep.json`. Matched evaluation scores
each pair by exact code equality, writes per-query predictions, measures
orderliness and checks the final subtraction readout against its log. With
`--exp-root` the analysis script processes only the new dot-array groups.
The split seeds reproduce the same test items. New network initializations
and hardware can change the learned models.

### Checkpoint selection

Models and logs live in `VQ/exp/<group>/<run>/`. Keep `Train_record.txt`
and the numbered `checkpoint_<epoch>.pt` files. A local
`specific_checkpoint.txt` with an integer epoch overrides automatic
selection. The subtraction readout lives in `<run>/1/`. The matched
training and evaluation stages use the same visual checkpoint selection
rule. The original sweep can be checked by adding
`--checkpoint-index ../paper/results/sweep-checkpoints.csv` to the
`--addition-sweep` command when the original snapshots are available.
This verifies their hashes and will reject freshly trained snapshots.

### Other visual patterns

```bash
python VQ/batch_train.py $(cat reproduction/pattern_runs.txt)
python VQ/batch_other_task_eval.py $(cat reproduction/pattern_runs.txt)
python VQ/eval_pipeline.py $(cat reproduction/pattern_runs.txt)
```

The fixed-format pipeline writes `all_results.json`, `all_results_details.json`
and `all_results_summary.json` under each group's `PIPELINE_EVAL/`. See the
[field mapping](../paper/README.md#other-visual-patterns) and
[experiment index](EXPERIMENTS.md#other-visual-patterns).

## 5. Icon adaptation

```bash
python LM_align/batch_train.py icon_alignment
python LM_align/statistic_batch.py icon_alignment
python LM_align/evaler.py icon_alignment --seed 0
```

Training produces 20 adapters and their training and validation records.
`statistic_batch.py` selects the highest training accuracy after epoch 0 for
each run and writes `all_results_details.json` in `LM_align/exp/icon_alignment/`.
`evaler.py` retains runs above 0.40 at the selected epoch, generates paired
seen and unseen layouts and writes `eval_results.json`. The frozen DINO
features are reused across all selected adapters. For a small test use
`--run N --samples 128 --output /path/to/partial.json` with a retained run.

Always keep the numerical base fixed when training and evaluating an
adapter. Newly saved adapters include the associated ordered prototypes
and loading checks them. For the original paper adapters only, the following
command decodes against their archived numerical prototypes. It requires
the original adapter files and their selection records. Fresh layouts have a
different random draw from the archived evaluation.

```bash
python LM_align/evaler.py icon_alignment --seed 0 \
  --reference-codes ../paper/results/icon-prototypes.json \
  --output ../paper/output/icon-resampled.json
```

To reproduce the published table without checkpoints use
`python ../paper/reproduce.py`. See [icon results](../paper/README.md#icons)
for the differences between the training logs and paired test scores.
