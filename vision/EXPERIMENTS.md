# Visual experiment index

All paths are relative to `vision/`. Each group under `VQ/exp/` has a
`train_config.py` and an `other_tasks_config.py`. Repetitions are numbered
1 through 20. The [run guide](REPRODUCING.md) gives the commands.

## Fig. 2B and Table 1

[Fig. 2B groups](reproduction/fig2b_runs.txt) cover two models at nine
training fractions from 10% to 90%. Each repetition shuffles all 231 ordered
pairs with seed `20251005 + run`. Fractions use progressively longer prefixes
of the same ordering, rounding the training count down. Both models and the
rule-based baseline share each split. Only the remaining pairs are scored.

| Table 1 and Fig. 3 | Training configuration | Pairs used for training |
| --- | --- | ---: |
| ELPIS | [dots_elpis_train_30pct](VQ/exp/dots_elpis_train_30pct/train_config.py) | 69 |
| Without symmetry | [dots_no_symmetry_train_30pct](VQ/exp/dots_no_symmetry_train_30pct/train_config.py) | 69 |
| Reconstruction only | [dots_recon_train_30pct](VQ/exp/dots_recon_train_30pct/train_config.py) | 69 |
| Full-data ceiling | [dots_ceiling_matched](VQ/exp/dots_ceiling_matched/train_config.py) | 231 |

The first two rows reuse Fig. 2B's 30% models. All rows use the same 162
addition queries per run. The full-data model has already seen them. All four
use the same distinct interpolation queries adjacent to the 69 training pairs.
We train one subtraction head per model on the fixed 152/79 subtraction split.

## Symmetry ablations

Tables A.7 and A.8 share the 20 main-text splits. For Table A.7 we refit all
five models with matched initializations, including A+B. This explains why its
accuracy can differ from the original ELPIS in Table 1.

| Identity | Configuration |
| --- | --- |
| Order A | [dots_ablation_order_a](VQ/exp/dots_ablation_order_a/train_config.py) |
| Order B | [dots_ablation_order_b](VQ/exp/dots_ablation_order_b/train_config.py) |
| A+B | [dots_ablation_main](VQ/exp/dots_ablation_main/train_config.py) |
| Mixed | [dots_ablation_mixed](VQ/exp/dots_ablation_mixed/train_config.py) |
| All | [dots_ablation_all](VQ/exp/dots_ablation_all/train_config.py) |

The [matched group list](reproduction/matched_runs.txt) covers these five
conditions and all four Table 1 models. The [closure routine](../paper/deduction.py)
uses the observed triples alone.

## Other visual patterns

For each prefix use the suffixes `_elpis`, `_no_symmetry`, `_recon_only` and
`_full_data`. The [complete list](reproduction/pattern_runs.txt) has 16 groups.
Pair counts refer to the sparse split before style expansion. Full-data
ceilings see all pairs. The pipeline reads head 1 for subtraction.

| Paper | Prefix | Sparse train / test pairs | Addition epochs / batch | Subtraction epochs / heads |
| --- | --- | --- | --- | --- |
| Table A.3 | `eastern_tally` | 68 / 163 | 50001 / 128 | 20001 / 20 |
| Table A.4 | `western_tally` | 68 / 163 | 50001 / 128 | 20001 / 20 |
| Table A.5 | `blurred_dots` | 68 / 163 | 4001 / 128 | 801 / 10 |
| Table A.6 | `multistyle` | 82 / 149 | 10001 / 256, full data 5001 / 256 | 1001 / 1 |

## Icon adaptation

[icon_alignment](LM_align/exp/icon_alignment/config.py) trains 20 adapters
for 30 epochs. DINO and the numerical model stay frozen. See the
[prototype and evaluation notes](../paper/README.md#icons) before using
an existing adapter.

## Additional configurations

The [full index](reproduction/runs.txt) also retains eight earlier fixed-split
dot-array configurations for compatibility. In particular, `dots_elpis` is the
fixed-split architecture used for the numerical base in icon adaptation and the
starting configuration for the [parity-control experiment](../paper/README.md#parity-control).
The [legacy pipeline list](reproduction/pipeline_runs.txt) contains the 16
additional pattern groups and those eight earlier dot configurations.
