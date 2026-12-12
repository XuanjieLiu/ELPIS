# Reproducing the results

Run commands here from the repository root. Python 3.10 or newer suffices
for the first command. To check a second copy of the outputs, supply
`--out /path/to/new-directory`.

```bash
python paper/reproduce.py
```

Inputs live in [results](results/) and the [music source tables](../music/experiments/transition/results/final_1119/source_csv/).
The script checks the run lists, split membership, encoded targets, model
pairing and closure masks, then writes to `paper/output/`. Values are fractions
unless a column ends in `_pct` (percent) or `_pp` (percentage points).

## Dot arrays

- **Fig. 2B** uses 18 `*-sweep.json` files, each with 20 repetitions.
  A prediction row holds the two operands, predicted code and reference code.
  Each held-out pair has equal weight in its repetition. The mean and sample
  standard deviation are computed across repetitions. [Deduction](deduction.py)
  closes the observed triples under both order identities until no new
  pair can be inferred. The denominator for coverage is the number of held-out
  pairs. See `figure2-runs.csv`, `addition-generalization.csv` and `addition-closure.csv`.
- **Table 1** uses the four [matched configurations](../vision/EXPERIMENTS.md#fig-2b-and-table-1).
  The 30% sweep and the first two rows must agree on checkpoint hashes and every
  prediction. The ceiling is tested on the same items even though it trained on
  all pairs. For interpolation we shift one operand by half a unit and the other
  by the opposite amount, starting from each observed pair. We discard invalid
  operands and count each distinct query once. Interpolation records store twice
  each operand as an integer. The correct-code test is the same as for addition.
  Orderliness is recalculated from the 21 prototypes. Subtraction uses recorded
  correct counts out of 79 for one readout per model. See `table1-runs.csv` and
  `table1.csv`.
- **Fig. 3** uses repetition 1. In panel A a solid point means the prediction
  equals an occupied integer code, including an incorrect one. Open points
  use the nearest integer prototype. The vertical coordinate gives the decoded
  answer. Panel B plots the learned integer prototypes for all four models.

To render the plots, install NumPy and Matplotlib for Fig. 3A and use a TeX
distribution with TikZ, PGFPlots and the standalone class for the other panels.

```bash
python paper/figures/plot_interpolation.py --output paper/output/interpolation-trajectories.pdf
cd paper/output
pdflatex -halt-on-error addition-generalization.tex
pdflatex -halt-on-error number-representations.tex
```

For new models use the [training guide](../vision/REPRODUCING.md). The
[sweep index](results/sweep-checkpoints.csv) identifies every archived
checkpoint by SHA-256 and records substitutions for unreadable snapshots.

## Icons

Table A.1 uses [epoch records](results/icon-records.json) for 20 adapters.
Table 2 uses the [paired evaluation](results/icon-paired.json) of the ten
adapters whose selected training accuracy exceeds 0.40. They share 2,048
triplet layouts per split, with all three images scored. We report their
mean and population standard deviation. The random baseline draws counts
from the empirical count frequencies. See `table-a1.csv` and `table2.csv`.

The adapter coordinates depend on the exact frozen numerical model.
[Reference prototypes](results/icon-prototypes.json) are the encoded outputs
for integers 0–20 from that model, in order, with its file hash. The original
adapters use entries 1–10. The bundled example base has different coordinates.
For new training use the same base for training and evaluation. The
[icon commands](../vision/REPRODUCING.md#5-icon-adaptation) distinguish the two
cases. Freshly sampled layouts can give slightly different scores.

## Other visual patterns

[Visual-pattern records](results/visual-patterns.csv) contain the selected
checkpoint name and six recorded metrics per run for 16 groups. The output
`tables-a3-a6.csv` gives means and sample standard deviations across 20 runs.
The two addition columns use `eval_set_one2n_accu` and `eval_set_emb_select_accu`.
The interpolation columns use `train_interpolate_modedict` and
`train_interpolate_selection`. The last two metrics are `orderliness` and the
original field `substraction_one`. The [experiment index](../vision/EXPERIMENTS.md#other-visual-patterns)
lists the splits for each format.

## Symmetry ablations

Table A.7 compares the five refits on all 162 test pairs per repetition and on
the same subset left unresolved by A+B. There are 540 unresolved run–pair
instances in total. Each run contributes one accuracy to the mean. Table A.8
recomputes coverage separately for each set of identities. See
`ablation-runs.csv`, `table-a7.csv` and `table-a8.csv`.

## Parity control

[Split construction](parity.py) and [predictions](results/parity-predictions.csv)
cover seeds 2027 through 2046. The 68 observations and 108 additional
deductions leave all 55 odd–odd pairs unresolved in each run. See
`parity-counts.csv`. To train one new model, use the vision environment on a
GPU and an empty run directory. Select its checkpoint from `complete.json`.

```bash
run=paper/output/parity/2027
python paper/train_parity.py "$run" --seed 2027
ckpt=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected_checkpoint"])' "$run/complete.json")
python paper/eval_parity.py --train-pairs paper/results/parity-train.csv \
  --run 2027 "$run/$ckpt" --out "$run/scored"
```

## Music

The [transition experiments](../music/experiments/transition/) provide four
source CSVs for three and six keys on validation and out-of-distribution
(OOD) data. `figure5-and-b1.csv` uses all matching rows as in the plotting
script. To reconstruct Table 3, we retain the last row in file order per
training directory, collapse identical metric vectors and aggregate the five
decoded prediction steps using the sample standard deviation.
`table3.csv` includes the contributing row count for each estimate. The OOD
counts are 8 and 7 for three keys and 4 and 5 for six keys, with symmetry and
without, respectively. The files do not establish five independent repetitions
for each condition.
