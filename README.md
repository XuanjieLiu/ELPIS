# ELPIS

ELPIS learns discrete representations and relations from perceptual examples.
The visual experiments study addition, transfer to subtraction and adaptation to
new icons. The music experiments study pitch and transitions between notes.

## Reproduce the reported numbers

From this directory, run the following command with Python 3.10 or newer.

```bash
python paper/reproduce.py
```

This takes only the Python standard library and the files in this repository.
It writes CSV summaries and figure inputs to `paper/output/`. No GPU, network
access, account or trained model is needed. For a quick check, at 30% training
data the three Fig. 2B curves give 92.9%, 15.4% and 83.3%.

| Paper result | Reproduction path |
| --- | --- |
| Fig. 2B, generalization and rule-based deduction | [Held-out pair predictions and closure](paper/README.md#dot-arrays) |
| Fig. 3 and Table 1, interpolation, numerical representations and subtraction | [Matched experiments](paper/README.md#dot-arrays) |
| Fig. 4, Table 2 and Table A.1, icon adaptation | [Paired evaluation and training records](paper/README.md#icons) |
| Fig. 5, Table 3 and Fig. B.1, music | [Source CSVs and aggregation](paper/README.md#music) |
| Tables A.3–A.6, additional visual patterns | [Four visual formats](vision/EXPERIMENTS.md#other-visual-patterns) |
| Tables A.7–A.8, five choices of symmetry | [Model accuracy and rule coverage](paper/README.md#symmetry-ablations) |
| Appendix A.11, parity control | [Splits, training and test predictions](paper/README.md#parity-control) |

The [reproduction notes](paper/README.md) specify which results can be
recalculated from individual predictions and which use recorded scores. They
also document the available sample counts for the music table.

## Train and evaluate new models

- [Visual experiments](vision/README.md) includes images, split definitions,
  experiment configurations and GPU training commands.
- [Music experiments](music/README.md) includes dataset preparation, training,
  evaluation and plotting. Training requires separate audio data.

The experiment archive contains predictions, numerical prototypes and metrics.
The full collections of training checkpoints are excluded.
