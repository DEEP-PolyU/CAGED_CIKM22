# CAGED • Contrastive Knowledge Graph Error Detection

Rank knowledge graph triples by how likely they are to be erroneous. Larger scores
mean less trustworthy triples. This research baseline trains a bidirectional LSTM
on each (head, relation, tail) sequence and applies gated attention to its two
endpoint neighbourhoods. Training uses a margin loss on observed and corrupted
triples. The score combines a translation residual with disagreement between
neighbourhood representations.

[Paper (CIKM 2022)](https://doi.org/10.1145/3511808.3557264)
· [Data sources](https://www4.comp.polyu.edu.hk/~xiaohuang/knowledge-graph-datasets.html#caged)
· [Project](https://www4.comp.polyu.edu.hk/~xiaohuang/knowledge-graph-learning.html)

## Quick start

Run the commands from the folder containing this README.
The smoke test creates a tiny synthetic graph, trains on CPU, reloads the
checkpoint, checks ranked output and cleans up its temporary files.

All six packages can share one Python 3.14 environment. If you installed the [shared requirements](https://www4.comp.polyu.edu.hk/~xiaohuang/codes/requirements.txt), activate that environment and run `python smoke_test.py` here. To install this package alone, follow the steps below.

```sh
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python smoke_test.py
python main.py --help
```

On Windows use `.venv\Scripts\activate`. CUDA is optional. For GPU use, install
the matching PyTorch build for your hardware. CPU is the default when CUDA is
unavailable. On a small machine try `--batch-size 16 --neighbors 8`.

## Get the data

Use three UTF-8 files named `train.txt`, `valid.txt`, `test.txt`. Each line
contains three tab-separated strings (head, relation, tail) without a header.
IDs are assigned in order of first appearance. These are input partitions of
one graph, **not** held-out test sets for link prediction. As in the original
experiment all three partitions are combined for transductive error detection.
No external data or weights are bundled.

* WN18RR: download the three files from the
  [CAGED authors](https://github.com/DEEP-PolyU/CAGED_CIKM22/tree/8c49e23cf0b6141ba4d3595ce1db87fb8d5d443a/data/WN18RR)
  into `data/WN18RR/`. The example below uses only these files.
* FB15K-237 (FB15K in Table 2): extract the three files from `Release/` in
  [the Microsoft archive](https://www4.comp.polyu.edu.hk/~xiaohuang/codes/datasets/FB15K-237.2.zip).
  Keep the original terms. Set `--dataset FB15K-237 --data-path /path/to/Release`.
* NELL-995: use the **KBAT** variant with 154,213 triples. The size agrees with
  Table 2, but the original split and injected errors were not independently
  verified. The NORAN version has different IDs and sizes. These author-hosted
  files are direct links. Put the first three under `data/NELL-995/` and set
  `--dataset NELL-995`. The two ID files are optional for inspection.
  - [train.txt](https://raw.githubusercontent.com/deepakn97/relationPrediction/157e09e0b6d8d4facbc2f90c9d1fdfb821d0ad4a/data/NELL-995/train.txt)
  - [valid.txt](https://raw.githubusercontent.com/deepakn97/relationPrediction/157e09e0b6d8d4facbc2f90c9d1fdfb821d0ad4a/data/NELL-995/valid.txt)
  - [test.txt](https://raw.githubusercontent.com/deepakn97/relationPrediction/157e09e0b6d8d4facbc2f90c9d1fdfb821d0ad4a/data/NELL-995/test.txt)
  - [entity2id.txt](https://raw.githubusercontent.com/deepakn97/relationPrediction/157e09e0b6d8d4facbc2f90c9d1fdfb821d0ad4a/data/NELL-995/entity2id.txt)
  - [relation2id.txt](https://raw.githubusercontent.com/deepakn97/relationPrediction/157e09e0b6d8d4facbc2f90c9d1fdfb821d0ad4a/data/NELL-995/relation2id.txt)

## Train and rank

```sh
python main.py --mode train --dataset WN18RR --anomaly-ratio 0.05 --mu 0.005 --lam 0.1
python main.py --mode test --dataset WN18RR
```

Training writes `checkpoints/WN18RR.pt`. Testing restores the architecture,
noise ratio, neighbour count and seed, checks the input digest, and writes
`results/WN18RR.tsv` in descending score order. Use `--checkpoint` and
`--output` to keep runs separate. Only load checkpoints from a trusted source.

For the simulated benchmark, an anomaly ratio of 0.05 **adds** floor(0.05 × N)
unique synthetic triples to N observations. Half change one field and the
remainder use random triples. The `injected` output flag identifies simulated
errors. It does not certify the other observations. Precision and recall use
the known injected errors, with K based on N. To rank an existing graph without
adding errors, train with `--anomaly-ratio 0`. No precision or recall is reported
in this case. Manual review is needed to interpret high scores.

## Provenance and differences

Adapted from [DEEP-PolyU/CAGED_CIKM22 at 8c49e23](https://github.com/DEEP-PolyU/CAGED_CIKM22/tree/8c49e23cf0b6141ba4d3595ce1db87fb8d5d443a).
Please cite *Contrastive Knowledge Graph Error Detection*, CIKM 2022.
The authors acknowledge [TTMF](https://github.com/TJUNLP/TTMF) and
[CKRL](https://github.com/thunlp/CKRL).

The port retains the BiLSTM, gated attention weights, translation and two-view
scoring functions. It replaces the percent-sign launcher with `main.py`.
It preserves parallel relations when constructing adjacency, uses the observed
noisy graph for context so that clean labels cannot determine neighbourhoods,
resamples training negatives, accounts for odd anomaly counts and handles partial
batches. Random draws and metrics can differ from the paper. These scripts do
not claim a reproduction of the published scores. Legacy tensor-only state dicts
require the original model dimensions and vocabulary ordering.

## Verification

Checked with CPython 3.14, PyTorch 2.15.0 and NumPy 2.5.5 on an Apple
silicon CPU. On the full WN18RR input, a one-epoch integration run with
`--dim 8 --hidden 8 --layers 1 --neighbors 3` read 93,003 facts and ranked
all 97,653 rows including the 4,650 injected errors. The public CAGED
WN18RR state dictionary also loaded and completed ranking. These are execution
checks. The revised sampling and test graph do not establish paper equivalence.
CUDA was not tested.
