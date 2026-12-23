# Chess study (Sec. 3, Fig. 2)

A controlled benchmark that changes two things independently:

- **The number of channels.** The same position is split over C in {3, 6, 8, 12}
  channels (`boards.py`).
- **The reasoning across channels.** Three tasks on the same kind of position,
  each with more reasoning across the pieces than the one before:
  - `check`: is the side to move in check?
  - `checkmate`: all positions are checks; is it checkmate, or can the king
    escape?
  - `mate_in_1`: no position is a check; does some move give checkmate?

![From bitboards to channels](../../assets/chess_channels.png)

*A position (1) is stored as twelve bitboards (2) and split over C channels,
here C = 3 (3). Every square shows a handwritten MNIST digit that encodes which
piece of the channel's group stands on it.*

Each value is drawn as a handwritten MNIST digit, not in a print font. With a
font, one pixel would identify the piece type, and the linear patch embedding
of early fusion could compress all channels without loss. For the same reason,
each digit is shifted at random within its square. The digits come from a clean
subset of MNIST, so that reading a digit is not the bottleneck of the task (see
[Setup](#setup)).

Each cell of Fig. 2 is one training run (`run.py`). Early, mid and late fusion
differ only in the fusion depth k.

## Setup

```bash
pip install -e ".[experiments]"
```

This installs [python-chess](https://github.com/niklasf/python-chess), which
is under the GPL-3.0-or-later license. It is an optional dependency: only this
study and its tests use it, and the `mcdino` package does not need it.

The study reads the positions of each task from one file:

```
experiments/chess_study/data/
├── check.csv.gz
├── checkmate.csv.gz
└── mate_in_1.csv.gz
```

Each file has 1,000,000 positions (columns `PuzzleId`, `FEN`, `Label`, `Split`):
980,000 for training, 10,000 for validation and 10,000 for testing, half of
them positive. Every negative differs from its positive by one moved piece, and
the two share a `PuzzleId` and a split.

There are two ways to get the files.

**Build them.** `positions.py` makes them from random legal games, with every
position normalised to White to move. It needs no download:

```bash
cd experiments
python -m chess_study.positions --task check
python -m chess_study.positions --task checkmate
python -m chess_study.positions --task mate_in_1
```

**Use the files of the paper.** The files behind Fig. 2 are `check.csv.gz`,
`checkmate.csv.gz` and `mate_in_1.csv.gz` (18 MB each). They are in the
[`chess-data` release](https://github.com/virdx/mcdino/releases/tag/chess-data)
of this repository. Download them to `experiments/chess_study/data/`, where
the study reads them:

```bash
mkdir -p experiments/chess_study/data
for task in check checkmate mate_in_1; do
  curl -L -o experiments/chess_study/data/$task.csv.gz \
    https://github.com/virdx/mcdino/releases/download/chess-data/$task.csv.gz
done
```

A new build has the same rules and format but not the same rows (it
depends on the seed and the number of workers), so use these files to compare
with Fig. 2. They have a few placements more than once: 13 or fewer of the 20,000
evaluation rows of a task are also in its training split. The current code
removes such rows.

MNIST contains digits that are ambiguous even for humans. We filter them out,
so that misread digits do not confound the chess results. The 31,348 MNIST
training images in `mnist_easy_indices.txt` were selected with a classifier
trained with 5-fold cross-validation: an image stays if the classifier that
did not see it gives its digit a probability of at least 0.997, and it is in
the most confident 70% of its digit.
torchvision downloads MNIST on the first run.

## Usage

Train and test one cell, from `experiments/`:

```bash
python -m chess_study.run --task mate_in_1 --channels 12 --fusion-depth 6
```

`--task` is `check`, `checkmate` or `mate_in_1`, `--channels` is 3, 6, 8 or
12, and `--fusion-depth` is k: 0 for early, 6 for mid and 12 for late fusion
(any k from 0 to 12 works). The test metrics of the checkpoint with the best
validation accuracy go to
`runs/<task>_c<C>_k<k>/test_metrics.json`; the cell of Fig. 2 is
`test/cls/accuracy`.
