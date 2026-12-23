"""Chess positions and labels for the three tasks of the study.

Each task is a balanced binary classification of a position, and each needs
more reasoning across the pieces than the one before:

- ``check``:     is the side to move in check?
- ``checkmate``: all positions are checks; is it checkmate, or can the king
                 escape?
- ``mate_in_1``: no position is a check; does some move give checkmate?

Positions come from random legal games. Two rules keep the label a function of
what the model sees, and close shortcuts:

- Every position is White to move, without castling and en-passant rights. The
  image shows the piece placement only.
- Every negative is made from one positive by moving a single piece, so the
  two have the same pieces and differ in one square. Piece counts cannot tell
  the classes apart. The two positions of a pair are in the same split.

The files of the paper are in the ``chess-data`` release of the repository
(see the README).
This module documents how they were made and builds new ones in the same
format; it does not reproduce them row by row. Usage, from ``experiments/``::

    python -m chess_study.positions --task check
"""

import argparse
import csv
import gzip
import os
import random
from collections.abc import Callable, Iterator
from multiprocessing import Pool
from pathlib import Path

import chess

Predicate = Callable[[chess.Board], bool]

MAX_PLY = 140  # length of a random game
RELOCATE_TRIES = 60
VAL_PAIRS = TEST_PAIRS = 5000


def has_mate_in_1(board: chess.Board) -> bool:
    return mating_move(board) is not None


def mating_move(board: chess.Board) -> chess.Move | None:
    for move in board.legal_moves:
        board.push(move)
        mate = board.is_checkmate()
        board.pop()
        if mate:
            return move
    return None


# (a positive has this property, its negative has this property)
TASKS: dict[str, tuple[Predicate, Predicate]] = {
    "check": (lambda b: b.is_check(), lambda b: not b.is_check()),
    "checkmate": (
        lambda b: b.is_checkmate(),
        lambda b: b.is_check() and not b.is_checkmate(),
    ),
    "mate_in_1": (
        lambda b: not b.is_check() and has_mate_in_1(b),
        lambda b: not b.is_check() and not has_mate_in_1(b),
    ),
}


def normalise(board: chess.Board) -> chess.Board:
    """White to move, no castling rights, no en-passant square."""
    b = board.copy(stack=False)
    if b.turn == chess.BLACK:
        b = b.mirror()
    b.castling_rights = 0
    b.ep_square = None
    b.halfmove_clock = 0
    b.fullmove_number = 1
    return b


def relocate(
    board: chess.Board, rng: random.Random, predicate: Predicate
) -> chess.Board | None:
    """Move one piece to an empty square so that ``predicate`` holds."""
    occupied = [s for s in chess.SQUARES if board.piece_at(s) is not None]
    empty = [s for s in chess.SQUARES if board.piece_at(s) is None]
    for _ in range(RELOCATE_TRIES):
        new = board.copy(stack=False)
        piece = new.remove_piece_at(rng.choice(occupied))
        assert piece is not None
        new.set_piece_at(rng.choice(empty), piece)
        # A valid position: no pawn on a back rank, and the side that is not
        # to move is not in check.
        if new.status() == chess.STATUS_VALID and predicate(new):
            return new
    return None


def random_positions(rng: random.Random) -> Iterator[chess.Board]:
    while True:
        board = chess.Board()
        for _ in range(MAX_PLY):
            moves = list(board.legal_moves)
            if not moves:
                break
            board.push(rng.choice(moves))
            yield board


def make_pairs(task: str, n_pairs: int, seed: int) -> list[tuple[str, str]]:
    """``n_pairs`` (positive FEN, negative FEN) pairs for one task."""
    positive_ok, negative_ok = TASKS[task]
    rng = random.Random(seed)
    seen: set[str] = set()
    pairs: list[tuple[str, str]] = []
    for board in random_positions(rng):
        if len(pairs) >= n_pairs:
            break
        if task == "checkmate":
            # Random games rarely end in mate. A position with a mating move,
            # with that move played, gives a checkmate much more often.
            move = None if board.is_check() else mating_move(board)
            if move is None:
                continue
            board = board.copy(stack=False)
            board.push(move)
        positive = normalise(board)
        if not positive_ok(positive) or positive.board_fen() in seen:
            continue
        negative = relocate(positive, rng, negative_ok)
        if negative is None or negative.board_fen() in seen:
            continue
        seen.update((positive.board_fen(), negative.board_fen()))
        pairs.append((positive.fen(), negative.fen()))
    return pairs


def _worker(args: tuple[str, int, int]) -> list[tuple[str, str]]:
    return make_pairs(*args)


def build(task: str, n_pairs: int, seed: int = 42, workers: int = 1) -> list[dict]:
    """Rows ``{"PuzzleId", "FEN", "Label", "Split"}`` for one task; the two
    positions of a pair share the ``PuzzleId``. ``n_pairs`` pairs, of
    which ``VAL_PAIRS`` and ``TEST_PAIRS`` (or a tenth each, for a small
    ``n_pairs``) are the validation and test sets."""
    per_worker = n_pairs // workers + 1
    jobs = [(task, per_worker, seed + 1000 * i) for i in range(workers)]
    if workers == 1:
        chunks = [_worker(jobs[0])]
    else:
        with Pool(workers) as pool:
            chunks = pool.map(_worker, jobs)

    # Two workers can reach the same placement; keep the first.
    seen: set[str] = set()
    pairs = []
    for positive, negative in (pair for chunk in chunks for pair in chunk):
        placements = {positive.split(" ")[0], negative.split(" ")[0]}
        if not placements & seen:
            seen |= placements
            pairs.append((positive, negative))
    pairs = pairs[:n_pairs]
    random.Random(seed).shuffle(pairs)

    n_val = min(VAL_PAIRS, len(pairs) // 10)
    n_test = min(TEST_PAIRS, len(pairs) // 10)
    rows = []
    for i, (positive, negative) in enumerate(pairs):
        split = "val" if i < n_val else "test" if i < n_val + n_test else "train"
        pair = {"PuzzleId": f"{task}_{i}", "Split": split}
        rows.append(pair | {"FEN": positive, "Label": 1})
        rows.append(pair | {"FEN": negative, "Label": 0})
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the dataset of one task.")
    parser.add_argument("--task", required=True, choices=sorted(TASKS))
    parser.add_argument("--pairs", type=int, default=500_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument(
        "--out", type=Path, default=None, help="default: data/<task>.csv.gz"
    )
    args = parser.parse_args()
    out = args.out or Path(__file__).with_name("data") / f"{args.task}.csv.gz"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = build(args.task, args.pairs, args.seed, args.workers)
    with gzip.open(out, "wt", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["PuzzleId", "FEN", "Label", "Split"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} positions to {out}")
