"""Chess positions as multichannel images (Fig. 2a).

The 12 piece types (white, then black) are split into ``C`` groups, one image
channel per group. In each channel, every square shows a value: 0 if no piece
of the group is on it, else the index of the piece type in the group. For
C = 12, every channel is the binary map of one piece type.

Each value is drawn as a handwritten MNIST digit, not in a print font. With a
font, one pixel would identify the piece type, and the linear patch embedding
of early fusion could compress all channels without loss. For the same reason,
each digit is shifted at random within its square. The digits come from a clean
subset of MNIST, so that reading a digit is not the bottleneck of the task
(:func:`mnist_glyphs`).

The position is the same for every C. Only its split over channels changes.

The positions of each task are a file ``DATA_DIR/<task>.csv.gz``, see the
README.
"""

import csv
import gzip
from pathlib import Path

import chess
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

TASKS = ("check", "checkmate", "mate_in_1")
DATA_DIR = Path(__file__).with_name("data")  # the positions and MNIST images
MNIST_INDICES = Path(__file__).with_name("mnist_easy_indices.txt")
PIECE_SYMBOLS = list("PNBRQKpnbrqk")
LIGHT, DARK = 240 / 255, 180 / 255  # gray values of the board squares


def piece_channel_groups(n_channels: int) -> list[list[str]]:
    """The 12 piece types in ``n_channels`` contiguous groups of near-equal
    size."""
    if not 2 <= n_channels <= 12:
        raise ValueError(f"n_channels must be in [2, 12], got {n_channels}.")
    return [list(g) for g in np.array_split(PIECE_SYMBOLS, n_channels)]


def board_to_value_grids(fen: str, n_channels: int) -> np.ndarray:
    """``(n_channels, 8, 8)`` integer grids; row 0 is rank 8, column 0 is the
    a-file."""
    cell = {
        symbol: (channel, index + 1)
        for channel, group in enumerate(piece_channel_groups(n_channels))
        for index, symbol in enumerate(group)
    }
    grids = np.zeros((n_channels, 8, 8), dtype=np.int64)
    for square, piece in chess.Board(fen).piece_map().items():
        channel, value = cell[piece.symbol()]
        grids[channel, 7 - chess.square_rank(square), chess.square_file(square)] = value
    return grids


def piece_and_attack_maps(fen: str) -> tuple[np.ndarray, np.ndarray]:
    """Which piece stands on each square, and which squares each side attacks:
    the targets of the two auxiliary losses. Row 0 is rank 8 and column 0 the
    a-file, as in :func:`board_to_value_grids`.

    Returns:
        piece_map ``(8, 8)``: 0 for an empty square, else 1 + the index of its
            piece in ``PIECE_SYMBOLS``.
        attack_maps ``(2, 8, 8)``: 1 where White (map 0) or Black (map 1)
            attacks the square.
    """
    board = chess.Board(fen)
    piece_map = np.zeros((8, 8), dtype=np.int64)
    attack_maps = np.zeros((2, 8, 8), dtype=np.float32)
    for square in chess.SQUARES:
        row, col = 7 - chess.square_rank(square), chess.square_file(square)
        piece = board.piece_at(square)
        if piece is not None:
            piece_map[row, col] = PIECE_SYMBOLS.index(piece.symbol()) + 1
        for side, color in enumerate((chess.WHITE, chess.BLACK)):
            attack_maps[side, row, col] = bool(board.attackers_mask(color, square))
    return piece_map, attack_maps


def mnist_glyphs(root: str | Path) -> tuple[torch.Tensor, torch.Tensor]:
    """The clean MNIST images ``(31348, 28, 28)`` uint8 and their digits: the
    MNIST training images listed in ``MNIST_INDICES`` (see the README).
    Downloads MNIST to ``root`` on the first call."""
    from torchvision.datasets import MNIST

    mnist = MNIST(str(root), train=True, download=True)
    keep = torch.from_numpy(np.loadtxt(MNIST_INDICES, dtype=np.int64))
    return mnist.data[keep], mnist.targets[keep]


def _ink_margins(pool: np.ndarray) -> np.ndarray:
    """``(N, 4)`` blank rows / columns (top, bottom, left, right) around the ink
    of each ``(h, w)`` alpha map in ``pool``; zero for a glyph without ink, as
    ``argmax`` of an all-False row is 0."""
    rows, cols = pool.any(axis=2), pool.any(axis=1)  # (N, h), (N, w)
    edges = [rows, rows[:, ::-1], cols, cols[:, ::-1]]
    return np.stack([e.argmax(axis=1) for e in edges], axis=1)


def _roll_cells(alpha: np.ndarray, dy: np.ndarray, dx: np.ndarray) -> np.ndarray:
    """Roll each ``(h, w)`` map ``alpha[i]`` cyclically by ``(dy[i], dx[i])``
    pixels, as ``np.roll(alpha[i], (dy[i], dx[i]), axis=(0, 1))``, in one
    gather.

    The roll wraps pixels around, so it equals a shift with zero fill only if
    the caller keeps every shift within the blank border of its map (see
    :func:`_ink_margins`).
    """
    h, w = alpha.shape[-2:]
    rows = (np.arange(h) - dy[..., None]) % h  # source row of each output row
    cols = (np.arange(w) - dx[..., None]) % w
    lead = [i[..., None, None] for i in np.ix_(*map(np.arange, dy.shape))]
    return alpha[(*lead, rows[..., :, None], cols[..., None, :])]


class ChessBoards(Dataset):
    """Items ``(image (C, H, W) in [0, 1], targets)`` for the rows of one split.

    ``targets`` is ``{"cls": label, "piece_map": (64,), "attack_maps":
    (128,)}``, one per task of the model; the last two are the maps of
    :func:`piece_and_attack_maps`, flattened.

    Args:
        csv_path: the positions of a task, ``DATA_DIR/<task>.csv.gz``.
        split: ``"train"``, ``"val"`` or ``"test"``.
        n_channels: C.
        glyphs: MNIST images and digits, see :func:`mnist_glyphs`.
        image_size: H = W; a multiple of 8.
        digit_bins: draw value ``v`` as a random digit from the ``v``-th of
            equal contiguous bins of the ten digits (C = 12: empty is 0-4, a
            piece is 5-9), not as the digit ``v`` itself.
        limit: use only the first ``limit`` rows of the split.
        shift_digits: shift each digit within its square by a random whole number
            of pixels; at most as far as its blank border allows, so no ink is
            cut off. The shift is uniform over that range, and zero where a
            digit fills its square.

    The glyphs and shifts of item ``i`` depend only on ``i`` and ``seed``, so
    every epoch and every fusion depth sees the same images.
    """

    def __init__(
        self,
        csv_path: str | Path,
        split: str,
        n_channels: int,
        glyphs: tuple[torch.Tensor, torch.Tensor],
        image_size: int = 128,
        digit_bins: bool = True,
        limit: int | None = None,
        seed: int = 0,
        shift_digits: bool = True,
    ) -> None:
        if image_size % 8:
            raise ValueError(f"image_size must be a multiple of 8, got {image_size}.")
        with gzip.open(csv_path, "rt", newline="") as f:
            rows = [row for row in csv.DictReader(f) if row["Split"] == split]
        self.rows = rows[:limit]
        self.n_channels = n_channels
        self.digit_bins = digit_bins
        self.shift_digits = shift_digits
        self.seed = seed
        self.cell = image_size // 8

        # Per digit: its glyphs at cell size, as ink opacity in [0, 1].
        images, digits = glyphs
        alpha = F.interpolate(
            images[:, None].float() / 255,
            size=(self.cell, self.cell),
            mode="bilinear",
            antialias=True,
        )[:, 0].numpy()
        self.pools = [alpha[(digits == d).numpy()] for d in range(10)]
        # Per digit glyph: blank rows above / below and columns left / right of its
        # ink (any alpha > 0), i.e. the largest shift that keeps all ink inside.
        self.margins = [_ink_margins(pool) for pool in self.pools]

        rows_, cols = np.indices((8, 8))
        self.dark = (rows_ + cols) % 2 == 0  # (8, 8)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        row = self.rows[index]
        rng = np.random.default_rng(self.seed + index)
        digits = board_to_value_grids(row["FEN"], self.n_channels)
        if self.digit_bins:
            for channel, group in enumerate(piece_channel_groups(self.n_channels)):
                bins = np.array_split(np.arange(10), len(group) + 1)
                low = np.array([b[0] for b in bins])[digits[channel]]
                size = np.array([len(b) for b in bins])[digits[channel]]
                digits[channel] = low + rng.integers(0, size)
        # One random glyph of the right digit per cell: (C, 8, 8, cell, cell).
        alpha = np.empty((*digits.shape, self.cell, self.cell), dtype=np.float32)
        margins = np.zeros((*digits.shape, 4), dtype=np.int64)
        for d in np.unique(digits):
            mask = digits == d
            pick = rng.integers(len(self.pools[d]), size=int(mask.sum()))
            alpha[mask] = self.pools[d][pick]
            margins[mask] = self.margins[d][pick]
        if self.shift_digits:
            top, bottom, left, right = np.moveaxis(margins, -1, 0)
            dy = rng.integers(-top, bottom + 1)
            dx = rng.integers(-left, right + 1)
            # dy is in [-top, bottom] and dx in [-left, right]: a glyph moves at
            # most as far as its blank border on that side, so only all-zero
            # rows and columns (alpha 0, the background) wrap around. The roll
            # is then the same as a shift with zero fill.
            alpha = _roll_cells(alpha, dy, dx)
        # White ink on dark squares, black ink on light squares.
        background = np.where(self.dark, DARK, LIGHT)[:, :, None, None]
        ink = self.dark[:, :, None, None].astype(np.float32)
        cells = background * (1 - alpha) + ink * alpha
        image = cells.transpose(0, 1, 3, 2, 4).reshape(
            self.n_channels, 8 * self.cell, 8 * self.cell
        )
        piece_map, attack_maps = piece_and_attack_maps(row["FEN"])
        targets = {
            "cls": torch.tensor(int(row["Label"])),
            "piece_map": torch.from_numpy(piece_map.ravel()),
            "attack_maps": torch.from_numpy(attack_maps.ravel()),
        }
        return torch.from_numpy(image).float(), targets
