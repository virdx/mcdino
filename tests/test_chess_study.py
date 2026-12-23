"""Tests for the chess study of Sec. 3 (``experiments/chess_study``)."""

import csv
import gzip
import hashlib
import random

import chess
import numpy as np
import pytest
import torch
from chess_study.boards import (
    DARK,
    LIGHT,
    MNIST_INDICES,
    ChessBoards,
    _ink_margins,
    _roll_cells,
    board_to_value_grids,
    piece_and_attack_maps,
    piece_channel_groups,
)
from chess_study.positions import TASKS, build, normalise
from chess_study.run import model_config

from mcdino.train import McDINOModule, TrainConfig, fit


def small_config(n_channels: int, k: int = 6):
    """The config of the study with the small (fake) backbone."""
    cfg = model_config(n_channels, k)
    encoder = cfg.encoder.model_copy(update={"backbone": "dino_small"})
    return cfg.model_copy(update={"encoder": encoder})


@pytest.fixture(scope="module")
def glyphs():
    """Stand-in for MNIST: 20 random images per digit."""
    g = torch.Generator().manual_seed(0)
    images = torch.randint(0, 256, (200, 28, 28), generator=g, dtype=torch.uint8)
    return images, torch.arange(10).repeat_interleave(20)


@pytest.fixture(scope="module")
def framed_glyphs(glyphs):
    """The random glyphs inside a blank frame, so they can shift; the frame is
    uneven (wider below than above, and left than right), so that a shift in
    the wrong direction or along the wrong axis wraps ink around."""
    images, digits = glyphs
    framed = torch.zeros_like(images)
    framed[:, 6:16, 4:26] = images[:, 6:16, 4:26]
    return framed, digits


@pytest.fixture(scope="module")
def csv_path(tmp_path_factory):
    """40 positions of a random game with placeholder labels: 32 train, 4 val,
    4 test."""
    rng = random.Random(0)
    board, rows = chess.Board(), []
    for i in range(40):
        board.push(rng.choice(list(board.legal_moves)))
        split = "train" if i < 32 else "val" if i < 36 else "test"
        rows.append({"FEN": board.fen(), "Label": i % 2, "Split": split})
    path = tmp_path_factory.mktemp("chess") / "boards.csv.gz"
    with gzip.open(path, "wt", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["FEN", "Label", "Split"])
        writer.writeheader()
        writer.writerows(rows)
    return path


class TestData:
    def test_mnist_indices_are_distinct_training_images(self):
        index = np.loadtxt(MNIST_INDICES, dtype=np.int64)
        assert len(index) == 31348
        assert (np.diff(index) > 0).all() and 0 <= index[0] and index[-1] < 60000


class TestPositions:
    @pytest.mark.parametrize("task", sorted(TASKS))
    def test_pairs_have_the_task_property_and_equal_material(self, task):
        positive_ok, negative_ok = TASKS[task]
        rows = build(task, n_pairs=6, seed=1)
        assert len(rows) == 12
        for positive, negative in zip(rows[0::2], rows[1::2]):
            assert (positive["Label"], negative["Label"]) == (1, 0)
            assert positive["Split"] == negative["Split"]
            p, n = chess.Board(positive["FEN"]), chess.Board(negative["FEN"])
            assert positive_ok(p) and negative_ok(n)
            assert p.turn == n.turn == chess.WHITE
            pieces = lambda b: sorted(x.symbol() for x in b.piece_map().values())
            assert pieces(p) == pieces(n)
            # the pair differs in one moved piece: two squares
            differ = [s for s in chess.SQUARES if p.piece_at(s) != n.piece_at(s)]
            assert len(differ) == 2

    def test_build_is_deterministic_and_has_three_splits(self):
        a, b = build("check", 30, seed=3), build("check", 30, seed=3)
        assert a == b
        assert {r["Split"] for r in a} == {"train", "val", "test"}
        placements = [r["FEN"].split(" ")[0] for r in a]
        assert len(set(placements)) == len(placements)

    def test_normalise_makes_white_the_side_to_move(self):
        board = chess.Board()
        board.push_san("e4")
        assert normalise(board).turn == chess.WHITE


class TestBoards:
    @pytest.mark.parametrize("c,sizes", [(3, [4, 4, 4]), (8, [2, 2, 2, 2, 1, 1, 1, 1])])
    def test_groups(self, c, sizes):
        groups = piece_channel_groups(c)
        assert [len(g) for g in groups] == sizes
        assert sum(groups, []) == list("PNBRQKpnbrqk")

    @pytest.mark.parametrize("c", [3, 6, 8, 12])
    def test_every_piece_is_in_exactly_one_channel(self, c):
        board = chess.Board()
        grids = board_to_value_grids(board.fen(), c)
        assert grids.shape == (c, 8, 8)
        assert (
            (grids > 0).sum(axis=0)
            == (np.arange(8)[:, None] < 2) | (np.arange(8)[:, None] > 5)
        ).all()
        if c == 12:
            assert set(np.unique(grids)) == {0, 1}

    def test_white_king_is_on_the_bottom_row(self):
        grids = board_to_value_grids(chess.Board().fen(), 12)
        assert grids[5, 7, 4] == 1  # channel K, rank 1, e-file

    @pytest.mark.parametrize("c", [3, 12])
    def test_items(self, csv_path, glyphs, c):
        data = ChessBoards(csv_path, "train", c, glyphs, image_size=64)
        image, targets = data[0]
        assert image.shape == (c, 64, 64)
        assert 0.0 <= image.min() and image.max() <= 1.0
        assert targets["cls"].item() in (0, 1)
        assert targets["piece_map"].shape == (64,)
        assert targets["attack_maps"].shape == (128,)
        assert torch.equal(image, data[0][0])  # same glyphs each time
        assert not torch.equal(image, data[1][0])

    def test_splits_and_limit(self, csv_path, glyphs):
        sizes = {
            s: len(ChessBoards(csv_path, s, 3, glyphs))
            for s in ("train", "val", "test")
        }
        assert sizes == {"train": 32, "val": 4, "test": 4}
        assert len(ChessBoards(csv_path, "train", 3, glyphs, limit=5)) == 5

    def test_digit_bins_keep_the_value_readable(self, csv_path, glyphs):
        """With bins, the digit class still tells the value: C = 12 draws an
        empty square from 0-4 and a piece from 5-9."""
        images, digits = glyphs
        constant = images.clone()
        for d in range(10):  # glyph of digit d = constant opacity d / 10
            constant[digits == d] = int(255 * d / 10)
        data = ChessBoards(csv_path, "train", 12, (constant, digits), image_size=64)
        image, _ = data[0]
        values = board_to_value_grids(data.rows[0]["FEN"], 12)
        cells = image.reshape(12, 8, 8, 8, 8)[:, :, 4, :, 4]  # one pixel per cell
        background = torch.from_numpy(np.where(data.dark, 180 / 255, 240 / 255))
        ink = torch.from_numpy(data.dark.astype(np.float32))
        opacity = (cells - background) / (ink - background)
        assert ((opacity > 0.45) == torch.from_numpy(values > 0)).all()

    def test_ink_margins(self):
        pool = np.zeros((2, 5, 6), dtype=np.float32)
        pool[0, 1:3, 2:5] = 0.5  # the second glyph has no ink
        assert _ink_margins(pool).tolist() == [[1, 2, 2, 1], [0, 0, 0, 0]]

    def test_shifted_image_is_pinned(self, csv_path, framed_glyphs):
        """Guards the RNG draw order (bins, glyphs, dy, dx) the paper used."""
        image = ChessBoards(csv_path, "train", 12, framed_glyphs)[0][0]
        digest = hashlib.sha256(image.numpy().tobytes()).hexdigest()
        assert digest.startswith("997b272a7c8d558f")

    def test_roll_cells_is_np_roll_per_cell(self):
        rng = np.random.default_rng(0)
        alpha = rng.random((3, 4, 5, 7), dtype=np.float32)  # non-square cells
        dy, dx = rng.integers(-9, 10, (2, 3, 4))  # also beyond the cell size
        expected = np.stack(
            [
                np.roll(a, s, axis=(0, 1))
                for a, s in zip(alpha.reshape(12, 5, 7), zip(dy.flat, dx.flat))
            ]
        ).reshape(alpha.shape)
        assert np.array_equal(_roll_cells(alpha, dy, dx), expected)

    def test_shift_moves_each_digit_whole_within_its_square(
        self, csv_path, framed_glyphs
    ):
        """The shift moves the ink of each square without cutting it off or
        wrapping it around, the same way on every call, and keeps the glyphs
        of the unshifted image."""

        def squares(data: ChessBoards) -> torch.Tensor:
            """Item 0 as ``(C, 8, 8, cell, cell)`` squares."""
            image = data[0][0]
            assert torch.equal(image, data[0][0])  # the same shifts each time
            return image.reshape(12, 8, 16, 8, 16).permute(0, 1, 3, 2, 4)

        data = ChessBoards(csv_path, "train", 12, framed_glyphs)
        unshifted = ChessBoards(
            csv_path, "train", 12, framed_glyphs, shift_digits=False
        )
        shifted, still = squares(data), squares(unshifted)
        assert not torch.equal(shifted, still)
        # The same pixels in each square, only moved: the same glyphs.
        sort = lambda s: s.flatten(3).sort().values
        assert torch.equal(sort(shifted), sort(still))
        # The ink keeps its height and width, so none wrapped around.
        background = torch.from_numpy(np.where(data.dark, DARK, LIGHT)).float()
        background = background[:, :, None, None]
        margins = [
            _ink_margins((s != background).flatten(0, 2).numpy()).reshape(-1, 2, 2)
            for s in (shifted, still)
        ]
        assert (margins[0].sum(-1) == margins[1].sum(-1)).all()
        assert (margins[0] != margins[1]).any()


class TestPieceAndAttackMaps:
    def test_pieces_match_the_image_channels(self, csv_path, glyphs):
        """The piece targets are in the layout of the channels (C = 12)."""
        fen = ChessBoards(csv_path, "train", 12, glyphs).rows[-1]["FEN"]
        piece_map, _ = piece_and_attack_maps(fen)
        grids = board_to_value_grids(fen, 12)
        assert all((grids[i] == (piece_map == i + 1)).all() for i in range(12))

    def test_start_position(self):
        piece_map, attack_maps = piece_and_attack_maps(chess.Board().fen())
        assert piece_map[7, 4] == 6 and piece_map[0, 4] == 12  # K on e1, k on e8
        assert (piece_map[6] == 1).all() and (piece_map[1] == 7).all()  # pawns
        assert (piece_map[2:6] == 0).all()
        assert (attack_maps[0, 5] == 1).all() and (attack_maps[0, 3] == 0).all()
        assert (attack_maps[1, 2] == 1).all() and (attack_maps[1, 4] == 0).all()

    def test_attacks_follow_the_pieces(self):
        # A white rook on a1 and the two kings.
        piece_map, attack_maps = piece_and_attack_maps("k7/8/8/8/8/8/8/R6K b - - 0 1")
        assert piece_map[7, 0] == 4
        assert (attack_maps[0, :7, 0] == 1).all()  # the a-file above the rook
        assert attack_maps[0, 7, 0] == 0  # not its own square
        assert (attack_maps[0, 7, 1:7] == 1).all()  # first rank up to the king
        assert attack_maps[1, 1, 1] == 1 and attack_maps[1, 7, 0] == 0  # black king


class TestRunConfig:
    @pytest.mark.parametrize("k", [0, 6, 12])
    def test_fusion_depths_differ_only_in_k(self, k):
        cfg = model_config(12, k)
        assert cfg.encoder.fusion_depth == k
        assert cfg.encoder.backbone == "dino_base"
        assert cfg.encoder.finetune.r == 8
        assert cfg.encoder.finetune.train_patch_embed == (k == 0)

    def test_early_fusion_with_three_channels_keeps_the_patch_embedding(self):
        assert not model_config(3, 0).encoder.finetune.train_patch_embed


class TestAuxiliaryTasks:
    def test_trains_the_auxiliary_heads(self, tmp_path, csv_path, glyphs):
        cfg = small_config(6)
        train = TrainConfig(
            epochs=1,
            batch_size=2,
            warmup_steps=1,
            num_workers=0,
            precision="32-true",
            out_dir=str(tmp_path),
        )
        data = ChessBoards(csv_path, "train", 6, glyphs, image_size=32, limit=4)
        module = fit(
            cfg,
            data,
            ChessBoards(csv_path, "val", 6, glyphs, image_size=32),
            train_config=train,
            accelerator="cpu",
            devices=1,
            logger=False,
            enable_progress_bar=False,
            enable_model_summary=False,
        )
        metrics = module.trainer.callback_metrics
        assert torch.isfinite(metrics["val/loss"])
        assert "val/piece_map/accuracy" in metrics and "val/attack_maps/ap" in metrics

        # ``fit`` seeds with ``TrainConfig.seed`` (0) before it builds the
        # module, so a module built under the same seed is its initial state.
        torch.manual_seed(0)
        initial = McDINOModule(cfg.model_dump()).state_dict()
        trained = module.state_dict()
        heads = [
            n
            for n in trained
            if n.startswith("model.") and ("piece_map" in n or "attack_maps" in n)
        ]
        assert len(heads) == 4  # weight and bias of the two heads (not their EMA)
        assert all(not torch.equal(trained[n], initial[n]) for n in heads)

        with torch.no_grad():
            out = module.eval()(torch.stack([data[0][0], data[1][0]]))
        assert out["logits"].shape == (2, 2)
        assert out["piece_logits"].shape == (2, 64, 13)
        assert out["attack_logits"].shape == (2, 128)
