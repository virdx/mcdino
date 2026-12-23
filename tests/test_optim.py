"""Tests for the optimizer recipe: Muon on the LoRA matrices, AdamW on the rest."""

import pytest
import torch
import torch.nn as nn

from mcdino import McDINO, McDINOConfig
from mcdino.config import (
    ClsHead,
    Encoder,
    Frozen,
    LoRA,
)
from mcdino.optim import (
    MuonAdamW,
    OptimizerConfig,
    build_optimizer,
    newton_schulz_orthogonalize,
    split_lora_parameters,
)


def _model(lora: bool = True) -> McDINO:
    finetune: Frozen | LoRA = Frozen()
    if lora:
        finetune = LoRA(
            r=4,
            lora_alpha=8,
            lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj"],
        )
    encoder = Encoder(backbone="dino_small", fusion_depth=6, finetune=finetune)
    cfg = McDINOConfig(
        channels=["a", "b", "c", "d"],
        encoder=encoder,
        tasks={
            "cls": ClsHead(num_classes=3),
        },
    )
    return McDINO(cfg)


class TestOptimizerConfig:
    def test_defaults_are_the_paper_learning_rates(self):
        cfg = OptimizerConfig()
        assert cfg.muon_lr == 5e-4
        assert cfg.adamw_lr == 5e-4


class TestSplitLoraParameters:
    def test_every_trainable_parameter_is_in_exactly_one_group(self):
        model = _model()
        lora, rest = split_lora_parameters(model)
        trainable = [p for p in model.parameters() if p.requires_grad]
        assert len(lora) + len(rest) == len(trainable)
        assert {id(p) for p in lora} | {id(p) for p in rest} == {
            id(p) for p in trainable
        }
        assert not {id(p) for p in lora} & {id(p) for p in rest}

    def test_lora_group_holds_exactly_the_lora_matrices(self):
        model = _model()
        lora, _ = split_lora_parameters(model)
        names = {id(p): n for n, p in model.named_parameters()}
        assert lora
        assert all("lora_" in names[id(p)] and p.ndim == 2 for p in lora)
        expected = [n for n, p in model.named_parameters() if "lora_" in n]
        assert len(lora) == len(expected)

    def test_fusion_and_head_go_to_the_rest(self):
        model = _model()
        _, rest = split_lora_parameters(model)
        rest_ids = {id(p) for p in rest}
        assert id(model.encoder.fusion.proj.weight) in rest_ids
        assert all(id(p) in rest_ids for p in model.tasks["cls"].parameters())

    def test_frozen_parameters_are_in_no_group(self):
        model = _model()
        lora, rest = split_lora_parameters(model)
        grouped = {id(p) for p in lora} | {id(p) for p in rest}
        frozen = [p for p in model.parameters() if not p.requires_grad]
        assert frozen
        assert not any(id(p) in grouped for p in frozen)

    def test_frozen_backbone_has_an_empty_lora_group(self):
        lora, rest = split_lora_parameters(_model(lora=False))
        assert lora == []
        assert rest


class TestBuildOptimizer:
    def test_groups_and_learning_rates(self):
        opt = build_optimizer(_model(), OptimizerConfig(muon_lr=1e-3, adamw_lr=2e-3))
        groups = {g["name"]: g for g in opt.param_groups}
        assert set(groups) == {"muon", "adamw", "adamw_no_decay"}
        assert groups["muon"]["lr"] == 1e-3
        assert groups["adamw"]["lr"] == 2e-3
        assert groups["adamw_no_decay"]["lr"] == 2e-3
        assert groups["adamw_no_decay"]["weight_decay"] == 0.0
        assert all(p.ndim < 2 for p in groups["adamw_no_decay"]["params"])

    def test_without_lora_there_is_no_muon_group(self):
        opt = build_optimizer(_model(lora=False), OptimizerConfig())
        assert "muon" not in {g["name"] for g in opt.param_groups}

    def test_one_step_changes_every_trainable_parameter_and_no_frozen_one(self):
        torch.manual_seed(0)
        model = _model().train()
        opt = build_optimizer(model, OptimizerConfig())
        before = {n: p.detach().clone() for n, p in model.named_parameters()}
        # Two steps: LoRA's B matrix starts at zero, so A has no gradient at
        # step one.
        for _ in range(2):
            opt.zero_grad()
            model(torch.randn(2, 4, 2, 32, 32))["logits"].square().sum().backward()
            opt.step()
        for name, p in model.named_parameters():
            changed = not torch.equal(before[name], p.detach())
            assert changed == p.requires_grad, name


class TestMuonAdamW:
    def test_newton_schulz_makes_singular_values_near_one(self):
        torch.manual_seed(0)
        for shape in [(64, 8), (8, 64), (32, 32)]:
            out = newton_schulz_orthogonalize(torch.randn(shape))
            s = torch.linalg.svdvals(out.float())
            assert s.min() > 0.3 and s.max() < 1.6, (shape, s.min(), s.max())

    def test_newton_schulz_rejects_non_matrices(self):
        with pytest.raises(ValueError, match="2-D"):
            newton_schulz_orthogonalize(torch.randn(4, 4, 3))

    def test_muon_rejects_non_matrices(self):
        conv = nn.Conv2d(2, 2, 3)
        with pytest.raises(ValueError, match="2-D parameters only"):
            MuonAdamW(muon_params=[conv.weight], adamw_params=[])

    def test_no_parameters_raises(self):
        with pytest.raises(ValueError, match="no parameters"):
            MuonAdamW(muon_params=[], adamw_params=[])

    def test_muon_update_rms_matches_adamw_scale(self):
        """The update has per-element RMS of about 0.2 * lr for any shape."""
        torch.manual_seed(0)
        lr = 1e-2
        for shape in [(64, 8), (8, 64), (48, 48)]:
            w = nn.Parameter(torch.randn(shape))
            opt = MuonAdamW([w], [], OptimizerConfig(muon_lr=lr, weight_decay=0.0))
            before = w.detach().clone()
            w.grad = torch.randn(shape)
            opt.step()
            rms = (w.detach() - before).square().mean().sqrt().item()
            assert 0.1 * lr < rms < 0.3 * lr, (shape, rms)

    def test_adamw_half_matches_torch_adamw(self):
        torch.manual_seed(0)
        ref = nn.Linear(6, 4)
        own = nn.Linear(6, 4)
        own.load_state_dict(ref.state_dict())
        ref_opt = torch.optim.AdamW(
            [
                {"params": [ref.weight], "weight_decay": 0.1},
                {"params": [ref.bias], "weight_decay": 0.0},
            ],
            lr=1e-2,
            betas=(0.9, 0.999),
            eps=1e-8,
        )
        own_opt = MuonAdamW(
            [],
            list(own.parameters()),
            OptimizerConfig(adamw_lr=1e-2, weight_decay=0.1),
        )
        for _ in range(5):
            x = torch.randn(3, 6)
            for layer, opt in ((ref, ref_opt), (own, own_opt)):
                opt.zero_grad()
                layer(x).square().sum().backward()
                opt.step()
        assert torch.allclose(ref.weight, own.weight, atol=1e-6)
        assert torch.allclose(ref.bias, own.bias, atol=1e-6)

    def test_scheduler_scales_all_groups(self):
        opt = build_optimizer(_model(), OptimizerConfig())
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 0.5)
        del sched
        assert all(g["lr"] == pytest.approx(2.5e-4) for g in opt.param_groups)

    def test_state_dict_round_trip_continues_identically(self):
        torch.manual_seed(0)

        def run(resume: bool) -> torch.Tensor:
            torch.manual_seed(1)
            a, b = nn.Linear(6, 2, bias=False), nn.Linear(2, 6)
            opt = MuonAdamW([a.weight], list(b.parameters()))
            for step in range(4):
                if resume and step == 2:
                    fresh = MuonAdamW([a.weight], list(b.parameters()))
                    fresh.load_state_dict(opt.state_dict())
                    opt = fresh
                torch.manual_seed(10 + step)
                opt.zero_grad()
                b(a(torch.randn(3, 6))).square().sum().backward()
                opt.step()
            return torch.cat([a.weight.flatten(), b.weight.flatten()]).detach()

        assert torch.equal(run(resume=False), run(resume=True))
