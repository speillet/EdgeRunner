"""Planning du LR et groupes de weight decay, sans SAM ni Lightning."""

from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from edgerunner.models.schedule import decay_groups, lr_factor, warmup_steps

TRAIN_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "train.yaml"


def test_warmup_then_cosine_down_to_the_floor() -> None:
    total, warmup = 100, 10
    f = [lr_factor(s, total, warmup, 0.01) for s in range(total)]
    assert f[0] == pytest.approx(0.1) and f[warmup - 1] == pytest.approx(1.0)
    assert all(a < b for a, b in zip(f[: warmup - 1], f[1:warmup], strict=True))
    assert f[warmup] == pytest.approx(1.0) and f[-1] == pytest.approx(0.01)
    assert all(a >= b for a, b in zip(f[warmup:-1], f[warmup + 1 :], strict=True))
    assert lr_factor(total + 50, total, warmup, 0.01) == pytest.approx(0.01)  # past the end


def test_warmup_steps() -> None:
    assert warmup_steps(100, 0.0) == 0 and lr_factor(0, 100, 0) == 1.0
    assert warmup_steps(100, 0.03) == 3 and warmup_steps(10, 0.001) == 1
    assert warmup_steps(1, 0.5) == 0 and warmup_steps(4, 1.0) == 3  # never the whole run


def test_resumed_scheduler_continues_the_curve() -> None:
    def make() -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]:
        opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(2, 2))], lr=1.0)
        return opt, torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, 50, 5, 0.1))

    opt, sched = make()
    for _ in range(20):
        opt.step()
        sched.step()
    opt2, sched2 = make()
    opt2.load_state_dict(opt.state_dict())
    sched2.load_state_dict(sched.state_dict())
    assert sched2.get_last_lr() == pytest.approx(sched.get_last_lr())
    for o, s in ((opt, sched), (opt2, sched2)):
        o.step()
        s.step()
    assert sched2.get_last_lr() == pytest.approx(sched.get_last_lr())
    assert sched.get_last_lr()[0] == pytest.approx(lr_factor(21, 50, 5, 0.1))


def test_decay_groups_keep_lrs_and_spare_biases_norms_and_positions() -> None:
    lin, norm = torch.nn.Linear(3, 4), torch.nn.LayerNorm(4)
    pos = torch.nn.Parameter(torch.zeros(1, 4, 4))
    frozen = torch.nn.Parameter(torch.zeros(4, 4), requires_grad=False)
    groups = [
        {"params": [lin.weight, lin.bias, pos, frozen], "lr": 0.1, "betas": (0.5, 0.5)},
        {"params": list(norm.parameters()), "lr": 1.0},
    ]
    out = decay_groups(groups, 0.05, no_decay={id(pos)})
    assert [(g["lr"], g["weight_decay"], len(g["params"])) for g in out] == [
        (0.1, 0.05, 1),
        (0.1, 0.0, 2),
        (1.0, 0.0, 2),
    ]
    assert out[0]["params"][0] is lin.weight and set(out[0]) == {"params", "lr", "weight_decay"}
    assert any(p is pos for p in out[1]["params"])


def test_train_config_warms_up_then_decays_with_weight_decay() -> None:
    """configs/train.yaml: AdamW with weight decay, 3 % warmup, cosine down to 1 % of the LR.
    The paper's constant LR left most graphs empty at a trial's budget on the local pilot."""
    optim = OmegaConf.load(TRAIN_CONFIG).optim
    total = 1000
    warmup = warmup_steps(total, optim.warmup_frac)
    f = [lr_factor(s, total, warmup, optim.min_lr_factor) for s in range(total)]
    assert optim.weight_decay == pytest.approx(0.05) and warmup == 30
    assert f[0] == pytest.approx(1 / 30) and f[warmup - 1] == pytest.approx(1.0)
    assert f[-1] == pytest.approx(0.01)
