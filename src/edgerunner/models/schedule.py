"""Planning du LR par pas et groupes de weight decay, sans SAM ni Lightning."""

from __future__ import annotations

import math
from collections.abc import Collection, Iterable, Mapping
from typing import Any


def warmup_steps(total: int, frac: float) -> int:
    """Pas de montée : `frac` du total, au moins 1 si `frac` > 0, jamais tout le total."""
    if frac <= 0:
        return 0
    return min(max(1, round(total * frac)), max(total - 1, 0))


def lr_factor(step: int, total: int, warmup: int, min_factor: float = 0.0) -> float:
    """Multiplicateur du LR de chaque groupe au pas `step` (0 = premier pas) sur `total` pas.

    Montée linéaire de 1/warmup à 1 sur les `warmup` premiers pas, puis cosinus de 1 à
    `min_factor` au dernier pas (`total - 1`), et `min_factor` au-delà. Ne dépend que du pas :
    une reprise avec la même config retrouve la même courbe.
    """
    if step < warmup:
        return (step + 1) / warmup
    span = max(1, total - warmup - 1)
    progress = min(1.0, (step - warmup) / span)
    return min_factor + (1.0 - min_factor) * 0.5 * (1.0 + math.cos(math.pi * progress))


def decay_groups(
    groups: Iterable[Mapping[str, Any]], weight_decay: float, no_decay: Collection[int] = ()
) -> list[dict[str, Any]]:
    """Groupes amont (`params`, `lr`) → mêmes LR, weight decay sur les poids `ndim > 1` seulement.

    Biais, normes (`ndim ≤ 1`) et paramètres dont l'`id` est dans `no_decay` (embeddings de
    position) n'en reçoivent pas. Seuls `params` et `lr` sont repris : les autres clés viennent
    de l'optimiseur amont (Adam) et ne doivent pas régler AdamW. Paramètres gelés écartés.
    """
    out: list[dict[str, Any]] = []
    for group in groups:
        params = [p for p in group["params"] if p.requires_grad]
        decay = [p for p in params if p.ndim > 1 and id(p) not in no_decay]
        keep = [p for p in params if p.ndim <= 1 or id(p) in no_decay]
        for wd, subset in ((weight_decay, decay), (0.0, keep)):
            if subset:
                out.append({"params": subset, "lr": group["lr"], "weight_decay": wd})
    return out
