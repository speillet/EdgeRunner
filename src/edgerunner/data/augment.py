"""Augmentation de couleur d'un batch (tenseurs CPU ou GPU), sans SAM ni Lightning.

À appliquer aux batchs d'entraînement seulement (sur la branche SAM-Road, par
`SAMRoadModule.on_after_batch_transfer`) ; les labels ne changent pas. Le miroir, qui touche
aussi les labels, est fait par le dataset.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor
from torchvision.transforms.v2 import functional as TF  # noqa: N812


@dataclass(frozen=True)
class ColorJitter:
    """Amplitudes (section `augment` de la config), tirées indépendamment pour chaque image."""

    color: bool = True  # false : batch inchangé, ni couleur, ni flou, ni ombre
    p: float = 0.8  # part des images dont les couleurs changent
    brightness: float = 0.2  # facteur dans [1 - x, 1 + x]
    contrast: float = 0.2
    saturation: float = 0.2
    hue: float = 0.02  # part du cercle des teintes, dans [-x, x]
    gamma: float = 0.2  # gamma dans [1 - x, 1 + x]
    blur_p: float = 0.1  # part des images floutées
    blur_sigma: float = 1.0  # écart-type maximal du flou gaussien, en pixels du patch
    shadow_p: float = 0.0  # part des images avec des ombres simulées (0 : aucune, aucun tirage)
    shadow_strength: float = 0.7  # part de lumière ôtée au plus ; au moins 0,3 (ou ce maximum)
    shadow_cover: float = 0.4  # part de l'image à l'ombre au plus ; au moins 0,1 (ou ce maximum)
    shadow_size: float = 32.0  # taille des taches d'ombre, en pixels du patch, à un facteur 2 près


def _uniform(gen: torch.Generator | None, low: float, high: float) -> float:
    return low + (high - low) * float(torch.rand((), generator=gen))


# Une ombre au sol reçoit encore la lumière du ciel : elle perd moins de bleu que de rouge.
SHADOW_RGB = (1.0, 0.95, 0.85)


def shadow_mask(
    height: int,
    width: int,
    cover: float,
    size: float,
    gen: torch.Generator | None,
    device: torch.device | str = "cpu",
) -> Tensor:
    """Taches irrégulières à bord doux, comme des ombres d'arbres : [H, W] dans 0..1.

    Un bruit gaussien tiré sur une grille de maille `size` px (sur CPU, donc reproductible) est
    agrandi sur `device`, puis seuillé pour couvrir environ la part `cover` de l'image.
    """
    grid = [max(2, math.ceil(n / size) + 1) for n in (height, width)]
    noise = torch.randn((1, 1, *grid), generator=gen).to(device)
    field = F.interpolate(noise, size=(height, width), mode="bicubic", align_corners=True)[0, 0]
    coarse = field[:: max(1, height // 128), :: max(1, width // 128)]
    level = torch.quantile(coarse.flatten(), 1.0 - cover)
    return torch.sigmoid((field - level) / 0.05)


def _shadow(img: Tensor, cfg: ColorJitter, gen: torch.Generator | None) -> Tensor:
    """img float [3, H, W] en 0..1, assombrie dans des taches ; les labels ne changent pas."""
    strength = _uniform(gen, min(0.3, cfg.shadow_strength), cfg.shadow_strength)
    cover = _uniform(gen, min(0.1, cfg.shadow_cover), cfg.shadow_cover)
    size = cfg.shadow_size * 2.0 ** _uniform(gen, -1.0, 1.0)
    mask = shadow_mask(img.shape[1], img.shape[2], cover, size, gen, img.device).to(img)
    tint = torch.tensor(SHADOW_RGB).to(img)
    return img * (1.0 - strength * tint[:, None, None] * mask)


def _jitter(img: Tensor, cfg: ColorJitter, gen: torch.Generator | None) -> Tensor:
    """img float [3, H, W] en 0..1 ; une amplitude nulle laisse l'image intacte."""
    if cfg.brightness > 0:
        img = TF.adjust_brightness(img, _uniform(gen, 1 - cfg.brightness, 1 + cfg.brightness))
    if cfg.contrast > 0:
        img = TF.adjust_contrast(img, _uniform(gen, 1 - cfg.contrast, 1 + cfg.contrast))
    if cfg.saturation > 0:
        img = TF.adjust_saturation(img, _uniform(gen, 1 - cfg.saturation, 1 + cfg.saturation))
    if cfg.hue > 0:
        img = TF.adjust_hue(img.clamp(0.0, 1.0), _uniform(gen, -cfg.hue, cfg.hue))
    if cfg.gamma > 0:
        img = TF.adjust_gamma(img.clamp(0.0, 1.0), _uniform(gen, 1 - cfg.gamma, 1 + cfg.gamma))
    return img


def color_jitter(
    rgb: Tensor, pixel_valid: Tensor, cfg: ColorJitter, generator: torch.Generator | None = None
) -> Tensor:
    """rgb float [B, H, W, 3] en 0..255 (format du batch) → même format, augmenté par image.

    Les tirages viennent de `generator` (CPU ; RNG global de torch si None). Les pixels sans
    image (`pixel_valid` faux, [B, H, W]) restent à 0, comme à l'inférence. Avec
    `cfg.color` faux, `rgb` est rendu tel quel, sans tirage.
    """
    if not cfg.color:
        return rgb
    out = []
    for img in rgb.permute(0, 3, 1, 2) / 255.0:
        # l'ombre appartient à la scène : avant la radiométrie de la prise de vue
        if cfg.shadow_p > 0 and float(torch.rand((), generator=generator)) < cfg.shadow_p:
            img = _shadow(img, cfg, generator)
        if float(torch.rand((), generator=generator)) < cfg.p:
            img = _jitter(img, cfg, generator)
        if cfg.blur_sigma > 0 and float(torch.rand((), generator=generator)) < cfg.blur_p:
            sigma = _uniform(generator, 0.1, cfg.blur_sigma)
            k = 2 * math.ceil(3 * sigma) + 1
            img = TF.gaussian_blur(img, [k, k], [sigma, sigma])
        out.append(img.clamp(0.0, 1.0))
    images = torch.stack(out) * 255.0 * pixel_valid.unsqueeze(1)
    return images.permute(0, 2, 3, 1).contiguous()
