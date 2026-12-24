"""Augmentation de couleur d'un batch, sur de petits tenseurs CPU."""

import pytest
import torch

from edgerunner.data.augment import ColorJitter, color_jitter, shadow_mask


def batch(b: int = 2, size: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
    """rgb float [B, H, W, 3] en 0..255, moitié gauche sans image (déjà à 0)."""
    rgb = torch.randint(0, 256, (b, size, size, 3), generator=torch.Generator().manual_seed(0))
    valid = torch.ones(b, size, size, dtype=torch.bool)
    valid[:, :, : size // 2] = False
    return rgb.float() * valid.unsqueeze(-1), valid


def test_shape_range_and_nodata() -> None:
    rgb, valid = batch()
    out = color_jitter(rgb, valid, ColorJitter(p=1.0, blur_p=1.0), torch.Generator().manual_seed(1))
    assert out.shape == rgb.shape and out.dtype == torch.float32 and out.is_contiguous()
    assert out.min() >= 0 and out.max() <= 255
    assert (out[~valid] == 0).all()
    assert not torch.allclose(out[valid], rgb[valid])
    assert torch.equal(rgb, batch()[0])  # input untouched


def test_same_generator_same_images() -> None:
    rgb, valid = batch()
    cfg = ColorJitter(p=1.0, blur_p=0.5)
    a = color_jitter(rgb, valid, cfg, torch.Generator().manual_seed(3))
    b = color_jitter(rgb, valid, cfg, torch.Generator().manual_seed(3))
    assert torch.equal(a, b)


def test_color_off_keeps_the_batch_and_the_generator() -> None:
    rgb, valid = batch()
    gen = torch.Generator().manual_seed(5)
    state = gen.get_state()
    out = color_jitter(rgb, valid, ColorJitter(color=False, p=1.0, blur_p=1.0), gen)
    assert torch.equal(out, rgb)
    assert torch.equal(gen.get_state(), state)  # aucun tirage consommé


def test_null_amplitudes_keep_the_images() -> None:
    rgb, valid = batch()
    cfg = ColorJitter(p=1.0, brightness=0, contrast=0, saturation=0, hue=0, gamma=0, blur_p=0)
    out = color_jitter(rgb, valid, cfg)
    assert torch.allclose(out, rgb, atol=1e-3)


SHADOW_ONLY = ColorJitter(p=0, blur_p=0, shadow_p=1.0, shadow_size=8)


def test_shadows_only_darken_and_keep_nodata() -> None:
    valid = torch.ones(2, 64, 64, dtype=torch.bool)
    valid[:, :8] = False
    rgb = torch.full((2, 64, 64, 3), 200.0) * valid.unsqueeze(-1)
    out = color_jitter(rgb, valid, SHADOW_ONLY, torch.Generator().manual_seed(1))
    assert (out <= rgb + 1e-3).all() and (out[~valid] == 0).all()
    for image in out:
        seen = image[8:]
        assert seen.min() < 0.75 * 200 and seen.max() > 0.95 * 200  # ombre et plein soleil
        assert seen.min() >= (1 - SHADOW_ONLY.shadow_strength) * 200 - 1e-3
        darkest = seen.flatten(0, 1)[seen[..., 0].argmin()]
        assert darkest[2] > darkest[0]  # l'ombre tire vers le bleu
    again = color_jitter(rgb, valid, SHADOW_ONLY, torch.Generator().manual_seed(1))
    assert torch.equal(out, again)


@pytest.mark.parametrize("cover", [0.1, 0.4])
def test_shadow_cover(cover: float) -> None:
    mask = shadow_mask(256, 256, cover, 16, torch.Generator().manual_seed(0))
    assert mask.shape == (256, 256) and mask.min() >= 0 and mask.max() <= 1
    assert mask.mean().item() == pytest.approx(cover, abs=0.05)


def test_no_shadow_draws_nothing() -> None:
    """Sans ombre, les mêmes images qu'avant l'ajout des ombres : le témoin reste comparable."""
    rgb, valid = batch()
    gen, expected = torch.Generator().manual_seed(5), torch.Generator().manual_seed(5)
    color_jitter(rgb, valid, ColorJitter(p=0, blur_p=0), gen)
    torch.rand(4, generator=expected)  # par image : un tirage pour la couleur, un pour le flou
    assert torch.equal(torch.rand(1, generator=gen), torch.rand(1, generator=expected))
