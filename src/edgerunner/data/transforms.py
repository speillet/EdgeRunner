"""Opérations sur les labels d'un exemple, indépendantes des entrées/sorties et de SAM."""

import numpy as np


def pixel_index(coords: np.ndarray) -> np.ndarray:
    """Indice du pixel qui contient chaque coordonnée pixel continue : le pixel k couvre [k, k + 1).

    Une coordonnée à moins de 1e-6 px d'un coin de pixel compte comme sur ce coin : les sommets
    de la BD TOPO, au centimètre, tombent souvent sur des coins, et l'erreur d'arrondi de la
    transformation inverse ne doit pas choisir leur côté.
    """
    return np.floor(np.asarray(coords) + 1e-6).astype(np.int64)


def visible_pairs(points: np.ndarray, pairs: np.ndarray, pixel_valid: np.ndarray) -> np.ndarray:
    """Vrai si les deux points (x,y), arrondis au pixel le plus proche, sont visibles."""
    rc = np.floor(points[:, ::-1] + 0.5).astype(int)
    height, width = pixel_valid.shape
    inside = ((rc >= 0) & (rc < [height, width])).all(axis=1)
    clipped = np.clip(rc, 0, [height - 1, width - 1])
    point_valid = inside & pixel_valid[clipped[:, 0], clipped[:, 1]]
    return point_valid[pairs].all(axis=-1)


def rotate_points(points: np.ndarray, rot: int, size: int) -> np.ndarray:
    """Points (x, y) d'un patch `size`² après `np.rot90(a, rot, (0, 1))` de ses images.

    Un quart de tour envoie le pixel (x, y) en (y, size − 1 − x).
    """
    out = np.array(points, copy=True)
    for _ in range(rot % 4):
        out[:, 0], out[:, 1] = out[:, 1].copy(), size - 1 - out[:, 0]
    return out


def mirror_points(points: np.ndarray, size: int) -> np.ndarray:
    """Points (x, y) d'un patch `size`² après `np.flip(a, 1)` de ses images : x → size − 1 − x."""
    out = np.array(points, copy=True)
    out[:, 0] = size - 1 - out[:, 0]
    return out
