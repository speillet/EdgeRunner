"""Lecture de fenêtres raster et cache LRU de handles, propre à chaque processus."""

from __future__ import annotations

import os
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import numpy as np

os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("VSI_CACHE", "TRUE")

import rasterio  # noqa: E402
from affine import Affine  # noqa: E402
from rasterio.enums import Resampling  # noqa: E402
from rasterio.windows import Window  # noqa: E402
from rasterio.windows import transform as window_transform  # noqa: E402


@dataclass
class RasterPatch:
    rgb: np.ndarray  # uint8 [P,P,3]
    pixel_valid: np.ndarray  # bool [P,P]
    transform: Affine  # pixel → coordonnées projetées


def window(row: int, col: int, side: int) -> Window:
    return Window.from_slices((row, row + side), (col, col + side))


def patch_transform(src: Any, row: int, col: int, side: int, output_size: int) -> Affine:
    """Pixel → coordonnées projetées du patch `output_size`² lu sur la fenêtre `side`² en (row, col)
    (même convention que `read_patch`)."""
    return window_transform(window(row, col, side), src.transform) @ Affine.scale(
        side / output_size
    )


def read_patch(src: Any, row: int, col: int, side: int, output_size: int) -> RasterPatch:
    """Lit un handle rasterio ; utilisable avec un MemoryFile, sans index ni routes."""
    win = window(row, col, side)
    rgb = src.read(
        (1, 2, 3),
        window=win,
        out_shape=(3, output_size, output_size),
        resampling=Resampling.average,
    )
    pixel_valid = np.any(rgb != 0, axis=0) & (
        src.dataset_mask(
            window=win, out_shape=(output_size, output_size), resampling=Resampling.nearest
        )
        > 0
    )
    transform = patch_transform(src, row, col, side, output_size)
    return RasterPatch(np.moveaxis(rgb, 0, -1), pixel_valid, transform)


class RasterReader:
    """Handles ouverts sous `root`, en cache LRU. Avec `resolution` (m), chaque ouverture vérifie
    la résolution native de la dalle : les conversions mètres → pixels en dépendent."""

    def __init__(self, root: str, cache_size: int = 32, resolution: float | None = None):
        if cache_size < 1:
            raise ValueError("raster_cache_size must be >= 1")
        self.root, self.cache_size, self.resolution = root, cache_size, resolution
        self._pid: int | None = None
        self._sources: OrderedDict[str, Any] = OrderedDict()

    def __getstate__(self) -> dict[str, Any]:
        return {**self.__dict__, "_pid": None, "_sources": OrderedDict()}

    def open(self, uri: str) -> Any:
        if self._pid != os.getpid():
            self.close()
            self._pid = os.getpid()
        if uri not in self._sources:
            src = rasterio.open(f"{self.root}/{uri}")
            if self.resolution is not None and not np.allclose(src.res, self.resolution, rtol=1e-6):
                xres, yres = src.res
                src.close()
                raise ValueError(
                    f"{uri}: native resolution {xres:g} × {yres:g} m, "
                    f"expected {self.resolution:g} m (native_gsd)"
                )
            self._sources[uri] = src
        self._sources.move_to_end(uri)
        if len(self._sources) > self.cache_size:
            _, evicted = self._sources.popitem(last=False)
            evicted.close()
        return self._sources[uri]

    def read(self, uri: str, row: int, col: int, side: int, output_size: int) -> RasterPatch:
        return read_patch(self.open(uri), row, col, side, output_size)

    def valid_fraction(self, uri: str, row: int, col: int, side: int) -> float:
        """Convention IGN RVB nul, sur overview grossier pour le rejet rapide des fenêtres."""
        rgb = self.open(uri).read((1, 2, 3), window=window(row, col, side), out_shape=(3, 32, 32))
        return float(np.any(rgb != 0, axis=0).mean())

    def close(self) -> None:
        for src in self._sources.values():
            src.close()
        self._sources.clear()

    def __del__(self) -> None:
        if hasattr(self, "_sources"):
            self.close()
