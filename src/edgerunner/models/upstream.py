"""SAM-Road's network (htcr/sam_road `model.py`, MIT), loaded on demand.

`edgerunner._sam_road`, frozen with the labels, puts `third_party/sam_road` on sys.path for
`graph_utils` and `dataset.py`. The network also needs the `sam` submodule (htcr's fork of
segment-anything) on sys.path, since `segment_anything` imports itself absolutely, and a `wandb`
module, imported by `model.py` for an upstream validation hook that SAMRoadPP replaces.
"""

from __future__ import annotations

import importlib.util
import sys
from types import ModuleType

from .._sam_road import SAM_ROAD_DIR

NAME = "sam_road_model"  # unique: never clashes with another `model` module


def sam_road_model() -> ModuleType:
    """`third_party/sam_road/model.py`, imported once."""
    if NAME in sys.modules:
        return sys.modules[NAME]
    sam = SAM_ROAD_DIR / "sam"
    if not (sam / "segment_anything" / "__init__.py").is_file():
        raise ImportError(f"segment_anything missing in {sam}. Run: just submodules")
    if str(sam) not in sys.path:
        sys.path.append(str(sam))  # appended: never shadows installed packages
    if importlib.util.find_spec("wandb") is None:
        sys.modules["wandb"] = ModuleType("wandb")
    spec = importlib.util.spec_from_file_location(NAME, SAM_ROAD_DIR / "model.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[NAME] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[NAME]
        raise
    return module
