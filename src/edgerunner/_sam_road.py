"""Access to the htcr/sam_road submodule (MIT), a folder of flat modules, not a package.

The IGN labels use two of its modules: `graph_utils` (graph subdivision, crossovers, NMS) and
`dataset.GraphLabelGenerator` (sampling of the TopoNet pairs, edgerunner.data.labels).
`third_party/sam_road` goes on sys.path for their own imports; `dataset.py` is loaded under a
unique name so that it cannot clash with another `dataset` module. Neither needs the `sam`
submodule of sam_road (its SAM model code).
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType

SAM_ROAD_DIR = Path(
    os.environ.get("SAM_ROAD_DIR", Path(__file__).resolve().parents[2] / "third_party" / "sam_road")
)
# files, not folders: rsync of an empty submodule (sbatch/submit.sh) can leave __pycache__/ behind
REQUIRED = ("graph_utils.py", "dataset.py")


def _setup() -> None:
    if not all((SAM_ROAD_DIR / f).is_file() for f in REQUIRED):
        raise ImportError(
            f"sam_road submodule missing or incomplete in {SAM_ROAD_DIR}. Run:\n"
            "  git submodule update --init third_party/sam_road   (or: just submodules)"
        )
    if str(SAM_ROAD_DIR) not in sys.path:
        sys.path.append(str(SAM_ROAD_DIR))  # appended: never shadows installed packages


def _load(name: str, filename: str) -> ModuleType:
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, SAM_ROAD_DIR / filename)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_setup()
graph_utils = importlib.import_module("graph_utils")
sam_dataset = _load("sam_road_dataset", "dataset.py")
