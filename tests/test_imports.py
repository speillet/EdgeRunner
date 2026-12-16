"""Les briques réutilisables doivent fonctionner sans le sous-module SAM-Road."""

import os
import subprocess
import sys


def test_core_modules_import_without_sam_or_lightning() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import edgerunner.data.augment
import edgerunner.data.batch
import edgerunner.data.sampling
import edgerunner.data.transforms
import edgerunner.data.raster
import edgerunner.models.losses
import edgerunner.models.schedule
import edgerunner.models.topology
assert 'sam_road_model' not in sys.modules
assert 'sam_road_dataset' not in sys.modules
assert 'lightning' not in sys.modules
""",
        ],
        env={**os.environ, "SAM_ROAD_DIR": "/nonexistent/edgerunner-test-sam"},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_sam_road_left_with_pycache_only_is_reported_missing(tmp_path) -> None:
    # what rsync --delete leaves of the submodule from a clone without it (jobs 7098-7100)
    (tmp_path / "sam" / "segment_anything" / "__pycache__").mkdir(parents=True)
    (tmp_path / "__pycache__").mkdir()
    result = subprocess.run(
        [sys.executable, "-c", "import edgerunner._sam_road"],
        env={**os.environ, "SAM_ROAD_DIR": str(tmp_path)},
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "sam_road submodule missing" in result.stderr, result.stderr
