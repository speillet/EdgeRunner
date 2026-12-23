# EdgeRunner. `just` lists the recipes; Hydra overrides go after the recipe name:
#   just smoke data_root=/data gsd=0.8 patch_size=512
# Install just once: uv tool install rust-just

sam_ckpt := "checkpoints/sam_vit_b_01ec64.pth"

default:
    @just --list

# submodules (https), Python env, git hooks, SAM ViT-B checkpoint
setup: submodules
    uv sync --locked --extra clearml
    uv run pre-commit install
    mkdir -p checkpoints
    test -f {{sam_ckpt}} || curl -L --fail -o {{sam_ckpt}} https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth

# synthetic dataset in data/toy (same layout as the real data)
toy:
    uv run python -m edgerunner.data.toy data/toy

# sam_road + its `sam` submodule (declared over SSH upstream: forced to https)
submodules:
    git submodule update --init third_party/sam_road
    git -C third_party/sam_road config submodule.sam.url https://github.com/htcr/segment-anything-road.git
    git -C third_party/sam_road submodule update --init sam

# unit tests + lint + format check + types (what the CI runs)
test:
    uv run pytest -q
    uv run ruff check src tests
    uv run ruff format --check src tests
    uv run pyright

# calculs en mémoire : pas de checkpoint, de dataset sur disque ni de modèle SAM
unit:
    uv run pytest -q tests/test_sampling.py tests/test_transforms.py tests/test_batch.py tests/test_imports.py tests/test_augment.py tests/test_metrics.py tests/test_topology.py tests/test_losses.py tests/test_schedule.py

# format and auto-fix the code
fmt:
    uv run ruff format src tests
    uv run ruff check --fix src tests

# overlays + label stats + throughput (outputs/smoke; Hydra overrides, see configs/data.yaml)
smoke *args:
    uv run python -m edgerunner.smoke {{args}}

# SAM-Road++ for `steps` steps, configs/train.yaml over configs/data.yaml (--config, --out, key=value)
train *args:
    uv run python -m edgerunner.train {{args}}

# metrics.json of a checkpoint on fold 0: just validate <run>/last.ckpt --config <yaml> --out <run>
validate *args:
    uv run python -m edgerunner.validate {{args}}

# visual report of a checkpoint, predicted graph against BD TOPO (diagnostic, never a score):
# just report <run>/last.ckpt [--out DIR] [--data-root DIR] [--figures N] [--infer key=value...]
report *args:
    uv run python -m edgerunner.report {{args}}

# debug only, on this machine's GPU without Slurm: configs/train.yaml cut to 20 steps, then scored
# (outputs/debug/<time>, debug.json). 12 GB GPU: 512 px at 0.8 m/px; the real 1024 px at 0.4 m
# fit the A40s: just cluster debug. Overrides after the recipe win: just debug data_root=...
debug *args:
    test -f data/toy/index/tiles.parquet || uv run python -m edgerunner.data.toy data/toy
    uv run python -m edgerunner.debug data_root=data/toy gsd=0.8 patch_size=512 {{args}}

# tiles.parquet + windows.parquet with road_graph_extractor's folds: just index <cog_dir> <out>
index *args:
    uv run python -m edgerunner.data.index {{args}}

# SLURM job on the internal cluster, mode = smoke, debug, trial or report (a sbatch/<mode>.slurm):
# copy of the code on the store, then sbatch sbatch/<mode>.slurm from that copy
# (trial: just cluster trial <bundle>; report: just cluster report $DS/runs/<job_id>)
cluster mode="smoke" *args:
    bash sbatch/submit.sh {{mode}} {{args}}

# my SLURM jobs, with the full name of the trials and the parameters they change
jobs:
    squeue --me --format="%.9i %.24j %.2t %.11M %.12l %k"
