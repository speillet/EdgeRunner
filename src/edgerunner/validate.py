"""Score a SAM-Road++ checkpoint on fold 0 with edgerunner.evaluate, the frozen protocol.

    uv run python -m edgerunner.validate RUN/last.ckpt --config RUN/train.yaml --out RUN \
        [--commit SHA] [--data-root DIR] [--max-patches N]

`--config` is the training config of the checkpoint, whose hash and seed go to metrics.json.
metrics.json (in `--out`) gets graph F1 at 5 m and the other scores, the commit and the steps
of the checkpoint. The graph comes from the `infer` settings stored in the checkpoint. The
scores also go to `--out`/tb as `final/<score>` and, when edgerunner.train opened one, to the
run's ClearML task (edgerunner.tracking).
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import torch

from . import tracking
from .evaluate import evaluate
from .train import load_config

log = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> Path:
    from .models.inference import GraphParams, Predictor, load_checkpoint

    parser = argparse.ArgumentParser(description="Score a SAM-Road++ checkpoint on fold 0.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--config", type=Path, required=True, help="training config (YAML)")
    parser.add_argument("--out", type=Path, required=True, help="directory of metrics.json")
    parser.add_argument("--commit", help="commit of the trained code (default: provenance)")
    parser.add_argument("--data-root", help="default: data_root of the training config")
    parser.add_argument("--max-patches", type=int, help="default: data.val_max_patches")
    args = parser.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, meta = load_checkpoint(args.checkpoint, device)
    hp = model.hparams
    origin = dict(hp.get("provenance") or {})
    if args.commit is None and (not origin.get("commit") or origin.get("dirty")):
        parser.error("trained from no commit or from uncommitted changes: pass --commit")
    commit = args.commit or str(origin["commit"])
    data_root = args.data_root or load_config(args.config)[0].data_root
    path = evaluate(
        Predictor(model, GraphParams.from_config(hp.get("infer") or {}, hp["cfg"])),
        data_root,
        args.out,
        commit=commit,
        training_config=args.config,
        steps=int(meta["global_step"]),
        gsd=float(hp["cfg"]["GSD"]),
        patch_size=int(hp["cfg"]["PATCH_SIZE"]),
        max_patches=args.max_patches,
    )
    # the scores also go next to the training curves; results.tsv still reads metrics.json only
    values = tracking.scores(json.loads(path.read_text()))
    try:
        tracking.tensorboard(values, args.out, int(meta["global_step"]))
    except OSError as error:
        log.warning("final scores not written to TensorBoard: %s", error)
    tracking.report(values, args.out)
    print(path)
    return path


if __name__ == "__main__":
    main()
