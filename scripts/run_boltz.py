"""Run the archived cyclic Boltz-2 structure policy through its native CLI."""

import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from boltz import main as native
from boltz.data.module.inferencev2 import PredictionDataset

SEED = 20261109


def configure():
    trainer = native.Trainer

    def prediction_trainer(*args, **kwargs):
        kwargs["logger"] = False
        return trainer(*args, **kwargs)

    getitem = PredictionDataset.__getitem__

    def seeded_features(self, index):
        random.seed(SEED)
        np.random.seed(SEED)
        torch.random.default_generator.manual_seed(SEED)
        return getitem(self, index)

    load = native.Boltz2.load_from_checkpoint

    def cyclic_load(*args, **kwargs):
        kwargs["cyclic_pos_enc"] = True
        return load(*args, **kwargs)

    predict = native.Boltz2.predict_step

    def seeded_step(self, batch, batch_idx, dataloader_idx=0):
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED)
        start = time.monotonic()
        result = predict(self, batch, batch_idx, dataloader_idx)
        if self.device.type == "cuda" and not result.get("exception", False):
            torch.cuda.synchronize()
        audit = os.environ.get("BOLTZ_SEED_AUDIT")
        if audit:
            event = {
                "entry_id": batch["record"][0].id, "seed": SEED,
                "wall_seconds": time.monotonic() - start, "cyclic_pos_enc": True,
                "exception": bool(result.get("exception", False)),
            }
            with Path(audit).open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(event) + "\n")
        return result

    native.Trainer = prediction_trainer
    PredictionDataset.__getitem__ = seeded_features
    native.Boltz2.load_from_checkpoint = cyclic_load
    native.Boltz2.predict_step = seeded_step


if __name__ == "__main__":
    configure()
    native.cli()
