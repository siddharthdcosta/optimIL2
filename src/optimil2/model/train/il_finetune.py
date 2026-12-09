"""Phase 3: train on the real ionic liquids.

The target distribution: a few thousand measured cation-anion pairs
(data/build/IL/graphs/), with validation cations that no training salt
contains. The model arrives from phase 2 with ion heads already trained on
PubChem salts, or from phase 1 with a backbone only, or from nothing.

Decisions:
- Lone ions are interleaved. For every batch of salts, `lone_fraction` as
  many single IL ions are added with no partner. The salts repeat a few
  anions hundreds of times; the lone ions show each distinct ion equally
  often, and they keep the "nobody there" input of the exchange in use so
  the model still works on one ion alone.
- The same three starts are comparable. With `start=None` the model is built
  from the vocabulary of the IL graphs and trained from scratch (the
  IL-only control); otherwise it continues the checkpoint, adding fresh ion
  heads if the checkpoint has none or has a different exchange.
- The size prior saved with the checkpoint is the joint histogram of
  (cation size, anion size) over the training salts: a sampler needs
  nothing but the checkpoint folder.
"""

from pathlib import Path

import torch

from optimil2.data.build.il_graphs import IL_GRAPHS_DIR
from optimil2.data.molgraph import Vocab
from optimil2.model.config import Config
from optimil2.model.data import SizePrior, check_numbering, epoch, join, load_salts
from optimil2.model.flow import IonPairFlow
from optimil2.model.train import fit, fixed_batches

# The backbone trains, at a peak rate of 3e-4 (the heads at ten times that). Measured validation loss
# on held-out ILs (docs/model_results.md): 0.5845 with the backbone frozen at 1e-5, which was the first
# plan; 0.5625 frozen at 1e-4; 0.5500 training at 1e-4; 0.5467 training at 3e-4.
DEFAULTS = {
    "lr": 3e-4,
    "freeze_backbone": False,
    "steps": 6_000,
    "batch_size": 128,
    "eval_every": 250,
    "warmup_steps": 200,
    "ion_heads": True,
    "lone_fraction": 0.25,
}


def train(out: Path, start: Path | None, data: Path = IL_GRAPHS_DIR, device: str = "cuda", **settings) -> dict:
    """Train on the real IL pairs, from the checkpoint folder `start` or from scratch, into `out`.

    `data` is the IL graph build. `settings` override DEFAULTS and the
    settings of the checkpoint.
    """
    settings = {**DEFAULTS, **settings}
    if start is None:
        model = IonPairFlow(Config.for_vocab(Vocab.load(data / "vocab.json"), **settings)).to(device)
    else:
        model = IonPairFlow.from_checkpoint(start, device, **settings)
        check_numbering(model.config.vocab(), data)
    config = model.config
    torch.manual_seed(config.seed)
    training, held_out = load_salts(data, "train").to(device), load_salts(data, "val").to(device)
    lone = training.lone()
    extra = int(round(config.lone_fraction * config.batch_size))
    validation = {"val": fixed_batches(held_out, config.batch_size), "val_ions": fixed_batches(held_out.lone(), 256)}

    def batches(number: int):
        singles = iter(()) if extra == 0 else forever(number)
        for rows in epoch(training.sizes, config.batch_size, config.seed, number):
            batch = training.batch(rows)
            yield batch if extra == 0 else join(batch, lone.batch(next(singles)))

    def forever(number: int):
        again = 0
        while True:  # the lone ions are far fewer than the salts, so they go round several times per pass
            yield from epoch(lone.sizes, extra, config.seed + 1, number * 1_000 + again)
            again += 1

    identity = {"phase": "il_finetune", "data": str(data), "start": start.name if start else None}
    return fit(model, batches, validation, out, identity, size_prior=SizePrior.from_salts(training).joint)
