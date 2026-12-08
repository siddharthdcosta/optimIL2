"""What every training phase shares: one optimisation loop and the scores it reports.

The phases (pre_lone_ions, pre_pairs, il_finetune) differ in their data, in
which parameters train and in their learning rate. Each builds a model and a
stream of batches and hands them to `fit`.

Decisions:
- Validation hides the same labels every time. Its masks are a function of
  (seed, ion, draw number) like the training masks, with its own seed, so a
  validation loss moves only because the model moved, and two models are
  scored on identical masks.
- The checkpoint kept is the one with the lowest validation loss, not the
  last. `Config.patience` stops a phase once that loss has stopped
  improving; 0 runs the full `Config.steps`.
- One optimiser group for the backbone at `Config.lr` and one for the ion
  heads at `head_lr_multiplier` times that: the heads start from nothing
  and the backbone from a pretrained state. A frozen backbone gets no group.
- Losses are logged per sign. Anions are the scarce side of the data (a few
  hundred against a few thousand cations), and a loss averaged over both
  signs hides how they do.
- The loss is also reported by time (`loss_by_time`). The average over
  times is dominated by early times, where nothing can be predicted; what
  decides whether samples are valid is the loss when little is left hidden.
- Whether the exchange carries anything is measured, not read off a gate:
  `partner_information` scores the same ion under the same masks with its
  true partner, with another salt's partner and with its partner hidden.
"""

import json
import math
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import torch
from torch import Tensor

from optimil2.model.config import Config, save_checkpoint
from optimil2.model.data import Batch, LoneIons, Salts, State
from optimil2.model.flow import IonPairFlow, Terms, corrupt, draw_times, hide, objective, score

VALIDATION_SEED = 20_261_208  # keeps validation masks apart from every training seed


def forward(model: IonPairFlow, batch: Batch, seed: int, draw: int) -> tuple[Tensor, Terms, State]:
    """Hide labels of `batch` as (seed, draw) dictate and score the model on them: (loss per ion, terms, state)."""
    config = model.config
    state = corrupt(batch, draw_times(batch, config, seed, draw), config, seed, draw)
    with torch.autocast(batch.atoms.device.type, dtype=torch.bfloat16, enabled=config.amp and batch.atoms.is_cuda):
        logits = model(state)
    terms = score(logits, batch, state, config)
    return objective(terms, batch, config), terms, state
