"""Phase 2: add the ion heads to a pretrained backbone and train them on PubChem salts.

PubChem lists a few hundred thousand salts whose two ions both pass the
filter. They are not ionic liquids, but they are pairs: this phase is where
the exchange between the two ions first has something to learn from, before
the few thousand real ILs.

Decisions:
- The backbone is frozen by default and only the ion heads train (adapters
  per sign and the exchange). `freeze_backbone=False` trains everything,
  the backbone at `lr` and the heads at ten times that.
- A fixed subset, not all salts. Six in ten PubChem salts are halides, so
  the subset is stratified to be half non-halide (data.pubchem_salts).
- Validation salts are held out by cation: no validation cation appears in
  a training salt. A random split would put the same cation on both sides
  with a different counter-ion, and the loss on a memorised cation says
  nothing about pairing.
"""

from pathlib import Path

import torch

from optimil2.model.data import Salts, SizePrior, encode_salts, epoch, pubchem_salts
from optimil2.model.flow import IonPairFlow
from optimil2.model.train import fit, fixed_batches
from optimil2.paths import PROCESS_PUBCHEM

DEFAULTS = {"lr": 3e-5, "steps": 10_000, "batch_size": 256, "eval_every": 500, "ion_heads": True}


def split_by_cation(salts: Salts, val_fraction: float, seed: int) -> tuple[Salts, Salts]:
    """(training salts, validation salts) with `val_fraction` of the distinct cations held out, and their salts."""
    cations = torch.unique(salts.cation)
    generator = torch.Generator().manual_seed(seed)
    held = cations[torch.randperm(len(cations), generator=generator)[: int(len(cations) * val_fraction)].to(cations.device)]
    is_val = torch.isin(salts.cation, held)
    return salts.take((~is_val).nonzero()[:, 0]), salts.take(is_val.nonzero()[:, 0])
