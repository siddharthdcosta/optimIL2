"""The ion heads: what is added to a pretrained backbone so it can generate the two ions of a salt.

Two things, both acting on the atom vectors inside a backbone layer, after
the atom feed-forward and before the pair update (see backbone.py for why
the order matters):

1. An adapter per sign in every layer: a small bottleneck MLP added to the
   atoms of that sign. Cations and anions share the backbone; the adapters
   are where the two signs are allowed to differ.
2. The exchange, in the last `exchange_layers` layers: the only route by
   which anything about one ion reaches the other.

Both are exact no-ops when created. The adapters' output layer starts at
zero. Each exchange is multiplied by tanh(gate) with the gate at exactly
zero, while the projection behind the gate keeps its random initialisation;
with both at zero neither would ever receive a gradient. So a backbone with
fresh ion heads computes what the backbone alone computes (checked by the
smoke test), and any change after training is the heads' doing.

What crosses between the ions is `Config.exchange`, a ladder of widths:

    none     a learned constant. The control: same parameters and shapes as
             `vector`, no partner content.
    vector   one pooled vector per ion, projected and added to every atom
             of the other ion.
    four     four pooled vectors per ion; each atom of the other ion attends
             over them.
    atoms    every atom of one ion attends over every atom of the other.

Decisions:
- `vector` is the default and the one to build first. While an ion is fully
  hidden all its atoms are identical, so each would ask the same question of
  the partner and get the same answer; and a single-atom partner (a fifth of
  the real ILs) has only one thing to say. In both cases atom-level
  attention already reduces to one pooled vector
  (docs/exchange_architecture.md, section 3).
- An ion without a partner receives a learned "nobody there" vector in place
  of the partner's summary. A partner that is present but fully hidden is a
  different input: its atoms carry MASK embeddings and its size. The two
  cases must stay distinguishable, because the second is what guidance and
  the null-partner score condition on.
- One gate per layer and per receiving sign. Do not read a trained gate as a
  result: with a signal of a few thousandths of a nat per label it can stay
  small for optimisation reasons. The shuffled-partner test is the
  measurement.
"""

import math

import torch
from torch import Tensor, nn

from optimil2.model.config import Config
from optimil2.model.data import State

FOUR = 4  # pooled vectors of the `four` exchange


class Adapter(nn.Module):
    """A bottleneck MLP whose output layer starts at zero, so it begins as a no-op."""

    def __init__(self, width: int, inner: int):
        super().__init__()
        self.down = nn.Linear(width, inner)
        self.up = nn.Linear(inner, width)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.up(nn.functional.gelu(self.down(x)))
