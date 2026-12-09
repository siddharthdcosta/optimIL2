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
    vector   one vector per ion, projected and added to every atom of the
             other ion. `Config.exchange_pool` says which vector: the mean
             of the ion's atom vectors (the default), an attention-weighted
             sum of them, or the ion's super node (`super`, which needs
             `Config.super_node`; see backbone.py).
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


class Inbound(nn.Module):
    """The exchange into the ions of one sign, in one layer: partner atoms in, one message per atom out."""

    def __init__(self, config: Config):
        super().__init__()
        width, inner = config.width, config.exchange_width
        self.mode, self.pool = config.exchange, config.exchange_pool
        self.gate = nn.Parameter(torch.zeros(()))
        slots = {"none": 1, "vector": 1, "four": FOUR, "atoms": 1}[self.mode]
        self.nobody = nn.Parameter(torch.randn(slots, width) * 0.02)  # stands in for an absent partner
        if self.mode in ("none", "vector"):
            self.project = nn.Linear(width, width)
        else:
            self.query, self.key, self.value = (nn.Linear(width, inner) for _ in range(3))
            self.project = nn.Linear(inner, width)
        if self.mode == "four" or (self.mode == "vector" and self.pool == "attention"):
            self.seeds = nn.Parameter(torch.randn(slots, width) * 0.02)  # one learned question per pooled vector

    def summarise(self, partner: Tensor, mask: Tensor) -> Tensor:
        """(M, slots, width): the partner's real atoms pooled into one vector per learned question, or their mean."""
        if self.mode == "vector" and self.pool == "mean":
            real = mask[:, :, None].to(partner.dtype)
            return ((partner * real).sum(1) / real.sum(1).clamp(min=1))[:, None, :]
        scores = partner @ self.seeds.T / math.sqrt(partner.shape[-1])  # (M, N, slots)
        weights = scores.masked_fill(~mask[:, :, None], float("-inf")).softmax(1)
        return weights.transpose(1, 2) @ partner

    def attend(self, x: Tensor, memory: Tensor, mask: Tensor | None) -> Tensor:
        """Single-head attention from every atom of x over the rows of `memory`."""
        scores = self.query(x) @ self.key(memory).transpose(1, 2) / math.sqrt(self.query.out_features)
        if mask is not None:
            scores = scores.masked_fill(~mask[:, None, :], float("-inf"))
        return scores.softmax(-1) @ self.value(memory)

    def forward(self, x: Tensor, partner: Tensor, mask: Tensor, present: Tensor, summary: Tensor | None) -> Tensor:
        """The gated message for every atom of x.

        partner (M, N, width) and mask (M, N) are the atoms of each ion's
        partner and which of them are real; `present` (M,) says whether the
        ion has a partner at all. `summary` (M, width) is the partner's
        super node, read by the `vector` exchange when it pools by `super`.
        """
        there = present[:, None, None]
        if self.mode == "none":
            message = self.project(self.nobody)[None].expand(len(x), -1, -1)
        elif self.mode == "vector":
            pooled = summary[:, None, :] if self.pool == "super" else self.summarise(partner, mask)
            message = self.project(torch.where(there, pooled, self.nobody))
        elif self.mode == "four":
            message = self.project(self.attend(x, torch.where(there, self.summarise(partner, mask), self.nobody), None))
        else:
            # An absent partner is one "nobody" atom, so the attention always has something to read.
            alone = torch.zeros_like(mask)
            alone[:, 0] = True
            partner = torch.where(there, partner, self.nobody.expand(len(x), partner.shape[1], -1))
            message = self.project(self.attend(x, partner, torch.where(present[:, None], mask, alone)))
        return torch.tanh(self.gate) * message


class IonHeads(nn.Module):
    """Adapters in every layer and the exchange in the last few. Called by the backbone inside each layer."""

    def __init__(self, config: Config):
        super().__init__()
        first = config.layers - config.exchange_layers
        self.adapters = nn.ModuleList(
            nn.ModuleList(Adapter(config.width, config.adapter_width) for _ in range(2)) for _ in range(config.layers)
        )
        self.exchange = nn.ModuleDict(
            {str(layer): nn.ModuleList(Inbound(config) for _ in range(2)) for layer in range(first, config.layers)}
        )

    def forward(self, layer: int, x: Tensor, state: State, g: Tensor | None = None) -> Tensor:
        """x (M, N, width) with the layer's adapter added and, in an exchange layer, the partner's message.

        `g` (M, width) holds the super node of every ion, if the backbone has one.
        """
        anion = (state.sign < 0)[:, None, None]
        cation_adapter, anion_adapter = self.adapters[layer]
        x = x + torch.where(anion, anion_adapter(x), cation_adapter(x))
        if str(layer) in self.exchange:
            present = state.partner >= 0
            rows = state.partner.clamp(min=0)
            partner, mask = x[rows], state.mask[rows]
            summary = None if g is None else g[rows]
            into_cation, into_anion = self.exchange[str(layer)]
            message = torch.where(
                anion,
                into_anion(x, partner, mask, present, summary),
                into_cation(x, partner, mask, present, summary),
            )
            x = x + message
        return x

    def gates(self) -> dict[str, float]:
        """tanh(gate) of every exchange, named by layer and receiving sign. A diagnostic, not a result."""
        return {
            f"layer{layer}_into_{name}": float(torch.tanh(inbound.gate.detach()))
            for layer, pair in self.exchange.items()
            for name, inbound in zip(("cation", "anion"), pair)
        }
