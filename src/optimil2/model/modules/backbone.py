"""The backbone: a dense graph transformer that reads one partly revealed ion and predicts its hidden labels.

Every ion is its own sequence. Atoms attend only to atoms of the same ion,
so with two ions in a salt the attention is block-diagonal by construction
and nothing here lets one ion see the other. That route is the exchange in
ion_heads.py, which the backbone calls between its atom update and its pair
update when it is given one.

    state --StateEmbedding--> x (M, N, width)            one vector per atom
                              e (M, N, N, pair_width)    one vector per atom pair
    each layer:   x <- atoms attend to atoms, biased by e;  x <- atom feed-forward
                  x <- ion heads (adapter, then exchange)   if given
                  e <- pair update reading both atoms;      (bond predictions come from e alone)
    readout:      atom logits from x, bond logits from e

Decisions:
- The ion heads act BEFORE the pair update of their layer. Bond logits are
  read from the pair vectors only, so a message added to the atoms after
  the last pair update would move atom predictions and leave every bond
  prediction untouched.
- No positional input of any kind: no slot index, no canonical order. For a
  permutation P of an ion's slots, atom logits transform as PX and bond
  logits as P E P^T (checked by the smoke test). A fully hidden ion therefore
  gets identical predictions at every slot, and the sampler's random draws
  are what break that symmetry.
- No clock by default. Which labels are hidden does not depend on what they
  are, so the best prediction of a hidden label is a function of the visible
  state alone; the noise level adds nothing the counts of hidden labels do
  not already say. `Config.clock_inputs` turns the clock on for the ablation.
- Everything the network is told about an ion beyond its labels is computed
  here from the partly revealed state, at every call: how many labels are
  still hidden, the charge left to place, the drawn size, and per atom the
  visible degree, the valence already used and the number of bonds still
  open. A sampler step changes the state, so nothing is cached.
- Counts enter as sines and cosines, not through a lookup table. The real IL
  cations run to 53 heavy atoms and the PubChem pretraining ions stop at 38;
  a table row for 45 atoms would never be trained, a sinusoid extrapolates.
- Atoms see bonds through the attention bias alone: one learned number per
  head from the pair vector, added to the attention score. Valence
  bookkeeping does not depend on it, because the degree and used valence of
  every atom are inputs.
- The pair update is symmetric by construction: it reads the old pair
  vector, the sum of the two atom vectors and their absolute difference. The
  bond logits of (i, j) and (j, i) are therefore the same numbers.
"""

import math
from collections.abc import Callable

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from optimil2.model.config import Config
from optimil2.model.data import PAD, State

BUDGET_CLIP = 3  # remaining charge is embedded for -3 .. 3
DEGREE_CLIP = 6  # visible neighbours of an atom
VALENCE_CLIP = 8  # bond orders already used by an atom
COUNT_WIDTH = 16  # sines and cosines per count


def sinusoid(value: Tensor, width: int, longest: float) -> Tensor:
    """Encode a count as `width` sines and cosines with periods spaced geometrically from 2 to `longest`."""
    half = width // 2
    periods = 2 * (longest / 2) ** (torch.arange(half, device=value.device) / (half - 1))
    angle = value[..., None].float() * (2 * math.pi / periods)
    return torch.cat([angle.sin(), angle.cos()], -1)


def tree_inclusion(bonds: Tensor, mask: Tensor, bond_mask: int) -> Tensor:
    """For every hidden bond, how likely a random spanning tree of the still-possible graph includes it.

    Returns (M, N, N, 3): the inclusion value, a flag for pairs already in
    the same revealed fragment, and a flag for ions that no completion can
    connect any more.

    The atoms joined by revealed bonds form fragments. Contract each to one
    node; every hidden pair between two fragments is a possible edge. The
    value of a hidden pair is its probability of being in a uniform random
    spanning tree of that multigraph, which is its effective resistance: 1
    for the last possible link between two fragments, 2/n for every pair of
    a fully hidden ion, 0 inside a fragment. It says whether a bond is
    needed to keep the ion in one piece, which no local feature can. It is
    an input, never a rule: a pair with value 0 can still close a ring.
    """
    count, width = mask.shape
    eye = torch.eye(width, dtype=torch.bool, device=mask.device)
    real = mask[:, :, None] & mask[:, None, :]
    hidden = (bonds == bond_mask) & real & ~eye
    shown = (bonds > 0) & (bonds < bond_mask) & real

    def components(adjacency: Tensor) -> Tensor:
        reach = (adjacency | eye).double()
        for _ in range(max(1, math.ceil(math.log2(width)))):
            reach = (reach @ reach).clamp(max=1)
        return reach > 0

    together = components(shown)  # (M, N, N): same revealed fragment
    first = together.double().argmax(-1)  # each atom's fragment, named by its lowest slot
    member = F.one_hot(first, width).double() * mask[:, :, None]  # (M, N, fragments)
    possible = (hidden & ~together).double()
    edges = member.transpose(1, 2) @ possible @ member  # parallel possible edges between fragments
    active = member.sum(1) > 0  # slots that name a fragment
    nodes = active.sum(1).clamp(min=1).double()
    laplacian = torch.diag_embed(edges.sum(-1)) - edges
    # Inverting L + J/n gives the pseudoinverse of L plus J/n on a connected graph. Unused slots get
    # a 1 on the diagonal so the matrix stays invertible; the small ridge covers disconnected cases.
    both = (active[:, :, None] & active[:, None, :]).double()
    system = laplacian + both / nodes[:, None, None] + torch.diag_embed((~active).double() + 1e-9)
    inverse = torch.linalg.inv(system)
    diagonal = torch.diagonal(inverse, dim1=1, dim2=2)
    resistance = diagonal[:, :, None] + diagonal[:, None, :] - 2 * inverse
    value = (member @ resistance @ member.transpose(1, 2)).clamp(0, 1) * possible
    stranded = ~components(shown | hidden)[:, 0].masked_fill(~mask, True).all(-1)
    flags = torch.stack([value, (together & hidden).double(), stranded[:, None, None].expand_as(value).double()], -1)
    return flags.float()


def walk_features(bonds: Tensor, mask: Tensor, bond_mask: int, steps: int) -> tuple[Tensor, Tensor]:
    """How the revealed bonds connect every pair of atoms, as walks of 1 to `steps` bonds.

    Returns (M, N, N, steps + 1) for the pairs and (M, N, steps) for the atoms.

    Channel k of the pair features is entry (i, j) of S^(k+1), where S is the
    adjacency matrix of the revealed bonds scaled by 1 / sqrt(degree) on both
    sides: the weight of the walks of k + 1 bonds from i to j. The last
    channel says whether any walk joins them, however long. The atom
    features are the diagonals: the weight of walks that return to the atom
    after k + 1 bonds, which is how an atom knows the size of a ring it is in.

    The atoms have no names. Two carbons with the same surroundings get the
    same vector, so without this the pair (i, j) could not tell whether i
    and j are two bonds apart or twenty, or in different fragments, and
    could not judge whether a bond between them closes a three-ring, closes
    a six-ring or joins two pieces. Everything here is computed from the
    revealed bonds alone and moves with a permutation of the slots.
    """
    eye = torch.eye(mask.shape[1], dtype=torch.bool, device=mask.device)
    real = mask[:, :, None] & mask[:, None, :] & ~eye
    with torch.autocast(bonds.device.type, enabled=False):  # powers of small numbers need full precision
        shown = ((bonds > 0) & (bonds < bond_mask) & real).float()
        scale = shown.sum(-1).clamp(min=1).rsqrt()
        step = scale[:, :, None] * shown * scale[:, None, :]
        powers = [step]
        for _ in range(steps - 1):
            powers.append(powers[-1] @ step)
        reach = shown + eye
        for _ in range(max(1, math.ceil(math.log2(mask.shape[1])))):
            reach = (reach @ reach).clamp(max=1)
        walks = torch.stack(powers, -1)
        returns = torch.diagonal(walks, dim1=1, dim2=2).transpose(1, 2)
        return torch.cat([walks, reach[..., None]], -1), returns
