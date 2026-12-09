"""The backbone: a dense graph transformer that reads one partly revealed ion and predicts its hidden labels.

Every ion is its own sequence. Atoms attend only to atoms of the same ion,
so with two ions in a salt the attention is block-diagonal by construction
and nothing here lets one ion see the other. That route is the exchange in
ion_heads.py, which the backbone calls between its atom update and its pair
update when it is given one.

    state --StateEmbedding--> x (M, N, width)            one vector per atom
                              e (M, N, N, pair_width)    one vector per atom pair
                              g (M, width)               the ion's super node, with Config.super_node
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
  not already say. `Config.clock_inputs` turns the clock on for the ablation;
  measured, it changed neither the loss nor the share of valid samples.
- Pairs are told how the revealed bonds connect their two atoms
  (`walk_features`, `tree_inclusion`). Atoms have no names, so two carbons
  with the same neighbours get the same vector, and a pair that reads only
  its two atom vectors cannot tell whether a bond between them would close
  a three-ring, close a six-ring or join two fragments. Without these inputs
  one memorised molecule could not be sampled back, and one ion in seven
  came out in pieces; with them, one in twenty (docs/model_results.md).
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
  every atom are inputs. `Config.pair_pooling` adds a second route for the
  ablation: each atom reads the mean and the maximum of its pair vectors,
  so what the pairs of one atom have worked out can be weighed together.
- `Config.super_node` gives every ion one more node for the ablation. It
  holds no atom: it starts from a learned vector plus what is known of the
  whole ion (sign, size, how much is hidden, charge left to place), and in
  every layer it attends to all atoms of its ion and they attend to it,
  through the same attention as the atoms. It is a summary of the ion that
  is built up over the layers, where a mean of the atom vectors is made
  afresh each time. It has no pair vectors, so the attention scores to and
  from it are shifted by learned numbers per head, and it takes no part in
  the pair update or in any prediction. Being one node per ion with no slot,
  it leaves the equivariance intact. `exchange_pool="super"` sends it to the
  partner as the message between the ions (ion_heads.py).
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


def connected(adjacency: Tensor) -> Tensor:
    """(M, N, N) bool: does a path of `adjacency` (M, N, N) bool lead from atom i to atom j? Every atom reaches itself."""
    width = adjacency.shape[1]
    reach = (adjacency | torch.eye(width, dtype=torch.bool, device=adjacency.device)).double()
    for _ in range(max(1, math.ceil(math.log2(width)))):  # each squaring doubles the path length covered
        reach = (reach @ reach).clamp(max=1)
    return reach > 0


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

    together = connected(shown)  # (M, N, N): same revealed fragment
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
    stranded = ~connected(shown | hidden)[:, 0].masked_fill(~mask, True).all(-1)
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
        walks = torch.stack(powers, -1)
        returns = torch.diagonal(walks, dim1=1, dim2=2).transpose(1, 2)
        return torch.cat([walks, connected(shown > 0)[..., None].float()], -1), returns


class StateEmbedding(nn.Module):
    """Turn a partly revealed ion into one vector per atom and one per atom pair."""

    def __init__(self, config: Config):
        super().__init__()
        width, pair_width = config.width, config.pair_width
        self.atom_mask, self.bond_mask = config.num_atom_classes, config.num_bond_classes
        self.max_atoms = config.max_atoms
        self.atom = nn.Embedding(config.num_atom_classes + 1, width)  # the classes, then MASK
        self.role = nn.Embedding(2, width)  # cation, anion
        self.budget = nn.Embedding(2 * BUDGET_CLIP + 1, width)
        self.degree = nn.Embedding(DEGREE_CLIP + 1, width)
        self.valence = nn.Embedding(VALENCE_CLIP + 1, width)
        self.open = nn.Linear(2, width)
        self.ion = nn.Sequential(nn.Linear(3 * COUNT_WIDTH + 2, width), nn.GELU(), nn.Linear(width, width))
        self.clock = (
            nn.Sequential(nn.Linear(COUNT_WIDTH, width), nn.GELU(), nn.Linear(width, width))
            if config.clock_inputs
            else None
        )
        self.bond = nn.Embedding(config.num_bond_classes + 2, pair_width)  # the classes, MASK, then SELF
        self.ends = nn.Linear(6, pair_width)
        self.tree = nn.Linear(3, pair_width) if config.tree_feature else None
        self.walk_steps = config.walk_steps
        self.walks = nn.Linear(config.walk_steps + 1, pair_width) if config.walk_steps else None
        self.returns = nn.Linear(config.walk_steps, width) if config.walk_steps else None
        self.super_node = nn.Parameter(torch.randn(width) * 0.02) if config.super_node else None
        self.register_buffer("charges", torch.tensor([*config.atom_charges, 0]), persistent=False)
        self.register_buffer("orders", torch.tensor([*config.bond_orders, 0, 0]), persistent=False)

    def forward(self, state: State) -> tuple[Tensor, Tensor, Tensor | None]:
        """(x, e, g): atom vectors, pair vectors, and the super node of each ion or None without one."""
        mask = state.mask
        eye = torch.eye(mask.shape[1], dtype=torch.bool, device=mask.device)
        real = mask[:, :, None] & mask[:, None, :] & ~eye
        hidden_atom = (state.atoms == self.atom_mask) & mask
        hidden_bond = (state.bonds == self.bond_mask) & real

        # Per atom: what its revealed bonds already say, and how many are still open.
        order = self.orders[state.bonds] * real
        degree, valence, unresolved = (order > 0).sum(-1), order.sum(-1), hidden_bond.sum(-1)
        others = (state.size - 1).clamp(min=1)[:, None]
        open_bonds = torch.stack([unresolved / 8, unresolved / others], -1)

        # Per ion: how much is left to decide, and the charge the hidden atoms must still supply.
        hidden_atoms = hidden_atom.sum(1)
        hidden_pairs = hidden_bond.sum((1, 2)) // 2
        all_pairs = (state.size * (state.size - 1) // 2).clamp(min=1)
        budget = state.sign - (self.charges[state.atoms] * mask).sum(1)
        ion = torch.cat(
            [
                sinusoid(state.size, COUNT_WIDTH, 2 * self.max_atoms),
                sinusoid(hidden_atoms, COUNT_WIDTH, 2 * self.max_atoms),
                sinusoid(hidden_pairs, COUNT_WIDTH, self.max_atoms**2),
                (hidden_atoms / state.size)[:, None],
                (hidden_pairs / all_pairs)[:, None],
            ],
            -1,
        )
        per_ion = (
            self.role((state.sign < 0).long())
            + self.budget(budget.clamp(-BUDGET_CLIP, BUDGET_CLIP) + BUDGET_CLIP)
            + self.ion(ion)
        )
        if self.clock is not None:
            per_ion = per_ion + self.clock(sinusoid(state.time * self.max_atoms, COUNT_WIDTH, 2 * self.max_atoms))
        x = (
            self.atom(state.atoms)
            + per_ion[:, None, :]
            + self.degree(degree.clamp(max=DEGREE_CLIP))
            + self.valence(valence.clamp(max=VALENCE_CLIP))
            + self.open(open_bonds)
        )

        # Per pair: its own state, and the same per-atom counts combined so that (i, j) and (j, i) agree.
        counts = torch.stack([degree / 4, valence / 4, unresolved / 8], -1)
        total = counts[:, :, None] + counts[:, None, :]
        gap = (counts[:, :, None] - counts[:, None, :]).abs()
        e = self.bond(state.bonds.masked_fill(eye, self.bond_mask + 1)) + self.ends(torch.cat([total, gap], -1))
        if self.tree is not None:
            e = e + self.tree(tree_inclusion(state.bonds, mask, self.bond_mask))
        if self.walks is not None:
            walks, returns = walk_features(state.bonds, mask, self.bond_mask, self.walk_steps)
            x, e = x + self.returns(returns), e + self.walks(walks)
        return x, e, None if self.super_node is None else self.super_node + per_ion


class Layer(nn.Module):
    """One round: atoms attend to the atoms of their ion, then every pair reads its two atoms."""

    def __init__(self, config: Config):
        super().__init__()
        width, pair_width = config.width, config.pair_width
        self.heads = config.heads
        self.norm_attend = nn.LayerNorm(width)
        self.query_key_value = nn.Linear(width, 3 * width)
        self.bias = nn.Linear(pair_width, config.heads)
        self.attended = nn.Linear(width, width)
        # Score shifts per head for atom -> super node, super node -> atom and super node -> itself.
        self.super_bias = nn.Parameter(torch.zeros(3, config.heads)) if config.super_node else None
        self.pooled = (
            nn.Sequential(nn.LayerNorm(2 * pair_width), nn.Linear(2 * pair_width, width))
            if config.pair_pooling
            else None
        )
        self.atom_ff = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width)
        )
        self.norm_read = nn.LayerNorm(width)
        self.to_pair = nn.Linear(width, pair_width)
        self.norm_pair = nn.LayerNorm(pair_width)
        self.pair_ff = nn.Sequential(
            nn.Linear(3 * pair_width, 2 * pair_width), nn.GELU(), nn.Linear(2 * pair_width, pair_width)
        )

    def update_atoms(self, x: Tensor, e: Tensor, mask: Tensor, g: Tensor | None = None) -> tuple[Tensor, Tensor | None]:
        """Attention within the ion, each score shifted by a number read from the pair vector; then feed-forward.

        With `Config.pair_pooling` the atom also reads its pair vectors pooled over its partners.
        With a super node `g` (M, width), it joins the attention as one more
        node, after the atoms, and is updated with them. Returns (x, g).
        """
        count, atoms, width = x.shape
        bias = self.bias(e).permute(0, 3, 1, 2)  # (M, heads, N, N): from query atom i to key atom j
        attendable = mask
        if g is not None:
            x = torch.cat([x, g[:, None, :]], 1)
            to_super, from_super, itself = self.super_bias.to(bias.dtype)
            bias = F.pad(bias, (0, 1, 0, 1))
            bias[:, :, :atoms, atoms] = to_super[None, :, None]
            bias[:, :, atoms, :atoms] = from_super[None, :, None]
            bias[:, :, atoms, atoms] = itself
            attendable = F.pad(mask, (0, 1), value=True)
        slots = x.shape[1]
        parts = self.query_key_value(self.norm_attend(x)).view(count, slots, 3, self.heads, width // self.heads)
        query, key, value = parts.permute(2, 0, 3, 1, 4)  # each (M, heads, slots, width / heads)
        bias = bias.masked_fill(~attendable[:, None, None, :], float("-inf"))  # PAD slots are never attended to
        attended = F.scaled_dot_product_attention(query, key, value, attn_mask=bias.to(query.dtype))
        x = x + self.attended(attended.transpose(1, 2).reshape(count, slots, width))
        if g is not None:
            x, g = x[:, :atoms], x[:, atoms]
            g = g + self.atom_ff(g)
        if self.pooled is not None:
            partners = mask[:, None, :, None]  # the pairs (i, j) of atom i whose j is a real atom
            mean = (e * partners).sum(2) / mask.sum(1).clamp(min=1)[:, None, None]
            highest = e.masked_fill(~partners, float("-inf")).amax(2)
            x = x + self.pooled(torch.cat([mean, highest], -1).to(x.dtype))
        return x + self.atom_ff(x), g

    def update_pairs(self, x: Tensor, e: Tensor) -> Tensor:
        """Each pair reads its old vector, the sum of its two atoms and their absolute difference."""
        atoms = self.to_pair(self.norm_read(x))
        total = atoms[:, :, None] + atoms[:, None, :]
        gap = (atoms[:, :, None] - atoms[:, None, :]).abs()
        return e + self.pair_ff(torch.cat([self.norm_pair(e), total, gap], -1))


class Backbone(nn.Module):
    """Embedding, layers and the two readouts. `heads`, if given, acts on the atoms inside every layer."""

    def __init__(self, config: Config):
        super().__init__()
        width, pair_width = config.width, config.pair_width
        self.embed = StateEmbedding(config)
        self.layers = nn.ModuleList(Layer(config) for _ in range(config.layers))
        self.atom_head = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Linear(width, config.num_atom_classes)
        )
        self.bond_head = nn.Sequential(
            nn.LayerNorm(pair_width),
            nn.Linear(pair_width, pair_width),
            nn.GELU(),
            nn.Linear(pair_width, config.num_bond_classes),
        )

    def forward(
        self, state: State, heads: Callable[[int, Tensor, State, Tensor | None], Tensor] | None = None
    ) -> tuple[Tensor, Tensor]:
        """(atom logits (M, N, atom classes), bond logits (M, N, N, bond classes)) for every slot and slot pair.

        The PAD class gets -inf: it is not something an atom can be.
        Logits at PAD slots, at revealed labels and on the diagonal of the
        bond logits mean nothing and are for the caller to ignore.
        """
        mask = state.mask
        x, e, g = self.embed(state)
        for index, layer in enumerate(self.layers):
            x, g = layer.update_atoms(x, e, mask, g)
            if heads is not None:
                x = heads(index, x, state, g)
            e = layer.update_pairs(x, e)
        atom_logits = self.atom_head(x).float()
        atom_logits[..., PAD] = float("-inf")
        return atom_logits, self.bond_head(e).float()
