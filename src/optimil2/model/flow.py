"""The masked flow on ion pairs: how labels are hidden for training, what is optimised, and how salts are sampled.

Every atom label and every within-ion bond label of a salt is a categorical
variable. The flow hides labels behind a MASK symbol and the network learns
to predict the hidden ones from the visible ones. Sampling starts with every
label hidden and reveals a few per step, drawing each from the network's
current prediction.

Three symbols must not be confused. PAD is a slot beyond the ion's size, a
batching device that carries no information. MASK is a label that exists but
is still hidden. NO_BOND is a revealed fact: these two atoms are not bonded.
MASK is an input symbol only: it is never a target and never sampled.

Time. Each ion has its own clock t in [0, 1]: the share of its labels that
are revealed, in expectation. t = 0 is fully hidden, t = 1 is the clean ion.
MODEL.plan.md speaks of an ion's noise level, which is 1 - t: its "level 0"
(fully revealed) is t = 1 here and its "level 1" (fully hidden) is t = 0.

Decisions:
- Independent clocks per ion in training. The two times of a salt are drawn
  separately, uniform on [0, 1], so the network meets every combination of
  how much of each ion is visible. The sampler advances each ion on its own
  clock to match.
- Endpoint snaps. Generating one ion for a given partner needs "partner
  fully revealed", and scoring or guiding against no partner information
  needs "partner fully hidden at its known size". Continuous draws give both
  probability zero, so `snap_probability` of the salts have one ion, chosen
  evenly, snapped to t = 1 or t = 0, evenly.
- The loss is cross-entropy on hidden labels only. Per ion the atom term is
  divided by the number of atoms and the bond term by the number of atom
  pairs, the two are added (bond term times `edge_loss_weight`), and the
  result is averaged over ions. A one-atom ion has no bond term. Dividing by
  the size, not by the number of hidden labels, keeps a nearly complete ion
  from counting as much as a nearly empty one.
- All randomness of training and validation is a function of (seed, ion
  key, draw number, label position), computed by hashing (`keyed_uniform`).
  Two models with the same seed therefore see the same masks on the same
  ions whatever their batch size or architecture, and a validation set is
  masked identically every time it is scored. The differences this project
  looks for are a few thousandths of a nat per label; they would drown in
  mask-to-mask noise otherwise.
- The sampler is monotone: a revealed label is final. Per step, a label
  still hidden at time t is revealed with probability min(1, step / (1 - t)),
  which makes its reveal time uniform on what remains of [0, 1]; the last
  step starts from t < 1 and reveals everything left. Bonds are drawn once
  per unordered pair and mirrored.
- Guidance and the charge constraint change the distribution that is sampled
  from, not the network. Guidance (`guidance` > 1) sharpens what is specific
  to the partner: p is proportional to p_without^(1 - g) * p_with^g, where
  p_without is the prediction with the partner fully hidden at its size. The
  charge constraint masks atom classes that would leave the ion's total
  charge unreachable; it is off by default so that charge errors are
  measured, and it guarantees the total only, not valences.
- The connection and valence constraints are the same kind of rule for the
  two commonest failures: an ion that comes out in several pieces
  (`keep_whole`) and an atom with more bonds than it can carry
  (`keep_valence`). Both act on what one step drew, and both arise because
  labels revealed in the same step are drawn independently. While an ion
  has steps left they only take draws back, to be made again once the
  network can see the result; they never choose a label themselves until
  the last step. Off by default, for the same reason as the charge
  constraint.
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import torch
from rdkit import Chem, rdBase
from torch import Tensor, nn
from torch.nn import functional as F

from optimil2.data.build.il_molecules import IL_SOURCES
from optimil2.data.molgraph import encode, read_ion
from optimil2.model.config import Config, find_run, load_checkpoint
from optimil2.model.data import PAD, Batch, SizePrior, State, blank, check_numbering, read_out
from optimil2.model.modules.backbone import Backbone, connected
from optimil2.model.modules.ion_heads import IonHeads

# Streams of keyed randomness, so that no two decisions share a draw.
TIME, SNAP, ATOMS, BONDS = range(4)
CHARGE_RANGE = 8  # the charge constraint tracks sums from -8 to 8


class IonPairFlow(nn.Module):
    """The network: the backbone, and the ion heads on top of it once `Config.ion_heads` is on."""

    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.backbone = Backbone(config)
        self.heads = IonHeads(config) if config.ion_heads else None

    def forward(self, state: State) -> tuple[Tensor, Tensor]:
        """(atom logits, bond logits) for every slot and slot pair of every ion; see Backbone.forward."""
        return self.backbone(state, self.heads)

    def load(self, weights: dict) -> None:
        """Load a state dict. Weights for ion heads may be absent (a backbone-only checkpoint), nothing else."""
        missing, unexpected = self.load_state_dict(weights, strict=False)
        if unexpected or any(not name.startswith("heads.") for name in missing):
            raise RuntimeError(f"checkpoint does not fit the model: missing {missing}, unexpected {unexpected}")

    @classmethod
    def from_checkpoint(cls, folder: Path, device: str | torch.device = "cpu", **changes) -> "IonPairFlow":
        """The model of a checkpoint folder. `changes` override its Config, for example to add ion heads."""
        config, payload = load_checkpoint(folder, device)
        model = cls(config.replace(**changes)).to(device)
        weights = payload["weights"]
        if model.heads is None or changes.get("exchange", config.exchange) != config.exchange:
            weights = {name: value for name, value in weights.items() if not name.startswith("heads.")}
        model.load(weights)
        return model


def _mix(x: Tensor) -> Tensor:
    """The splitmix64 finaliser on int64 tensors: every input bit reaches every output bit."""
    x = (x ^ ((x >> 30) & 0x3FFFFFFFF)) * -4658895280553007687  # 0xBF58476D1CE4E5B9 as a signed integer
    x = (x ^ ((x >> 27) & 0x1FFFFFFFFF)) * -7723592293110705685  # 0x94D049BB133111EB
    return x ^ ((x >> 31) & 0x1FFFFFFFF)


def keyed_uniform(seed: int, key: Tensor, draw: int, stream: int, position: Tensor) -> Tensor:
    """Uniform numbers in [0, 1) that depend only on (seed, key, draw, stream, position).

    key is (M,), one per ion; position is any integer tensor naming the
    labels of one ion. Returns (M, *position.shape).
    """
    base = _mix(key * -7046029254386353131 + seed)  # 0x9E3779B97F4A7C15
    base = _mix(base ^ (draw * 1_000_003 + stream))
    shape = (len(key), *([1] * position.dim()))
    bits = _mix(base.view(shape) + position.to(key.device) * -7046029254386353131)
    return ((bits >> 40) & 0xFFFFFF).float() / (1 << 24)


def draw_times(batch: Batch, config: Config, seed: int, draw: int) -> Tensor:
    """(M,) a clock for each ion: uniform and independent, with endpoint snaps for ions that have a partner."""
    zero = torch.zeros(1, dtype=torch.long, device=batch.key.device)
    time = keyed_uniform(seed, batch.key, draw, TIME, zero)[:, 0]
    # A snap is decided once per salt (key // 2 is shared by its two ions) and lands on one of them.
    choice = keyed_uniform(seed, batch.key >> 1, draw, SNAP, torch.arange(2, device=batch.key.device))
    snapped = (choice[:, 0] < config.snap_probability) & (batch.partner >= 0)
    on_anion = choice[:, 0] < config.snap_probability / 2
    mine = snapped & (on_anion == (batch.sign < 0))
    return torch.where(mine, (choice[:, 1] < 0.5).float(), time)


def corrupt(batch: Batch, time: Tensor, config: Config, seed: int, draw: int) -> State:
    """Hide each label of each ion independently, keeping it with probability `time` of its ion."""
    slots = torch.arange(batch.atoms.shape[1], device=batch.key.device)
    low, high = torch.minimum(slots[:, None], slots[None, :]), torch.maximum(slots[:, None], slots[None, :])
    hide_atom = keyed_uniform(seed, batch.key, draw, ATOMS, slots) >= time[:, None]
    hide_bond = keyed_uniform(seed, batch.key, draw, BONDS, low * 4096 + high) >= time[:, None, None]
    mask = batch.mask
    real = mask[:, :, None] & mask[:, None, :] & (slots[:, None] != slots[None, :])
    atoms = batch.atoms.masked_fill(hide_atom & mask, config.num_atom_classes)
    bonds = batch.bonds.masked_fill(hide_bond & real, config.num_bond_classes)
    return State(atoms, bonds, batch.size, batch.sign, batch.partner, time)


def hide(state: State, which: Tensor, config: Config) -> State:
    """The state with every label of the ions `which` (M,) hidden: known size, nothing else."""
    slots = torch.arange(state.atoms.shape[1], device=state.atoms.device)
    mask = state.mask
    real = mask[:, :, None] & mask[:, None, :] & (slots[:, None] != slots[None, :])
    atoms = state.atoms.masked_fill(which[:, None] & mask, config.num_atom_classes)
    bonds = state.bonds.masked_fill(which[:, None, None] & real, config.num_bond_classes)
    return State(atoms, bonds, state.size, state.sign, state.partner, state.time.masked_fill(which, 0.0))


@dataclass
class Terms:
    """What the network got wrong on one batch, per ion, in nats."""

    atom: Tensor  # (M,) cross-entropy summed over the ion's hidden atoms
    bond: Tensor  # (M,) cross-entropy summed over the ion's hidden atom pairs
    hidden_atoms: Tensor  # (M,) how many atoms were hidden
    hidden_bonds: Tensor  # (M,) how many atom pairs were hidden
    bond_counts: Tensor  # (M, 4) hidden pairs: bonded in truth, predicted bonded, both, both with the right order


def score(logits: tuple[Tensor, Tensor], batch: Batch, state: State, config: Config) -> Terms:
    """Cross-entropy of the clean labels of `batch` at the positions `state` hides."""
    atom_logits, bond_logits = logits
    hidden_atom = (state.atoms == config.num_atom_classes) & batch.mask
    hidden_bond = (state.bonds == config.num_bond_classes) & batch.pairs
    atom_target = batch.atoms.masked_fill(~hidden_atom, -100)
    bond_target = batch.bonds.masked_fill(~hidden_bond, -100)
    atom = F.cross_entropy(atom_logits.transpose(1, 2), atom_target, reduction="none")
    bond = F.cross_entropy(bond_logits.permute(0, 3, 1, 2), bond_target, reduction="none")
    guess = bond_logits.argmax(-1)
    bonded, guessed = hidden_bond & (batch.bonds > 0), hidden_bond & (guess > 0)
    counts = [bonded, guessed, bonded & guessed, bonded & (guess == batch.bonds)]
    return Terms(
        atom.sum(1),
        bond.sum((1, 2)),
        hidden_atom.sum(1),
        hidden_bond.sum((1, 2)),
        torch.stack([count.sum((1, 2)) for count in counts], 1),
    )


def objective(terms: Terms, batch: Batch, config: Config) -> Tensor:
    """(M,) the training loss of each ion: atom term per atom plus weighted bond term per atom pair."""
    pairs = (batch.size * (batch.size - 1) // 2).clamp(min=1)
    return terms.atom / batch.size + config.edge_loss_weight * terms.bond / pairs


def reveal_probability(time: Tensor | float, step: float) -> Tensor:
    """Chance that a label still hidden at `time` is revealed during the next `step` of the clock."""
    time = torch.as_tensor(time, dtype=torch.float64)
    return (step / (1 - time).clamp(min=1e-12)).clamp(max=1.0)


def reachable_charges(config: Config) -> Tensor:
    """(max_atoms + 1, 2 * CHARGE_RANGE + 1) bool: can j atoms have formal charges that sum to s?

    Row j, column s + CHARGE_RANGE. Built from the charges of the atom
    classes in the vocabulary, so it allows whatever the data allows:
    compensating charges, B- with N+, Cl+3 with three O-.
    """
    charges = sorted(set(config.atom_charges[1:]))
    table = torch.zeros(config.max_atoms + 1, 2 * CHARGE_RANGE + 1, dtype=torch.bool)
    table[0, CHARGE_RANGE] = True
    for atoms in range(1, config.max_atoms + 1):
        for charge in charges:
            shifted = torch.roll(table[atoms - 1], charge)
            if charge > 0:
                shifted[:charge] = False
            elif charge < 0:
                shifted[charge:] = False
            table[atoms] |= shifted
    return table


def valence_limits(config: Config) -> Tensor:
    """(atom classes + 1,) the most bond orders an atom of each class can carry; the last is for a hidden atom.

    Asked of RDKit, which is also the judge of validity in data.read_out:
    the largest number of single bonds to fluorine that it accepts on an
    atom of that element and formal charge. Fewer are always accepted
    (hydrogens fill the rest), so the largest is the whole rule. A hidden
    atom may yet become any class and gets the largest limit of all
    (giving it the limit of its likeliest class instead was measured and
    left more ions in pieces: 94 against 46 per 1,000 anions).
    """

    def accepted(symbol: str, charge: int, bonds: int) -> bool:
        mol = Chem.RWMol()
        centre = Chem.Atom(symbol)
        centre.SetFormalCharge(charge)
        mol.AddAtom(centre)
        for _ in range(bonds):
            mol.AddBond(0, mol.AddAtom(Chem.Atom("F")), Chem.BondType.SINGLE)
        with rdBase.BlockLogs():
            try:
                Chem.SanitizeMol(mol)
            except Chem.MolSanitizeException:
                return False
        return True

    limits = [0]  # PAD
    for symbol, charge in zip(config.atom_symbols[1:], config.atom_charges[1:]):
        limits.append(max(bonds for bonds in range(9) if accepted(symbol, charge, bonds)))
    return torch.tensor([*limits, max(limits)])


def draw_atoms(
    probabilities: Tensor,
    reveal: Tensor,
    state: State,
    config: Config,
    generator: torch.Generator | None,
    table: Tensor | None,
    fits: Tensor | None = None,
) -> Tensor:
    """Draw a class for every atom marked in `reveal` (M, N); returns the atoms of `state` with those filled in.

    With a `table` from `reachable_charges` the charge constraint is on:
    the atoms of an ion are then drawn one after another, each restricted to
    classes that leave the ion's target charge reachable by the atoms still
    hidden, so that two atoms revealed in the same step cannot both spend
    the same charge. `fits` (M, N, classes) marks the classes the valence
    constraint allows. `probabilities` already leave the others out; it is
    needed where the network gives no weight to any class the charge
    allows, so that the fallback does not pick one the valence forbids.
    """
    atoms = state.atoms.clone()
    if table is None:
        if reveal.any():
            atoms[reveal] = torch.multinomial(probabilities[reveal], 1, generator=generator)[:, 0]
        return atoms
    charges = torch.tensor(config.atom_charges, device=atoms.device)
    padded = torch.cat([charges, charges.new_zeros(1)])  # MASK carries no charge
    hidden = ((atoms == config.num_atom_classes) & state.mask).sum(1)
    budget = state.sign - (padded[atoms] * state.mask).sum(1)
    table = table.to(atoms.device)
    for slot in reveal.any(0).nonzero()[:, 0].tolist():
        rows = reveal[:, slot].nonzero()[:, 0]
        left = budget[rows, None] - charges[None, :] + CHARGE_RANGE  # (rows, classes): column of the table
        inside = (left >= 0) & (left <= 2 * CHARGE_RANGE)
        allowed = table[(hidden[rows, None] - 1).expand_as(left), left.clamp(0, 2 * CHARGE_RANGE)] & inside
        allowed[:, PAD] = False
        weights = probabilities[rows, slot] * allowed
        if fits is not None:  # the network gives no weight to any allowed class: those within valence first,
            dead = weights.sum(1) <= 0
            weights[dead] = (allowed[dead] & fits[rows[dead], slot]).float()
        dead = weights.sum(1) <= 0  # then fall back to them all
        weights[dead] = allowed[dead].float()
        dead = weights.sum(1) <= 0  # no class is allowed at all: the state was infeasible, draw unconstrained
        weights[dead] = probabilities[rows[dead], slot]
        choice = torch.multinomial(weights, 1, generator=generator)[:, 0]
        atoms[rows, slot] = choice
        budget[rows] -= charges[choice]
        hidden[rows] -= 1
    return atoms


def predict(
    model: IonPairFlow, state: State, guidance: float = 1.0, temperature: float = 1.0
) -> tuple[Tensor, Tensor]:
    """(atom probabilities, bond probabilities) of every label.

    `guidance` other than 1 applies partner-contrast guidance. `temperature`
    below 1 sharpens every prediction (p to the power 1 / temperature).
    """
    atom_logits, bond_logits = model(state)
    atom_log, bond_log = atom_logits[..., 1:].log_softmax(-1), bond_logits.log_softmax(-1)
    if guidance != 1.0 and model.heads is not None and bool((state.partner >= 0).any()):
        # p_without for an ion is the prediction with its partner fully hidden: hide the cations to get it
        # for the anions, hide the anions to get it for the cations.
        anion = state.sign < 0
        paired = state.partner >= 0
        without_atom, without_bond = atom_log.clone(), bond_log.clone()
        for partner_is_anion in (False, True):
            atoms, bonds = model(hide(state, paired & (anion == partner_is_anion), model.config))
            mine = paired & (anion != partner_is_anion)
            without_atom[mine] = atoms[mine][..., 1:].log_softmax(-1)
            without_bond[mine] = bonds[mine].log_softmax(-1)
        atom_log = (1 - guidance) * without_atom + guidance * atom_log
        bond_log = (1 - guidance) * without_bond + guidance * bond_log
    atom_probabilities = F.pad((atom_log / temperature).softmax(-1), (1, 0))  # PAD keeps probability zero
    return atom_probabilities, (bond_log / temperature).softmax(-1)


def most_certain(
    atom_probabilities: Tensor,
    bond_probabilities: Tensor,
    hidden_atom: Tensor,
    hidden_bond: Tensor,
    chance: Tensor,
    generator: torch.Generator | None,
) -> tuple[Tensor, Tensor]:
    """Which hidden labels to reveal this step when the most certain go first: (atoms (M, N), bonds (M, N, N)).

    The number revealed per ion is drawn as under the random rule (each
    hidden label with probability `chance` (M,)), so the pace is unchanged.
    Which ones is not random: the labels whose prediction puts the most
    weight on a single class, atoms and bonds ranked together. Labels the
    network is unsure of stay hidden until more of the ion is visible.
    """
    count, width = hidden_atom.shape
    device = hidden_atom.device
    certainty = torch.cat([atom_probabilities.amax(-1), bond_probabilities.amax(-1).flatten(1)], 1)
    hidden = torch.cat([hidden_atom, hidden_bond.flatten(1)], 1)
    # Equal certainties are common (a fully hidden ion has one prediction for all its atoms): break ties at random.
    certainty = certainty + 1e-4 * torch.rand(certainty.shape, generator=generator, device=device)
    certainty = certainty.masked_fill(~hidden, float("-inf"))
    wanted = torch.binomial(hidden.sum(1).float(), chance.clamp(0, 1), generator=generator)
    rank = certainty.argsort(1, descending=True).argsort(1)
    chosen = (rank < wanted[:, None]) & hidden
    return chosen[:, :width], chosen[:, width:].view(count, width, width)


def restrict(probabilities: Tensor, allowed: Tensor) -> Tensor:
    """`probabilities` (..., classes) with the classes not `allowed` removed and the rest renormalised.

    Where the network gave the allowed classes no weight at all, they share it evenly.
    """
    kept = probabilities * allowed
    total = kept.sum(-1, keepdim=True)
    even = allowed / allowed.sum(-1, keepdim=True).clamp(min=1)
    return torch.where(total > 0, kept / total.clamp(min=1e-30), even)


def spare_valence(bonds: Tensor, capacity: Tensor, orders: Tensor) -> Tensor:
    """(M, N) the bond orders each atom can still carry (`capacity` minus what its bonds use); negative if over."""
    return capacity - orders[bonds].sum(-1)


def keep_valence(
    bonds: Tensor, before: Tensor, spare: Callable[[Tensor], Tensor], probabilities: Tensor, last: Tensor
) -> Tensor:
    """Take back the bonds that leave an atom carrying more than it can; returns the bonds.

    Three fluorines revealed in the same step can each decide to bond to a
    carbon that has room for one. `spare(bonds)` (M, N) is the room every
    atom has left, negative when it is over its limit. Where a step leaves
    an atom over, the bonds drawn on it in that step are hidden again and
    drawn afresh later, when the network sees what the atom already
    carries. An atom can also be over without a new bond: the charge
    constraint can force a class on it that its earlier bonds do not fit
    (the last hidden atom of a cation has to take the charge). Then all of
    its bonds are hidden again. On an ion's last step (`last`, (M,)) bonds
    are removed instead, this step's before earlier ones and the one the
    network thought least likely first, until the atom fits.
    """
    hidden = probabilities.shape[-1]
    width = bonds.shape[1]
    drawn = (bonds > 0) & (bonds < hidden) & (before == hidden)
    for mine in (drawn, bonds < hidden):  # this step's bonds; then, if the atom is still over, all of its bonds
        over = spare(bonds) < 0
        over = (over[:, :, None] | over[:, None, :]) & ~last[:, None, None]
        bonds = bonds.masked_fill(mine & (bonds > 0) & over, hidden)

    chance = probabilities.gather(-1, bonds.clamp(max=hidden - 1)[..., None])[..., 0]  # of the class each pair got
    chance = chance + ~drawn  # earlier bonds go after this step's
    while True:
        over = spare(bonds) < 0
        excess = (bonds > 0) & (bonds < hidden) & (over[:, :, None] | over[:, None, :]) & last[:, None, None]
        rows = excess.flatten(1).any(1).nonzero()[:, 0]
        if len(rows) == 0:
            return bonds
        pair = chance[rows].masked_fill(~excess[rows], 3.0).flatten(1).argmin(1)
        first, second = pair // width, pair % width
        bonds[rows, first, second] = bonds[rows, second, first] = 0


def keep_whole(
    bonds: Tensor,
    before: Tensor,
    mask: Tensor,
    probabilities: Tensor,
    last: Tensor,
    spare: Callable[[Tensor], Tensor] | None = None,
) -> tuple[Tensor, Tensor]:
    """Take back what a sampler step did that leaves an ion unable to end up in one piece.

    Returns the bonds and (M,) which ions are stuck all the same.

    `bonds` (M, N, N) is the state after the step and `before` the state
    before it. An ion can still become one molecule as long as its atoms
    are connected by revealed bonds and still-hidden pairs taken together.
    Where the pairs this step revealed as "no bond" broke that, the ones
    lying between the pieces are hidden again. They get another draw in a
    later step, when the network is told they are the last possible links.

    With the valence constraint on (`spare`, as in `keep_valence`) a hidden
    pair counts only while both its atoms have room for a bond, and joining
    k pieces takes k - 1 bonds, so the atoms must have 2 (k - 1) free
    valences between them. A step can then strand a piece by filling its
    last free atom, which hiding "no bond" draws again does not undo: such
    an ion is reported as stuck, for the caller to take the whole step back.

    An ion on its last step (`last`, (M,)) has no later step. Its pieces are
    joined one bond at a time, at the pair between two pieces that the
    network gave the highest chance of being bonded (`probabilities`
    (M, N, N, bond classes)), with that pair's likeliest bond order; under
    the valence constraint with a single bond, only where both atoms have
    room, and never two pieces with one free valence each while a third
    waits. If the bonds drawn in that same step have used the room up, the
    ion takes the step in the other order: its pieces are joined first,
    and the step's bonds are then put back, likeliest first, wherever they
    still fit. An ion that even so has no pair with room between two
    pieces is left in pieces.
    """
    hidden = probabilities.shape[-1]  # MASK follows the bond classes, so `bonds > 0` is "bonded or undecided"
    width = mask.shape[1]
    real = mask[:, :, None] & mask[:, None, :] & ~torch.eye(width, dtype=torch.bool, device=mask.device)

    def survey(bonds: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """(pairs of atoms nothing can connect any more, pairs a bond may join, ions that cannot end whole)."""
        if spare is None:
            split = real & ~connected(bonds > 0)
            return split, real, split.flatten(1).any(1)
        free = spare(bonds).clamp(min=0) * mask
        room = real & (free > 0)[:, :, None] & (free > 0)[:, None, :]
        split = real & ~connected((bonds > 0) & ((bonds < hidden) | room))
        piece = connected((bonds > 0) & (bonds < hidden)).float()  # atoms that revealed bonds already join
        count = (mask / piece.sum(-1)).sum(-1)  # number of pieces
        total = (piece @ free[..., None].float())[..., 0]  # free valences of the piece each atom is in
        safe = (total[:, :, None] + total[:, None, :] >= 3) | (count < 2.5)[:, None, None]
        short = free.sum(-1) + 1e-3 < 2 * (count - 1)
        return split, room & safe, split.flatten(1).any(1) | short

    split, _, _ = survey(bonds)
    bonds = bonds.masked_fill(split & (bonds == 0) & (before == hidden) & ~last[:, None, None], hidden)
    stuck = survey(bonds)[2] & ~last

    chance = 1 - probabilities[..., 0]
    order = probabilities[..., 1:].argmax(-1) + 1

    def join(bonds: Tensor) -> Tensor:
        """Bond the pieces of every ion on its last step, likeliest pair first, until no pair may join."""
        while True:
            split, room, _ = survey(bonds)
            open_pairs = split & room & last[:, None, None]
            rows = open_pairs.flatten(1).any(1).nonzero()[:, 0]
            if len(rows) == 0:
                return bonds
            pair = chance[rows].masked_fill(~open_pairs[rows], -1.0).flatten(1).argmax(1)
            first, second = pair // width, pair % width
            joined = order[rows, first, second] if spare is None else 1
            bonds[rows, first, second] = bonds[rows, second, first] = joined

    drawn = ((bonds > 0) & (bonds < hidden) & (before == hidden)).triu()  # this step's bonds, each pair once
    bonds = join(bonds)
    left = survey(bonds)[0].flatten(1).any(1) & last
    if spare is None or not left.any():
        return bonds, stuck
    aside = drawn & left[:, None, None]
    again = join(bonds.masked_fill(aside | aside.transpose(1, 2), 0))
    waiting = chance.masked_fill(~aside, -1.0).flatten(1)
    for _ in range(int(aside.flatten(1).sum(1).max())):
        best, pair = waiting.max(1)
        rows = (best >= 0).nonzero()[:, 0]
        pair = pair[rows]
        waiting[rows, pair] = -1.0
        first, second = pair // width, pair % width
        trial = again.clone()
        trial[rows, first, second] = trial[rows, second, first] = bonds[rows, first, second]
        room = spare(trial)
        fits = (room[rows, first] >= 0) & (room[rows, second] >= 0)
        again[rows[fits]] = trial[rows[fits]]
    whole = ~survey(again)[0].flatten(1).any(1)
    return torch.where((left & whole)[:, None, None], again, bonds), stuck


@torch.no_grad()
def sample(
    model: IonPairFlow,
    start: Batch,
    fixed: Tensor | None = None,
    steps: int | None = None,
    guidance: float = 1.0,
    constrain: bool | None = None,
    connect: bool | None = None,
    valence: bool | None = None,
    order: str = "together",
    reveal: str = "random",
    temperature: float = 1.0,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """Complete every ion of `start` that is not `fixed`; returns (atoms (M, N), bonds (M, N, N)).

    `start` gives the size, sign and partner of every ion (data.blank), and
    the clean labels of the ions marked in `fixed` (M,), which are kept as
    they are and condition their partners. `order` is "together" (both ions
    of a salt advance at once), "cation_first" or "anion_first" (one ion is
    finished before the other starts; twice the network evaluations).
    `reveal` is "random" (every hidden label has the same chance each step,
    the rule the flow is derived from) or "certain" (the same number of
    labels, the most certain first; see `most_certain`). `temperature` below
    1 sharpens the predictions that labels are drawn from. `constrain`,
    `connect` and `valence` turn on the charge, connection and valence
    constraints; None takes the checkpoint's setting.
    """
    if reveal not in ("random", "certain"):
        raise ValueError(f"reveal must be 'random' or 'certain', got {reveal!r}")
    config = model.config
    steps = steps or config.sample_steps
    constrain = config.charge_constraint if constrain is None else constrain
    connect = config.connect_constraint if connect is None else connect
    valence = config.valence_constraint if valence is None else valence
    table = reachable_charges(config) if constrain else None
    device = start.size.device
    fixed = torch.zeros(len(start), dtype=torch.bool, device=device) if fixed is None else fixed
    begin = torch.zeros(len(start), dtype=torch.long, device=device)
    if order != "together":
        late = (start.sign < 0) if order == "cation_first" else (start.sign > 0)
        begin[late & (start.partner >= 0)] = steps
    total = int(begin.max()) + steps

    limits = valence_limits(config).to(device) if valence else None
    orders = torch.tensor([*config.bond_orders, 0], device=device)  # what a bond class uses up; MASK nothing yet
    done = torch.where(fixed, 1.0, 0.0)
    state = hide(State(start.atoms, start.bonds, start.size, start.sign, start.partner, done), ~fixed, config)
    mask, pairs = start.mask, start.pairs
    for step in range(total):
        local = step - begin  # (M,) how far each ion's own clock has run
        active = ~fixed & (local >= 0) & (local < steps)
        time = (local.clamp(0, steps) / steps).masked_fill(fixed, 1.0)
        state.time = time.float()
        chance = reveal_probability(time, 1 / steps).masked_fill(local >= steps - 1, 1.0)  # the last step reveals all
        chance = (chance * active).float()
        atom_probabilities, bond_probabilities = predict(model, state, guidance, temperature)
        fits = None
        if limits is not None:  # no class the atom's bonds already exceed, no bond order an atom has no room for
            used = orders[state.bonds].sum(-1)
            fits = limits[:-1] >= used[:, :, None]
            atom_probabilities = restrict(atom_probabilities, fits)
            room = (limits[state.atoms] - used).clamp(min=0)
            room = torch.minimum(room[:, :, None], room[:, None, :])
            bond_probabilities = restrict(bond_probabilities, orders[:-1] <= room[..., None])

        hidden_atom = (state.atoms == config.num_atom_classes) & mask
        hidden_bond = (state.bonds == config.num_bond_classes) & pairs
        if reveal == "certain":
            reveal_atom, reveal_bond = most_certain(
                atom_probabilities, bond_probabilities, hidden_atom, hidden_bond, chance, generator
            )
        else:
            draw = torch.rand(hidden_atom.shape, generator=generator, device=device)
            reveal_atom = hidden_atom & (draw < chance[:, None])
            draw = torch.rand(hidden_bond.shape, generator=generator, device=device)
            reveal_bond = hidden_bond & (draw < chance[:, None, None])
        atoms = draw_atoms(atom_probabilities, reveal_atom, state, config, generator, table, fits)
        bonds = state.bonds.clone()
        if reveal_bond.any():
            bonds[reveal_bond] = torch.multinomial(bond_probabilities[reveal_bond], 1, generator=generator)[:, 0]
            lower = reveal_bond.transpose(1, 2)
            bonds[lower] = bonds.transpose(1, 2)[lower]  # one draw per unordered pair, mirrored
        last = active & (local >= steps - 1)
        spare = None
        if limits is not None:
            spare = partial(spare_valence, capacity=limits[atoms], orders=orders)
            bonds = keep_valence(bonds, state.bonds, spare, bond_probabilities, last)
        if connect:
            bonds, stuck = keep_whole(bonds, state.bonds, mask, bond_probabilities, last, spare)
            atoms = torch.where(stuck[:, None], state.atoms, atoms)  # a stuck ion does not take this step
            bonds = torch.where(stuck[:, None, None], state.bonds, bonds)
        state = State(atoms, bonds, state.size, state.sign, state.partner, state.time)
    return state.atoms, state.bonds


def generate(
    model: IonPairFlow, prior: SizePrior, count: int, seed: int = 0, batch_size: int = 512, **sampler
) -> list[tuple[tuple[str | None, str], tuple[str | None, str]]]:
    """Draw `count` salts from nothing; each is ((cation SMILES, "ok"), (anion SMILES, "ok")) or the failure reasons.

    Sizes come from `prior` and depend on `seed` alone, so two models
    sampled with the same seed are asked for the same sizes. `sampler` is
    passed to `sample` (steps, guidance, constrain, connect, valence, order,
    reveal, temperature). The result is what evaluation.generation.score_salts counts.
    """
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    cation, anion = prior.draw(count, torch.Generator().manual_seed(seed))
    order = torch.maximum(cation, anion).argsort(stable=True)  # batches of similar size
    generator = torch.Generator(device=device).manual_seed(seed)
    vocab = model.config.vocab()
    reads: list = [None] * count
    for rows in order.split(batch_size):
        sizes = torch.stack([cation[rows], anion[rows]], 1).flatten().to(device)
        index = torch.arange(len(sizes), device=device)
        sign = 1 - 2 * (index & 1)
        atoms, bonds = sample(model, blank(sizes, sign, index ^ 1), generator=generator, **sampler)
        ions = read_out(atoms, bonds, sign, vocab)
        for position, row in enumerate(rows.tolist()):
            reads[row] = (ions[2 * position], ions[2 * position + 1])
    model.train(was_training)
    return reads


def complete(
    model: IonPairFlow, prior: SizePrior, smiles: str, count: int, seed: int = 0, batch_size: int = 512, **sampler
) -> list[tuple[str | None, str]]:
    """Draw `count` partners for one given ion; each is (SMILES, "ok") or (None, why it is not a valid ion).

    The given ion is fully revealed from the first step and never changed:
    the condition the endpoint snaps train for. The partner's size is drawn
    from `prior` given the size of the given ion. Raises molgraph.Rejected
    if `smiles` is not one singly charged ion, and ValueError or KeyError if
    the model's vocabulary cannot hold it.
    """
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    vocab = model.config.vocab()
    ion = read_ion(smiles)
    atoms, bonds = (torch.from_numpy(array).long().to(device) for array in encode(ion, vocab))
    sizes = prior.draw_partner(-ion.sign, count, torch.Generator().manual_seed(seed), given=ion.num_atoms)
    generator = torch.Generator(device=device).manual_seed(seed)
    given_row = 0 if ion.sign > 0 else 1  # rows go cation, anion
    reads: list = [None] * count
    for rows in sizes.argsort(stable=True).split(batch_size):
        both = torch.full((len(rows), 2), ion.num_atoms)
        both[:, 1 - given_row] = sizes[rows]
        index = torch.arange(2 * len(rows), device=device)
        start = blank(both.flatten().to(device), 1 - 2 * (index & 1), index ^ 1)
        fixed = (index & 1) == given_row
        width = start.atoms.shape[1]
        start.atoms[fixed] = atoms[:width]
        start.bonds[fixed] = bonds[:width, :width]
        made_atoms, made_bonds = sample(model, start, fixed=fixed, generator=generator, **sampler)
        ions = read_out(made_atoms[~fixed], made_bonds[~fixed], start.sign[~fixed], vocab)
        for row, read in zip(rows.tolist(), ions):
            reads[row] = read
    model.train(was_training)
    return reads


def open_checkpoint(name: str, source: str, device: str | torch.device = "cpu") -> tuple[IonPairFlow, Path]:
    """The model of the run `name` (config.find_run) in eval mode, and the graph build of the IL collection `source`.

    For every script that samples from or scores a trained model against the
    real ILs. Raises ValueError if the checkpoint numbers its atom classes
    differently from that collection: it would read every IL as the wrong
    atoms (data.check_numbering).
    """
    model = IonPairFlow.from_checkpoint(find_run(name), device).eval()
    graphs = IL_SOURCES[source][1] / "graphs"
    check_numbering(model.config.vocab(), graphs)
    return model, graphs
