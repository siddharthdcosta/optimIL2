"""Denoising on held-out salts: how well the network fills in hidden labels of real ILs.

One ion of each held-out salt is the target. A share of its labels is hidden
and the network predicts them with the other ion, the partner, in full view.
`denoise` reports, per target sign and per share hidden:

    atom and bond cross-entropy   nats per hidden label, with the true partner
    bond presence                 precision, recall and F1 of "these two atoms are bonded"
    bond type accuracy            on true bonds, the share given their exact order
    partner benefit               what the true partner is worth: the same
                                  hidden labels scored with another ion in
                                  its place, and with the partner hidden

`loss_by_time` is the companion for a model with no partner to look at (the
single-ion pretraining phase): both ions hidden to the same degree.

Decisions:
- The partner is fully revealed, not partly hidden. That is the condition in
  which a partner can help most, so it is the cleanest test of the exchange
  between the ions. A model without the exchange must score a benefit of
  exactly zero, which checks the measurement itself.
- "25% hidden" hides each label independently with probability 0.25, as
  training does, so the count per ion varies around the share. Each setting
  is scored on `draws` different maskings to steady the numbers.
- Nothing random is stored. Which labels are hidden is a function of (seed,
  salt, draw) (`flow.keyed_uniform`), and the substitute partners follow from
  the data alone, so every checkpoint is scored on identical masks and swaps
  without an evaluation file to keep in step with the data.
- The substitute partner (`matched_swaps`) has the sign and the size of the
  true one, is not the true one, and is not known to pair with the target in
  any real salt. Among the ions that qualify it is the one whose frequency in
  the held-out salts is closest to the true partner's, so that a common
  anion is not swapped for a rare one. A salt with no such ion is left out of
  the benefit and counted: `eligible` says how many salts the number rests on.
- The benefit is a difference of cross-entropies on the same hidden
  positions: swapped minus true. Positive means the right partner helped.
  Its standard error treats salts with the same target ion as one cluster,
  because the real ILs reuse a few anions in hundreds of salts.
- Bonds are scored on the hidden unordered atom pairs of the target, each
  once, never on padding or an atom with itself. The decision rule is the
  most probable class; "bonded" is any class but no-bond. Bond type accuracy
  is over true bonds only, and predicting no bond there is an error, so the
  many unbonded pairs cannot inflate it.
"""

import math
import random
from collections import Counter

import torch
from torch import Tensor

from optimil2.model.data import Batch, Salts
from optimil2.model.flow import IonPairFlow, corrupt, hide, objective, score
from optimil2.model.train import VALIDATION_SEED, Tally

SIGNS = ("cation", "anion")
SWAPPED, HIDDEN = 1, 2  # rows of the per-condition sums; row 0 is the true partner
BY_TIME_DRAW, DENOISE_DRAW = 1_000, 10_000  # keep these masks apart from validation's draws 0, 1, 2, ...


def _logits(model: IonPairFlow, state) -> tuple[Tensor, Tensor]:
    device = state.atoms.device
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=model.config.amp and device.type == "cuda"):
        return model(state)


@torch.no_grad()
def loss_by_time(
    model: IonPairFlow, batches: list[Batch], times: tuple[float, ...] = (0.1, 0.3, 0.5, 0.7, 0.9, 0.97)
) -> dict[str, dict[str, float]]:
    """Cross-entropy per hidden label with every ion at the same time, for each of `times`.

    The training loss averages over all times, and most of it comes from
    early ones, where little is visible and no model can say much. Whether a
    sample ends as a valid ion is decided late, when a few labels are left
    and the visible ones nearly determine them. Two models can have the same
    validation loss and differ several-fold at time 0.9; this is the table
    that shows it. Masks are fixed, as in `train.validate`.
    """
    config = model.config
    was_training = model.training
    model.eval()
    out = {}
    for index, share in enumerate(times):
        tally = Tally()
        for batch in batches:
            time = torch.full((len(batch),), share, device=batch.atoms.device)
            state = corrupt(batch, time, config, VALIDATION_SEED, BY_TIME_DRAW + index)
            terms = score(_logits(model, state), batch, state, config)
            tally.add(objective(terms, batch, config), terms, batch)
        report = tally.report()
        out[f"{share:g}"] = {name: value for name, value in report.items() if "nats_per_label" in name or "bond_" in name}
    model.train(was_training)
    return out


def pairs_of(salts: Salts) -> set[tuple[str, str]]:
    """The (cation, anion) SMILES of `salts`, as its table of ions writes them."""
    smiles = salts.ions.smiles
    return {(smiles[cation], smiles[anion]) for cation, anion in zip(salts.cation.tolist(), salts.anion.tolist())}


def matched_swaps(
    salts: Salts, known: set[tuple[str, str]] = frozenset(), size_tolerance: int = 0
) -> dict[str, tuple[Tensor, Tensor]]:
    """For each salt and each target sign, another ion to show in place of the true partner.

    Returns, for "cation" (the cation is the target, so its anion is
    replaced) and for "anion": the row in `salts.ions` of the substitute for
    every salt, and which salts have one. `known` holds further real pairs
    that must not be produced, such as the training salts; the pairs of
    `salts` are always excluded. `size_tolerance` is how many atoms the
    substitute may differ from the true partner by: 0 for an exact match.
    A salt without a substitute keeps its true partner and is not eligible.
    """
    smiles, size = salts.ions.smiles, salts.ions.size.tolist()
    cation, anion = salts.cation.tolist(), salts.anion.tolist()
    known = set(known) | pairs_of(salts)
    frequency = Counter(cation + anion)
    order = random.Random(VALIDATION_SEED)
    out = {}
    for name, targets, partners in (("cation", cation, anion), ("anion", anion, cation)):
        pool = sorted(set(partners))
        substitute, eligible = [], []
        for target, partner in zip(targets, partners):

            def paired(other: int) -> bool:
                pair = (smiles[target], smiles[other]) if name == "cation" else (smiles[other], smiles[target])
                return pair in known

            def distance(other: int) -> tuple[int, float, float]:
                # Nearest size first, then nearest frequency; the last entry breaks ties without favouring low rows.
                return (
                    abs(size[other] - size[partner]),
                    abs(math.log(frequency[other] / frequency[partner])),
                    order.random(),
                )

            candidates = [
                other
                for other in pool
                if other != partner and abs(size[other] - size[partner]) <= size_tolerance and not paired(other)
            ]
            eligible.append(bool(candidates))
            substitute.append(min(candidates, key=distance) if candidates else partner)
        device = salts.cation.device
        out[name] = (torch.tensor(substitute, device=device), torch.tensor(eligible, device=device))
    return out


def _ratio(values: Tensor, weights: Tensor, clusters: Tensor, count: int) -> tuple[float, float]:
    """sum(values) / sum(weights) over salts, and its standard error with salts clustered by target ion."""
    total = float(weights.sum())
    if total == 0:
        return float("nan"), float("nan")
    estimate = float(values.sum()) / total
    residual = values - estimate * weights
    sums = torch.zeros(count, dtype=torch.float64, device=values.device).index_add_(0, clusters, residual)
    return estimate, float(sums.square().sum().sqrt()) / total


def _f1(bonded: float, guessed: float, both: float) -> float:
    """F1 of "these two atoms are bonded" from the true bonds, the predicted bonds and those in both."""
    return 2 * both / max(bonded + guessed, 1)


@torch.no_grad()
def denoise(
    model: IonPairFlow,
    salts: Salts,
    swaps: dict[str, tuple[Tensor, Tensor]],
    hidden_shares: tuple[float, ...] = (0.25, 0.5, 0.75),
    draws: int = 4,
    batch_size: int = 256,
) -> dict:
    """Score the model on hidden labels of `salts`, per target sign and share hidden (see the module docstring).

    `swaps` is `matched_swaps(salts, ...)`. For "cation" and "anion" as the
    target, and for each share as a key such as "0.25":

        hidden_atoms, true_bonds   how many labels the numbers rest on
        atom_nats_per_label        cross-entropy per hidden atom, true partner in view
        bond_nats_per_label        the same per hidden atom pair
        bond_precision, bond_recall, bond_f1, bond_type_accuracy
        partner_hidden             the two cross-entropies and the bond F1 on
                                   the same hidden labels with the partner
                                   fully hidden: the ion on its own
        partner                    on the salts with a substitute: `eligible`
                                   of them, with `distinct_targets` different
                                   target ions; then for "atom" and "bond"
                                   the nats per hidden label with the true
                                   partner, the swapped one and a hidden one,
                                   and the two differences from true with
                                   their standard errors
    """
    config = model.config
    was_training = model.training
    model.eval()
    count, device = len(salts), salts.cation.device
    out: dict = {"salts": count, "draws": draws}
    for side, name in enumerate(SIGNS):
        substitute, eligible = swaps[name]
        swapped = Salts(salts.ions, salts.cation, substitute) if side == 0 else Salts(salts.ions, substitute, salts.anion)
        target = (salts.cation, salts.anion)[side]
        out[name] = {}
        for index, share in enumerate(hidden_shares):
            nats = torch.zeros(3, 2, count, dtype=torch.float64, device=device)  # partner shown, (atom, bond), salt
            hidden = torch.zeros(2, count, dtype=torch.float64, device=device)  # hidden labels: (atom, bond), salt
            bonds = torch.zeros(3, 4, dtype=torch.float64, device=device)  # partner shown, the four bond counts
            for rows in torch.arange(count, device=device).split(batch_size):
                true, other = salts.batch(rows), swapped.batch(rows)
                mine = (torch.arange(len(true), device=device) & 1) == side
                time = torch.where(mine, 1.0 - share, 1.0)
                for draw in range(draws):
                    number = DENOISE_DRAW + 100 * index + draw
                    state = corrupt(true, time, config, VALIDATION_SEED, number)
                    # The target has the same key in both batches, so the same labels of it are hidden in each.
                    views = ((true, state), (other, corrupt(other, time, config, VALIDATION_SEED, number)),
                             (true, hide(state, ~mine, config)))
                    for which, (batch, view) in enumerate(views):
                        terms = score(_logits(model, view), batch, view, config)
                        nats[which, 0, rows] += terms.atom[mine].double()
                        nats[which, 1, rows] += terms.bond[mine].double()
                        bonds[which] += terms.bond_counts[mine].sum(0).double()
                        if which == 0:
                            hidden[0, rows] += terms.hidden_atoms[mine].double()
                            hidden[1, rows] += terms.hidden_bonds[mine].double()
            bonded, guessed, both, right = bonds[0].tolist()
            precision, recall = both / max(guessed, 1), both / max(bonded, 1)
            partner: dict = {"eligible": int(eligible.sum()), "distinct_targets": int(torch.unique(target[eligible]).numel())}
            for label, kind in enumerate(("atom", "bond")):
                weights, clusters = hidden[label, eligible], target[eligible]
                shown = [_ratio(nats[which, label, eligible], weights, clusters, len(salts.ions))[0] for which in range(3)]
                differences = {
                    f"{other}_minus_true": _ratio(
                        (nats[which, label] - nats[0, label])[eligible], weights, clusters, len(salts.ions)
                    )
                    for other, which in (("swapped", SWAPPED), ("hidden", HIDDEN))
                }
                partner[kind] = {"true": shown[0], "swapped": shown[SWAPPED], "hidden": shown[HIDDEN]}
                for key, (value, error) in differences.items():
                    partner[kind] |= {key: value, f"{key}_se": error}
            out[name][f"{share:g}"] = {
                "hidden_atoms": int(hidden[0].sum()),
                "true_bonds": int(bonded),
                "atom_nats_per_label": float(nats[0, 0].sum() / hidden[0].sum().clamp(min=1)),
                "bond_nats_per_label": float(nats[0, 1].sum() / hidden[1].sum().clamp(min=1)),
                "bond_precision": precision,
                "bond_recall": recall,
                "bond_f1": _f1(bonded, guessed, both),
                "bond_type_accuracy": right / max(bonded, 1),
                "partner_hidden": {
                    "atom_nats_per_label": float(nats[HIDDEN, 0].sum() / hidden[0].sum().clamp(min=1)),
                    "bond_nats_per_label": float(nats[HIDDEN, 1].sum() / hidden[1].sum().clamp(min=1)),
                    "bond_f1": _f1(*bonds[HIDDEN, :3].tolist()),
                },
                "partner": partner,
            }
    model.train(was_training)
    return out
