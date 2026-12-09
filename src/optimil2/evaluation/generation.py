"""Generation from nothing: what the sampler makes when it is given only two sizes.

`evaluate_generation` draws salts from a checkpoint and reports four things:

    counts          valid cations, valid anions and valid pairs out of every
                    draw; the invalid draws by reason; among the valid pairs,
                    the distinct cations, anions and pairs, and each distinct
                    pair by how it is new
    similarity      for the new ions, how close each is to its nearest
                    training ion, next to the same number for the real
                    held-out ions
    held_out_found  generated ions and salts that are real held-out ones
    recovery        optional: given one ion of a held-out salt, how often the
                    sampler returns the true partner

Decisions:
- Every draw counts. An invalid draw stays in the denominator of the three
  validity shares, and each side is scored on its own, so the report shows
  which side fails. An ion is valid if RDKit accepts the graph, it is one
  connected piece, it has the charge of its sign and no radical
  (`model.data.read_out`, which also names the reason when it is not).
- Everything after validity is counted on complete valid pairs only: a valid
  cation drawn next to an invalid anion is not a salt candidate.
- Counts are raw, not scaled. Compare checkpoints at the same number of
  draws: counts of distinct things do not scale with it.
- "New" means absent from the training split of the real ILs, per sign. A
  model pretrained on PubChem has seen far more ions than that, so the ions
  that are new here but were in pretraining are counted too
  (`new_in_pretraining`): those were copied, not invented.
- Every distinct valid pair falls in exactly one of five classes, which sum to
  the number of distinct pairs: a training pair, a new pairing of two training
  ions, a new cation with a training anion, a new anion with a training
  cation, or two new ions. These are different claims, and one "novelty"
  share would hide which of them the model earned.
- A one-atom ion (a halide) cannot be a structural invention, so new ions are
  also counted with at least two heavy atoms (`new_polyatomic`).
- Similarity is to the nearest training ion of the same sign
  (`data.similarity`). The real held-out ions are scored against the same
  reference: they say how far genuinely unseen chemistry sits from the
  training set, which is the scale the generated ions are read against. The
  split holds out cations, so there may be few or no held-out anions; the
  number scored is always reported.
- Every model is asked for the same sizes: they are drawn from the training
  ILs' size histogram with the same seed, whatever the checkpoint.
"""

import time
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem

from optimil2.data.build.il_molecules import read_table
from optimil2.data.molgraph import read_ion
from optimil2.data.similarity import fingerprints, nearest
from optimil2.model.data import Salts, SizePrior, read_out
from optimil2.model.flow import IonPairFlow, generate, sample

Read = tuple[str | None, str]  # one generated ion: (canonical SMILES, "ok"), or (None, why it is not a valid ion)
Pair = tuple[str, str]  # (cation, anion) as canonical SMILES
SIGNS = ("cation", "anion")


def salt_pairs(graphs: Path, split: str) -> set[Pair]:
    """The ILs of one split of a graph build, each ion written as the sampler's read-out writes it."""
    rows = [row for row in read_table(graphs) if row["split"] == split]
    return {(read_ion(row["cation"]).smiles, read_ion(row["anion"]).smiles) for row in rows}


def valid_pairs(samples: list[tuple[Read, Read]]) -> list[Pair]:
    """The draws in which both ions are valid, one entry per draw."""
    return [(cation, anion) for (cation, _), (anion, _) in samples if cation is not None and anion is not None]


def score_salts(samples: list[tuple[Read, Read]], train: Iterable[Pair], seen_ions: set[str] | None = None) -> dict:
    """Count what a two-ion model generated.

    `samples` holds one (cation, anion) per draw, each ion as
    `model.data.read_out` returns it. `train` holds the training salts and
    `seen_ions` any further ions the model saw in pretraining.

        draws               how many draws were scored
        valid               draws whose cation, whose anion, and whose two ions are valid
        valid_percent       the same three as shares of all draws
        failures            per sign, the invalid draws by reason
        distinct            among valid pairs: different cations, anions and pairs
        pair_uniqueness     distinct pairs over valid pairs; None with no valid pair
        new                 distinct ions of valid pairs that no training salt has
        new_polyatomic      ... with at least two heavy atoms
        new_in_pretraining  ... that are in `seen_ions`: copied, not invented
        novelty             every distinct pair in one of five classes (see the module docstring)
    """
    if not samples:
        raise ValueError("no samples to score")
    train = set(train)
    known = {"cation": {cation for cation, _ in train}, "anion": {anion for _, anion in train}}
    seen_ions = seen_ions or set()
    failures: dict[str, dict[str, int]] = {sign: {} for sign in SIGNS}
    valid = {sign: 0 for sign in SIGNS}
    for draw in samples:
        for sign, (smiles, reason) in zip(SIGNS, draw):
            if smiles is None:
                failures[sign][reason] = failures[sign].get(reason, 0) + 1
            else:
                valid[sign] += 1
    pairs = valid_pairs(samples)
    distinct = set(pairs)
    made = {"cation": {cation for cation, _ in distinct}, "anion": {anion for _, anion in distinct}}
    new = {sign: made[sign] - known[sign] for sign in SIGNS}

    novelty = {"training_pair": 0, "new_pairing": 0, "new_cation_only": 0, "new_anion_only": 0, "both_new": 0}
    for pair in distinct:
        new_cation, new_anion = pair[0] in new["cation"], pair[1] in new["anion"]
        if new_cation and new_anion:
            novelty["both_new"] += 1
        elif new_cation:
            novelty["new_cation_only"] += 1
        elif new_anion:
            novelty["new_anion_only"] += 1
        else:
            novelty["training_pair" if pair in train else "new_pairing"] += 1

    counts = {"cations": valid["cation"], "anions": valid["anion"], "pairs": len(pairs)}
    return {
        "draws": len(samples),
        "valid": counts,
        "valid_percent": {name: round(100 * count / len(samples), 2) for name, count in counts.items()},
        "failures": {sign: dict(sorted(reasons.items())) for sign, reasons in failures.items()},
        "distinct": {"cations": len(made["cation"]), "anions": len(made["anion"]), "pairs": len(distinct)},
        "pair_uniqueness": round(len(distinct) / len(pairs), 4) if pairs else None,
        "new": {f"{sign}s": len(new[sign]) for sign in SIGNS},
        "new_polyatomic": {f"{sign}s": sum(heavy_atoms(ion) >= 2 for ion in new[sign]) for sign in SIGNS},
        "new_in_pretraining": {f"{sign}s": len(new[sign] & seen_ions) for sign in SIGNS},
        "novelty": novelty,
    }


def heavy_atoms(smiles: str) -> int:
    """Atoms other than hydrogen in an ion."""
    return Chem.MolFromSmiles(smiles).GetNumHeavyAtoms()


def spread(values: list[float]) -> dict:
    """How many values there are and their quartiles; the quartiles are None when there is nothing to summarise."""
    if not values:
        return {"ions": 0, "q25": None, "median": None, "q75": None}
    q25, median, q75 = (round(float(value), 4) for value in np.percentile(values, [25, 50, 75]))
    return {"ions": len(values), "q25": q25, "median": median, "q75": q75}


def novel_similarity(pairs: Iterable[Pair], train: Iterable[Pair], held_out: Iterable[Pair]) -> dict:
    """Similarity of new ions to their nearest training ion of the same sign, generated against real.

    `pairs` are the valid generated salts. Per sign, "generated" summarises
    the distinct generated ions that no training salt has, and "held_out"
    the distinct ions of the real held-out salts that no training salt has.
    """
    pairs, train, held_out = set(pairs), set(train), set(held_out)
    out: dict = {"generated": {}, "held_out": {}}
    for side, sign in enumerate(SIGNS):
        known = {pair[side] for pair in train}
        reference = fingerprints(sorted(known))
        for name, source in (("generated", pairs), ("held_out", held_out)):
            ions = sorted({pair[side] for pair in source} - known)
            values = [value for value in nearest(ions, reference) if value is not None] if ions else []
            out[name][f"{sign}s"] = spread(values)
    return out


def held_out_found(pairs: Iterable[Pair], train: Iterable[Pair], held_out: Iterable[Pair]) -> dict:
    """Generated ions and salts that are real held-out ones the model never trained on, out of how many there are."""
    pairs, train, held_out = set(pairs), set(train), set(held_out)
    out: dict = {}
    for side, sign in enumerate(SIGNS):
        unseen = {pair[side] for pair in held_out} - {pair[side] for pair in train}
        out[f"{sign}s"] = len({pair[side] for pair in pairs} & unseen)
        out[f"of_{sign}s"] = len(unseen)
    out["salts"], out["of_salts"] = len(pairs & (held_out - train)), len(held_out - train)
    return out


@torch.no_grad()
def partner_recovery(model: IonPairFlow, salts: Salts, repeats: int = 8, batch_size: int = 512, **sampler) -> dict:
    """How often the sampler returns the true partner of an ion it is given, for each sign.

    One ion of each salt is kept as it is and the other is generated
    `repeats` times, at the size of the true partner. Reported for
    "cation_given" and "anion_given": the share of draws that are exactly
    the true partner, the share that are valid ions, and the number of
    draws. `sampler` goes to `flow.sample`. With the `none` exchange the
    kept ion cannot matter, so that model's share is what the partner's
    size and its frequency in the training data give on their own.
    """
    was_training = model.training
    model.eval()
    vocab = model.config.vocab()
    device = salts.cation.device
    out: dict = {}
    for name, sign in (("cation_given", 1), ("anion_given", -1)):
        exact = valid = total = 0
        for rows in torch.arange(len(salts), device=device).split(batch_size):
            batch = salts.batch(rows)
            given = batch.sign == sign
            wanted = (~given).nonzero()[:, 0].tolist()
            truth = read_out(batch.atoms, batch.bonds, batch.sign, vocab)
            for repeat in range(repeats):
                generator = torch.Generator(device=device).manual_seed(repeat)
                atoms, bonds = sample(model, batch, fixed=given, generator=generator, **sampler)
                made = read_out(atoms, bonds, batch.sign, vocab)
                total += len(wanted)
                valid += sum(made[row][1] == "ok" for row in wanted)
                exact += sum(made[row][0] == truth[row][0] for row in wanted)
        out[name] = {"true_partner": exact / total, "valid": valid / total, "draws": total}
    model.train(was_training)
    return out


def evaluate_generation(
    model: IonPairFlow,
    training: Salts,
    train: set[Pair],
    held_out: set[Pair],
    draws: int = 1000,
    seed: int = 0,
    seen_ions: set[str] | None = None,
    **sampler,
) -> dict:
    """Draw `draws` salts from nothing and report on them (see the module docstring).

    `training` gives the size histogram the sizes are drawn from, `train`
    and `held_out` the real salts of the two splits, `seen_ions` the
    pretraining ions. `sampler` is passed to `flow.generate`.
    """
    started = time.time()
    samples = generate(model, SizePrior.from_salts(training), draws, seed=seed, **sampler)
    seconds = round(time.time() - started, 1)
    pairs = valid_pairs(samples)
    distinct = sorted(set(pairs))
    return {
        "sampler": {**sampler, "steps": sampler.get("steps") or model.config.sample_steps, "seed": seed, "seconds": seconds},
        "counts": score_salts(samples, train, seen_ions),
        "similarity": novel_similarity(pairs, train, held_out),
        "held_out_found": held_out_found(pairs, train, held_out),
        "examples": [f"{cation}.{anion}" for cation, anion in distinct[:: max(1, len(distinct) // 12)]][:12],
    }
