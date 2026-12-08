"""How much can one ion of an ionic liquid tell a model about the other?

Question: the research plan adds a pathway that lets the cation and the anion
exchange information while both are generated. How wide does that pathway
need to be? Whatever a generator learns from the partner, per salt it cannot
exceed the mutual information between the two ion identities, and that is at
most the entropy of the less varied ion:

    I(cation; anion) <= min(H(cation), H(anion))

This script measures, on one built IL catalogue:

  1. H(anion) and H(cation) over the training pairs, in nats. The smaller one
     is the ceiling on what partner information is worth, per salt.
  2. The mutual information of the training pairs themselves,
     H(cation) + H(anion) - H(pair). This is what a model can gain on the
     training set by memorising which cation was recorded with which anion.
     Most cations have one recorded anion, so most of it does not carry over
     to a new ion.
  3. The share of pairs whose anion is a single heavy atom. For those the
     anion block holds one token, so attention over it has nothing to choose
     between.
  4. What does carry over. The validation cations are all unseen in training.
     For each validation pair, how many nats does it take to name its anion
     with each of three predictors?
       popularity   the anion's frequency among training pairs
       class        that frequency within the cation's charge class
       neighbours   the anions of the 10 most similar training cations
     The drop from popularity to the best of the other two is information
     about the anion that a simple model already gets from a new cation.

Reading the fourth number: it is what these predictors find, not all there
is. It is scored only on validation pairs whose anion occurs in training,
since no predictor here can name an anion it has never seen; the script
reports how many pairs that leaves out. It is also split by whether the
validation cation has a training cation with an identical fingerprint (a
homologue that differs only in chain length, a stereoisomer, or another
drawing of the same ion), because copying the partner of a near-identical
cation is the easy case.

Ion identity is the SMILES string in the catalogue, so two drawings of one
ion count as two ions and inflate the entropies slightly.

Reads molecules.csv from an IL graph build (scripts/data/build_graphs.py).

Usage:
    python investigate/partner_information.py            # data/build/IL/graphs
    python investigate/partner_information.py FOLDER     # another build

Takes a few seconds. Prints the numbers and writes them to
data/investigate/partner_information/summary.json.
"""

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

from optimil2.data.build.il_graphs import IL_GRAPHS_DIR
from optimil2.data.build.il_molecules import read_table
from optimil2.data.ions import cation_class
from optimil2.paths import DATA, display

OUT_DIR = DATA / "investigate" / "partner_information"

NEIGHBOURS = 10
STRENGTHS = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)  # weight of the popularity fallback, chosen on an inner split
INNER_FRACTION = 0.1
SEED = 0

FINGERPRINTS = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

Pair = tuple[str, str]  # (cation SMILES, anion SMILES)


def entropy(counts: Counter) -> float:
    total = sum(counts.values())
    return -sum(n / total * math.log(n / total) for n in counts.values())


def fingerprint(smiles: str):
    return FINGERPRINTS.GetFingerprint(Chem.MolFromSmiles(smiles))


class Predictors:
    """Three predictors of a pair's anion from its cation, fitted on training pairs.

    Each returns the probability of one anion, and each is a distribution
    over the training anions: the probabilities of all of them sum to 1.
    """

    def __init__(self, pairs: list[Pair]):
        counts = Counter(anion for _, anion in pairs)
        total = sum(counts.values()) + len(counts)  # one extra count per anion
        self.popularity = {anion: (n + 1) / total for anion, n in counts.items()}
        self.by_cation: dict[str, Counter] = defaultdict(Counter)
        self.by_class: dict[str, Counter] = defaultdict(Counter)
        for cation, anion in pairs:
            self.by_cation[cation][anion] += 1
        self.cations = list(self.by_cation)
        self.fingerprints = [fingerprint(cation) for cation in self.cations]
        for cation, anions in self.by_cation.items():
            self.by_class[cation_class(Chem.MolFromSmiles(cation))].update(anions)

    def _blend(self, evidence: list[tuple[float, Counter]], anion: str, strength: float) -> float:
        """Average the anion's share in each piece of evidence, with popularity counting as `strength` more."""
        share = sum(weight * counts[anion] / sum(counts.values()) for weight, counts in evidence)
        weight = sum(weight for weight, _ in evidence)
        return (share + strength * self.popularity[anion]) / (weight + strength)

    def popularity_only(self, cation: str, anion: str, strength: float) -> float:
        return self.popularity[anion]

    def charge_class(self, cation: str, anion: str, strength: float) -> float:
        counts = self.by_class.get(cation_class(Chem.MolFromSmiles(cation)))
        # Weighted by the class's number of pairs, so the fallback is worth `strength` pairs.
        return self._blend([(sum(counts.values()), counts)] if counts else [], anion, strength)

    def neighbours(self, cation: str, anion: str, strength: float) -> float:
        similarities = DataStructs.BulkTanimotoSimilarity(fingerprint(cation), self.fingerprints)
        nearest = sorted(range(len(similarities)), key=similarities.__getitem__, reverse=True)[:NEIGHBOURS]
        return self._blend([(similarities[i], self.by_cation[self.cations[i]]) for i in nearest], anion, strength)

    def has_identical_fingerprint(self, cation: str) -> bool:
        return max(DataStructs.BulkTanimotoSimilarity(fingerprint(cation), self.fingerprints)) == 1.0


def mean_nll(predict, pairs: list[Pair], strength: float) -> float:
    return -sum(math.log(predict(cation, anion, strength)) for cation, anion in pairs) / len(pairs)


def choose_strength(name: str, train: list[Pair]) -> float:
    """Pick the fallback strength on training cations set aside, never on the validation split."""
    cations = sorted({cation for cation, _ in train})
    random.Random(SEED).shuffle(cations)
    held_out = set(cations[: int(len(cations) * INNER_FRACTION)])
    inner = Predictors([pair for pair in train if pair[0] not in held_out])
    scored = [pair for pair in train if pair[0] in held_out and pair[1] in inner.popularity]
    return min(STRENGTHS, key=lambda strength: mean_nll(getattr(inner, name), scored, strength))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("folder", type=Path, nargs="?", default=IL_GRAPHS_DIR, help="IL graph build holding molecules.csv")
    folder = parser.parse_args().folder
    RDLogger.DisableLog("rdApp.*")
    rows = read_table(folder)
    train = [(row["cation"], row["anion"]) for row in rows if row["split"] == "train"]
    val = [(row["cation"], row["anion"]) for row in rows if row["split"] == "val"]

    anions, cations = Counter(a for _, a in train), Counter(c for c, _ in train)
    h_anion, h_cation = entropy(anions), entropy(cations)
    memorisable = h_anion + h_cation - entropy(Counter(train))
    single_atom = sorted(a for a in anions if Chem.MolFromSmiles(a).GetNumAtoms() == 1)
    single_atom_share = sum(anions[a] for a in single_atom) / len(train)

    predictors = Predictors(train)
    scored = [pair for pair in val if pair[1] in anions]
    twins = {cation for cation in {c for c, _ in val} if predictors.has_identical_fingerprint(cation)}
    groups = {
        "all": scored,
        "identical_fingerprint_in_train": [pair for pair in scored if pair[0] in twins],
        "no_identical_fingerprint_in_train": [pair for pair in scored if pair[0] not in twins],
    }
    names = ("popularity_only", "charge_class", "neighbours")
    strengths = {name: 0.0 if name == "popularity_only" else choose_strength(name, train) for name in names}
    nll = {
        group: {name: mean_nll(getattr(predictors, name), pairs, strengths[name]) for name in names}
        for group, pairs in groups.items()
    }
    recovered = {group: scores["popularity_only"] - min(scores.values()) for group, scores in nll.items()}

    summary = {
        "source": display(folder / "molecules.csv"),
        "train_pairs": len(train),
        "train_distinct_pairs": len(set(train)),
        "train_anions": len(anions),
        "train_cations": len(cations),
        "entropy_anion_nats": h_anion,
        "entropy_cation_nats": h_cation,
        "ceiling_nats_per_salt": min(h_anion, h_cation),
        "equally_likely_anions_with_that_entropy": math.exp(h_anion),
        "train_mutual_information_nats": memorisable,
        "share_train_pairs_with_single_atom_anion": single_atom_share,
        "single_atom_anions": single_atom,
        "val_pairs": len(val),
        "val_pairs_scored": len(scored),
        "val_cations": len({c for c, _ in val}),
        "val_cations_with_identical_fingerprint_in_train": len(twins),
        "pairs_per_group": {group: len(pairs) for group, pairs in groups.items()},
        "fallback_strength": strengths,
        "nll_nats": nll,
        "recovered_nats_per_salt": recovered,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(f"catalogue: {summary['source']}")
    print(f"training pairs: {len(train)} ({len(set(train))} distinct)")
    print(f"H(anion)  = {h_anion:.2f} nats over {len(anions)} anions (as varied as {math.exp(h_anion):.0f} equally likely ones)")
    print(f"H(cation) = {h_cation:.2f} nats over {len(cations)} cations")
    print(f"ceiling on partner information: {min(h_anion, h_cation):.2f} nats per salt")
    print(f"mutual information of the training pairs (memorisable): {memorisable:.2f} nats per salt")
    print(f"training pairs with a single-atom anion: {single_atom_share:.1%} {single_atom}")
    print(f"\nvalidation pairs: {len(val)}, scored (anion occurs in training): {len(scored)}")
    print(f"validation cations with a fingerprint-identical training cation: {len(twins)} of {summary['val_cations']}")
    print(f"fallback strengths chosen on an inner split: {strengths}")
    print("\nnats to name the anion of a validation pair (lower is better):")
    print(f"  {'validation cations':<34}{'pairs':>6}{'popularity':>12}{'class':>8}{'neighbours':>12}{'recovered':>11}")
    for group, scores in nll.items():
        print(
            f"  {group:<34}{len(groups[group]):>6}{scores['popularity_only']:>12.2f}{scores['charge_class']:>8.2f}"
            f"{scores['neighbours']:>12.2f}{recovered[group]:>11.2f}"
        )


if __name__ == "__main__":
    main()
