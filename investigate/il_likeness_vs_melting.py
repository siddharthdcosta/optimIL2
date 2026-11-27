"""Does looking like a known ionic liquid predict being one?

Question: "IL-like" in this repo means structurally similar to the ions of
known ILs. An ionic liquid is defined differently: a salt that melts below
100 °C. How well does the first stand in for the second? Among organic salts
with a measured melting point:

  1. What share melts below 100 °C, by how similar the cation is to the
     nearest known IL cation? Same for the anion.
  2. What share melts below 100 °C for each kind of cation and anion?
  3. How many measured liquids lie far from known IL chemistry?

Sources: the two melting-point files from ILGen (data/raw/ilgen/), 1:1 salts
only. "Known IL ions" are the ions of the cleaned real ILs (il_molecules.py).
An ion that is itself a known IL ion is reported in its own row, since its
similarity would be 1 by construction.

Caveat: these are the salts somebody chose to measure. Salts outside the IL
literature are mostly pharmaceutical and crystal-engineering salts, which are
studied because they are solids, so the shares below are not the odds for a
random new salt.

Usage:
    python scripts/data/ilgen.py                 # once, to download
    python investigate/il_likeness_vs_melting.py # a few seconds
"""

import csv
import statistics
from collections import defaultdict

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

from optimil2.data.processing.il_molecules import load_molecules
from optimil2.data.processing.ions import anion_class, cation_class
from optimil2.data.processing.molgraph import Rejected, read_il
from optimil2.data.raw.ilgen import ILGEN_DIR

LIQUID_BELOW_K = 373.15
BINS = ((0.0, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 1.01))
FILES = (("il_melting_points.csv", "Melting point (K)"), ("general_melting_points.csv", "mpK"))

_generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def fingerprint(smiles: str):
    return _generator.GetFingerprint(Chem.MolFromSmiles(smiles))


def read_salts() -> dict[tuple[str, str], float]:
    """(cation, anion) -> melting point in K, for every 1:1 salt in the two files."""
    values = defaultdict(list)
    for name, column in FILES:
        with open(ILGEN_DIR / name, newline="") as file:
            for row in csv.DictReader(file):
                try:
                    il = read_il(row["smiles"])
                    kelvin = float(row[column])
                except (Rejected, ValueError):
                    continue
                values[(il.cation, il.anion)].append(kelvin)
    return {pair: statistics.median(kelvins) for pair, kelvins in values.items()}


def report(title: str, groups: dict[str, list[float]], order: list[str] | None = None) -> None:
    print(f"\n{title}")
    print(f"  {'':45s} {'salts':>6s} {'liquid':>7s} {'share':>6s} {'median mp':>10s}")
    for name in order or sorted(groups, key=lambda n: -len(groups[n])):
        kelvins = groups.get(name, [])
        if not kelvins:
            continue
        liquid = sum(k < LIQUID_BELOW_K for k in kelvins)
        print(
            f"  {name:45s} {len(kelvins):6d} {liquid:7d} {100 * liquid / len(kelvins):5.0f}% "
            f"{statistics.median(kelvins) - 273.15:8.0f} °C"
        )


def similarity_groups(salts: dict, which: int, known: set[str]) -> dict[str, list[float]]:
    """Melting points grouped by how close the cation (which=0) or anion (which=1) is to a known IL ion."""
    known_fps = [fingerprint(s) for s in sorted(known)]
    nearest = {}
    groups = defaultdict(list)
    for pair, kelvin in salts.items():
        ion = pair[which]
        if ion in known:
            groups["is a known IL ion"].append(kelvin)
            continue
        if ion not in nearest:
            nearest[ion] = max(DataStructs.BulkTanimotoSimilarity(fingerprint(ion), known_fps))
        for low, high in BINS:
            if low <= nearest[ion] < high:
                groups[f"not known, nearest known IL ion {low:.1f}-{min(high, 1.0):.1f}"].append(kelvin)
    return groups


def main() -> None:
    RDLogger.DisableLog("rdApp.*")
    salts = read_salts()
    kelvins = list(salts.values())
    liquid = sum(k < LIQUID_BELOW_K for k in kelvins)
    print(f"1:1 organic salts with a melting point: {len(salts):,}; melting below 100 °C: {liquid:,} ({100 * liquid / len(salts):.0f}%)")

    ils = load_molecules().ils()
    known_cations = {il.cation for il in ils}
    known_anions = {il.anion for il in ils}
    order = ["is a known IL ion"] + [f"not known, nearest known IL ion {low:.1f}-{min(high, 1.0):.1f}" for low, high in reversed(BINS)]

    by_cation = similarity_groups(salts, 0, known_cations)
    by_anion = similarity_groups(salts, 1, known_anions)
    report("By the cation's similarity to known IL cations", by_cation, order)
    report("By the anion's similarity to known IL anions", by_anion, order)

    # Both ions together: is each one a known IL ion?
    both = defaultdict(list)
    for (cation, anion), kelvin in salts.items():
        key = f"cation {'known' if cation in known_cations else 'new'}, anion {'known' if anion in known_anions else 'new'}"
        both[key].append(kelvin)
    report("By whether each ion is a known IL ion", both)

    cation_groups, anion_groups = defaultdict(list), defaultdict(list)
    classes = {}
    for (cation, anion), kelvin in salts.items():
        for ion, classify, groups in ((cation, cation_class, cation_groups), (anion, anion_class, anion_groups)):
            if ion not in classes:
                classes[ion] = classify(Chem.MolFromSmiles(ion))
            groups[classes[ion]].append(kelvin)
    report("By kind of cation", cation_groups)
    report("By kind of anion", anion_groups)

    # Liquids far from known IL chemistry.
    far = [name for name in by_cation if name.startswith("not known") and name.endswith(("0.0-0.3", "0.3-0.5"))]
    far_liquids = sum(k < LIQUID_BELOW_K for name in far for k in by_cation[name])
    print(f"\nMeasured liquids whose cation is not known and has no known IL cation at 0.5 or above: {far_liquids:,}")


if __name__ == "__main__":
    main()
