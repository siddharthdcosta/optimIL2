"""What do the molecular graphs look like, as graphs?

Question: which structural facts about our ions should the choice of model
architecture rest on? For the real IL cations, the real IL anions, and a
random sample of the PubChem cations and anions proposed for pretraining:

  1. Size: heavy atoms, and all atoms once hydrogens are counted (a 3D model
     places hydrogens too, and attention over all atom pairs costs atoms²).
  2. Sparsity: bonds per atom, largest number of neighbours.
  3. Reach: the diameter, the largest number of bonds between two atoms. A
     message-passing network needs that many layers for the two ends of an
     ion to exchange information.
  4. Cycles: how many ions have no ring at all, how many rings the others
     have, and how many have fused rings.
  5. Symmetry: how many heavy atoms have a twin, an atom the graph cannot
     tell apart from them (the four F of BF4-, the two O of a carboxylate).
     A network that treats atoms alike gives twins identical outputs.
  6. Where the charge sits: for how many ions is the formal charge drawn on
     one atom when the same ion can be drawn with it on another? Counted two
     ways: a twin of the charged atom exists once charges and bond orders are
     ignored, or RDKit lists resonance forms with the charge elsewhere. Both
     undercount: neither sees the charge of NTf2- spreading onto its oxygens.

"Graph" is the heavy-atom graph: atoms are nodes, bonds are edges, hydrogens
are left out, as in molgraph.py. The PubChem ions are those that pass the
rules proposed in docs/ideas.md (the limits below repeat that proposal).

Reads the ion tables written by pubchem_extract.py.

Usage:
    python investigate/pubchem_extract.py    # once, about 10 minutes
    python investigate/graph_statistics.py   # about a minute

Prints the table and writes it to
data/investigate/graph_statistics/summary.json.
"""

import csv
import gzip
import json
import random
import statistics
from collections import Counter

from rdkit import Chem, RDLogger

from optimil2.data.processing.il_molecules import load_molecules
from optimil2.data.processing.ions import OTHER, PROTONATED
from optimil2.paths import DATA

TABLES = DATA / "investigate" / "pubchem_extract"
CACHE = DATA / "investigate" / "graph_statistics"
SAMPLE = 20_000
RESONANCE_SAMPLE = 3_000  # listing resonance forms is slow
MAX_RESONANCE_FORMS = 50

# The pretraining proposal in docs/ideas.md.
EXTRA_ELEMENTS = {"B", "Al"}
CATION_HEAVY, PROTONATED_HEAVY, ANION_HEAVY = 38, 20, 34


# ---------- the ions ----------

def passes(row: dict, sign: int) -> bool:
    if not set(row["elements_outside_ilgen_nine"].split()) <= EXTRA_ELEMENTS:
        return False
    heavy = int(row["heavy_atoms"])
    if sign < 0:
        return heavy <= ANION_HEAVY
    if row["has_carbon"] != "1" or row["kind"] == OTHER:
        return False
    return heavy <= (PROTONATED_HEAVY if row["kind"] == PROTONATED else CATION_HEAVY)


def pubchem_sample(name: str, sign: int) -> list[str]:
    with gzip.open(TABLES / name, "rt", newline="") as file:
        smiles = [row["smiles"] for row in csv.DictReader(file) if passes(row, sign)]
    return random.Random(0).sample(smiles, SAMPLE)


# ---------- one ion ----------

def twins(mol: Chem.Mol) -> list[int]:
    """Symmetry class of every atom: atoms with the same number cannot be told apart in the graph."""
    return list(Chem.CanonicalRankAtoms(mol, breakTies=False))


def skeleton(mol: Chem.Mol) -> Chem.Mol:
    """The same atoms and bonds with charges, bond orders and aromaticity removed."""
    flat = Chem.RWMol(mol)
    for atom in flat.GetAtoms():
        atom.SetFormalCharge(0)
        atom.SetIsAromatic(False)
        atom.SetNoImplicit(True)
        atom.SetNumExplicitHs(0)
    for bond in flat.GetBonds():
        bond.SetBondType(Chem.BondType.SINGLE)
        bond.SetIsAromatic(False)
    return flat.GetMol()


def charge_has_twin(mol: Chem.Mol) -> bool:
    """True if a charged atom has a twin of the same element with a different charge, once charges and bond orders are ignored."""
    flat = skeleton(mol)
    flat.UpdatePropertyCache(strict=False)
    classes = twins(flat)
    charges = [atom.GetFormalCharge() for atom in mol.GetAtoms()]
    by_class: dict[int, set[int]] = {}
    for index, name in enumerate(classes):
        by_class.setdefault(name, set()).add(charges[index])
    return any(charges[i] != 0 and len(by_class[classes[i]]) > 1 for i in range(len(charges)))


def charge_moves_in_resonance(mol: Chem.Mol) -> bool:
    """True if RDKit lists resonance forms that put the formal charges on different atoms."""
    forms = Chem.ResonanceMolSupplier(mol, 0, MAX_RESONANCE_FORMS)
    places = set()
    for form in forms:
        if form is not None:
            places.add(tuple(atom.GetFormalCharge() for atom in form.GetAtoms()))
    return len(places) > 1


def describe(smiles: str) -> dict:
    mol = Chem.MolFromSmiles(smiles)
    heavy = mol.GetNumAtoms()
    rings = mol.GetRingInfo()
    classes = Counter(twins(mol))
    degrees = [atom.GetDegree() for atom in mol.GetAtoms()]
    distances = Chem.GetDistanceMatrix(mol)
    return {
        "heavy_atoms": heavy,
        "all_atoms": Chem.AddHs(mol).GetNumAtoms(),
        "bonds": mol.GetNumBonds(),
        "mean_neighbours": 2 * mol.GetNumBonds() / heavy,
        "most_neighbours": max(degrees),
        "diameter": int(distances.max()) if heavy > 1 else 0,
        "rings": rings.NumRings(),
        "fused": any(rings.NumAtomRings(i) > 1 for i in range(heavy)),
        "atoms_in_rings": sum(rings.NumAtomRings(i) > 0 for i in range(heavy)) / heavy,
        "atoms_with_twin": sum(n for n in classes.values() if n > 1) / heavy,
        "charge_has_twin": charge_has_twin(mol),
    }


# ---------- the table ----------

def percentile(values: list, share: float):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(share * len(ordered)))]


def spread(rows: list[dict], column: str) -> str:
    values = [row[column] for row in rows]
    return f"{statistics.median(values):g} / {percentile(values, 0.9):g} / {percentile(values, 0.99):g} / {max(values):g}"


def share(rows: list[dict], test) -> str:
    return f"{100 * sum(test(row) for row in rows) / len(rows):.0f}%"


def mean(rows: list[dict], column: str) -> str:
    return f"{statistics.mean(row[column] for row in rows):.2f}"


def main() -> None:
    RDLogger.DisableLog("rdApp.*")
    CACHE.mkdir(parents=True, exist_ok=True)
    ils = load_molecules().ils()
    sets = {
        "real IL cations": sorted({il.cation for il in ils}),
        "real IL anions": sorted({il.anion for il in ils}),
        "PubChem cations": pubchem_sample("cations.csv.gz", +1),
        "PubChem anions": pubchem_sample("anions.csv.gz", -1),
    }
    lines = (
        ("ions measured", lambda rows, smiles: f"{len(rows):,}"),
        ("heavy atoms (median / 90% / 99% / largest)", lambda rows, smiles: spread(rows, "heavy_atoms")),
        ("all atoms, hydrogens included", lambda rows, smiles: spread(rows, "all_atoms")),
        ("bonds", lambda rows, smiles: spread(rows, "bonds")),
        ("neighbours per atom, mean", lambda rows, smiles: mean(rows, "mean_neighbours")),
        ("ions with an atom of 4 or more neighbours", lambda rows, smiles: share(rows, lambda r: r["most_neighbours"] >= 4)),
        ("diameter in bonds", lambda rows, smiles: spread(rows, "diameter")),
        ("ions with no ring", lambda rows, smiles: share(rows, lambda r: r["rings"] == 0)),
        ("rings", lambda rows, smiles: spread(rows, "rings")),
        ("ions with fused rings", lambda rows, smiles: share(rows, lambda r: r["fused"])),
        ("share of atoms in a ring, mean", lambda rows, smiles: mean(rows, "atoms_in_rings")),
        ("ions where some atom has a twin", lambda rows, smiles: share(rows, lambda r: r["atoms_with_twin"] > 0)),
        ("share of atoms with a twin, mean", lambda rows, smiles: mean(rows, "atoms_with_twin")),
        ("charged atom has a twin with another charge", lambda rows, smiles: share(rows, lambda r: r["charge_has_twin"])),
    )
    described = {name: [describe(s) for s in smiles] for name, smiles in sets.items()}
    summary = {name: {} for name in sets}
    print(f"{'':46s}" + "".join(f"{name:>24s}" for name in sets))
    for label, cell in lines:
        cells = {name: cell(described[name], sets[name]) for name in sets}
        for name in sets:
            summary[name][label] = cells[name]
        print(f"{label:46s}" + "".join(f"{cells[name]:>24s}" for name in sets))

    # Resonance forms are slow to list, so these two lines use a smaller sample.
    moves, either = "charge moves between resonance forms", "charge can be drawn elsewhere (either test)"
    cells = {moves: {}, either: {}}
    for name, smiles in sets.items():
        picked = random.Random(0).sample(smiles, min(RESONANCE_SAMPLE, len(smiles)))
        mols = [Chem.MolFromSmiles(s) for s in picked]
        moved = [charge_moves_in_resonance(mol) for mol in mols]
        any_test = [m or charge_has_twin(mol) for m, mol in zip(moved, mols)]
        cells[moves][name] = f"{100 * sum(moved) / len(picked):.0f}%"
        cells[either][name] = f"{100 * sum(any_test) / len(picked):.0f}%"
    for label, row in cells.items():
        for name in sets:
            summary[name][label] = row[name]
        print(f"{label:46s}" + "".join(f"{row[name]:>24s}" for name in sets))

    sizes = [il.num_atoms for il in ils]
    with_h = [Chem.AddHs(Chem.MolFromSmiles(il.smiles)).GetNumAtoms() for il in ils]
    summary["real IL pairs"] = {
        "count": len(ils),
        "heavy atoms (median / 99% / largest)": f"{statistics.median(sizes):g} / {percentile(sizes, 0.99)} / {max(sizes)}",
        "all atoms (median / 99% / largest)": f"{statistics.median(with_h):g} / {percentile(with_h, 0.99)} / {max(with_h)}",
    }
    print(f"\nReal IL pairs ({len(ils):,}): a graph of two components with no bond between them")
    for key, value in list(summary["real IL pairs"].items())[1:]:
        print(f"  {key}: {value}")

    (CACHE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved to {CACHE / 'summary.json'}")


if __name__ == "__main__":
    main()
