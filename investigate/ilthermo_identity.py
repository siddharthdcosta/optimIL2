"""Compare CEMP's pure-compound structures with the pinned historical identity table.

Run with the pure XLSX and the historical ZIP as arguments. Counts use release-local
compound IDs once each. Agreement is a consistency check, not independent ground truth.
"""
import argparse
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path
from zipfile import ZipFile

from rdkit import Chem, rdBase

from ilthermo_coverage import csv_rows, formula_ok, key, pair, worksheet


@cache
def ion_inchi(smiles):
    return Chem.MolToInchi(Chem.MolFromSmiles(smiles))


@cache
def resonance_forms(smiles):
    forms = {smiles}
    mol = Chem.MolFromSmiles(smiles)
    for form in Chem.ResonanceMolSupplier(mol, maxStructs=128):
        parsed = Chem.MolFromSmiles(Chem.MolToSmiles(form))
        if parsed is not None:
            forms.add(Chem.MolToSmiles(parsed))
    return forms


def compare_rows(workbook, history):
    with ZipFile(history) as archive:
        old = {r["id"]: r for r in csv_rows(archive, "compounds.csv")}
    by_id = defaultdict(set)
    for r in worksheet(workbook):
        by_id[r["graph_id"]].add((r["Name"], r.get("Formula", ""), r.get("SMILES", "")))

    total = Counter()
    conflicts = []
    for gid, identities in sorted(by_id.items()):
        total["CEMP compound IDs"] += 1
        if len(identities) != 1:
            total["Internally inconsistent CEMP identity"] += 1
            continue
        (name, formula, smi), = identities
        cemp_pair = pair(smi)
        if cemp_pair:
            total["CEMP eligible pair"] += 1
            total["CEMP eligible pair with matching formula"] += int(formula_ok(smi, formula))
            mol = Chem.MolFromSmiles(smi)
            total["CEMP eligible with specified stereo"] += int(
                any(a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED for a in mol.GetAtoms())
                or any(b.GetStereo() not in (Chem.BondStereo.STEREONONE, Chem.BondStereo.STEREOANY)
                       for b in mol.GetBonds()))
            total["CEMP eligible with specified isotopes"] += int(any(a.GetIsotope() for a in mol.GetAtoms()))
        prior = old.get(gid)
        if prior is None or key(prior["name"]) != key(name):
            continue
        total["Same ID and name across exports"] += 1
        old_pair = pair(prior["smiles"])
        if not old_pair or not formula_ok(prior["smiles"], formula):
            continue
        if not cemp_pair:
            total["Historical eligible formula match when CEMP pair ineligible"] += 1
            continue
        if not formula_ok(smi, formula):
            total["Historical formula match when CEMP eligible pair fails formula check"] += 1
            continue
        total["Both eligible, both match reported formula"] += 1
        if old_pair == cemp_pair:
            total["Same model graph"] += 1
            continue
        keys = [tuple(ion_inchi(s) for s in p) for p in (old_pair, cemp_pair)]
        if all(all(k) for k in keys) and keys[0] == keys[1]:
            total["Different graph, same ion standard InChIs"] += 1
            if all(a == b or resonance_forms(a) & resonance_forms(b)
                   for a, b in zip(old_pair, cemp_pair)):
                total["Same ion InChIs and overlapping enumerated resonance forms"] += 1
        else:
            total["Different graph, different or missing ion standard InChIs"] += 1
            conflicts.append((gid, name, cemp_pair, old_pair))
    return total, conflicts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("history", type=Path)
    args = parser.parse_args()
    with rdBase.BlockLogs():
        counts, conflicts = compare_rows(args.workbook, args.history)
    for label, count in sorted(counts.items()):
        print(f"{label}: {count}")
    for record in conflicts[:8]:
        print(record)
