"""Turn the ILGen collection into the same pairs.csv the NIST and CEMP catalogue produces.

Reads data/raw/ILGen/ (optimil2.data.raw.ilgen) and writes data/process/ILGen/:

    pairs.csv      one row per distinct accepted pair, with the columns of
                   process/IL/pairs.csv: smiles, cation, anion, component_ids,
                   normal_melting_K
    rejected.csv   one row per source row that was not accepted, with the reason
    summary.json   counts

The structure rules are the ones the experimental catalogue applies
(process/structures.py): exactly one +1 cation that contains carbon, one -1
anion, and no radicals. What ILGen cannot offer is the rest of that check.
Its rows are bare SMILES, with no name or formula to test a structure
against, so every accepted pair rests on the ILGen authors' drawing alone.

`component_ids` holds the 1-based row numbers in collected_ils.csv, the only
identifier the source has. Melting points come from ILGen's two melting-point
files, matched on the same canonical pair.
"""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from rdkit import Chem, rdBase

from optimil2.data.publish import published_directory
from optimil2.data.raw import ilgen
from optimil2.paths import PROCESS_ILGEN, RAW_ILGEN


def ion_pair(smiles: str) -> tuple[tuple[str, str] | None, str]:
    """((cation, anion), "") as canonical SMILES for an acceptable salt, else (None, reason)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, "unparsable"
    if any(atom.GetNumRadicalElectrons() for atom in mol.GetAtoms()):
        return None, "radical"
    ions = sorted(Chem.GetMolFrags(mol, asMols=True), key=Chem.GetFormalCharge, reverse=True)
    if [Chem.GetFormalCharge(ion) for ion in ions] != [1, -1]:
        return None, "not_one_cation_one_anion"
    if not any(atom.GetAtomicNum() == 6 for atom in ions[0].GetAtoms()):
        return None, "cation_without_carbon"
    return (Chem.MolToSmiles(ions[0]), Chem.MolToSmiles(ions[1])), ""


def read_melting(path: Path, column: str) -> dict[tuple[str, str], set[float]]:
    """Melting points in K by canonical pair. Rows that are not an acceptable salt are skipped."""
    melting = defaultdict(set)
    with path.open(newline="") as file:
        for row in csv.DictReader(file):
            pair, _ = ion_pair(row["smiles"])
            try:
                kelvin = float(row[column])
            except (TypeError, ValueError):
                continue
            if pair and kelvin > 0:
                melting[pair].add(kelvin)
    return melting


def process_ilgen(raw: Path = RAW_ILGEN, out: Path = PROCESS_ILGEN, melting_below_k: float | None = None) -> Path:
    """Write pairs.csv, rejected.csv and summary.json into out and return it."""
    if not (raw / ilgen.COLLECTED).is_file():
        raise FileNotFoundError(f"Run get_ils.py --source ilgen to populate {raw}")
    with rdBase.BlockLogs():
        pairs, rejected = defaultdict(list), []
        with (raw / ilgen.COLLECTED).open(newline="") as file:
            for number, row in enumerate(csv.DictReader(file), 1):
                pair, reason = ion_pair(row["smiles"])
                if pair:
                    pairs[pair].append(number)
                else:
                    rejected.append((number, row["smiles"], reason))
        melting = defaultdict(set)
        for name, column in ((ilgen.IL_MELTING, "Melting point (K)"), (ilgen.SALT_MELTING, "mpK")):
            for pair, values in read_melting(raw / name, column).items():
                if pair in pairs:
                    melting[pair] |= values

    def write_pairs(path, selected):
        with path.open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["smiles", "cation", "anion", "component_ids", "normal_melting_K"])
            for pair in selected:
                writer.writerow([".".join(pair), *pair, json.dumps(pairs[pair]), json.dumps(sorted(melting[pair]))])

    with published_directory(out) as stage:
        write_pairs(stage / "pairs.csv", sorted(pairs))
        if melting_below_k is not None:
            write_pairs(stage / f"melting_below_{melting_below_k:g}K.csv",
                        [pair for pair in sorted(pairs) if any(k < melting_below_k for k in melting[pair])])
        with (stage / "rejected.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["source_row", "smiles", "reason"])
            writer.writerows(rejected)
        summary = dict(
            source_rows=sum(map(len, pairs.values())) + len(rejected),
            rejected=dict(Counter(reason for *_, reason in rejected).most_common()),
            unique_pairs=len(pairs),
            cations=len({cation for cation, _ in pairs}),
            anions=len({anion for _, anion in pairs}),
            pairs_with_normal_melting=sum(bool(melting[pair]) for pair in pairs),
        )
        (stage / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return out
