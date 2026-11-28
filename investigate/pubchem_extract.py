"""What would our own extraction from PubChem give that the ILGen pool does not?

Question: the pretraining pool (data/processed/pubchem_ions/) is the ILGen
authors' extraction of PubChem: single ions only, nine elements, at most 38
heavy atoms. If we read PubChem ourselves, how much more is there?

  1. Single ions. How many compounds are one species with net charge +1 or
     -1, with no filter on element or size? How many cations carry a permanent
     charge, and how many anions are borates?
  2. Salts as pairs. How many compounds are exactly one +1 ion and one -1 ion
     (neutral extras such as water allowed)? How many have an organic cation
     with a permanent charge, and which anions come with them?
  3. Real ILs. How many of the real ILs, and of their ions, are in PubChem?
  4. 3D. For a sample of the ions, does PubChem offer a computed 3D conformer?

Reads PubChem's CID-SMILES.gz: every compound as "CID<tab>SMILES", 1.5 GB.
It is downloaded once to data/investigate/pubchem_extract/.

Usage:
    python investigate/pubchem_extract.py    # about 10 minutes after the download

Prints the counts and writes them to
data/investigate/pubchem_extract/summary.json. Also writes one row per
distinct ion and per distinct salt (cations.csv.gz, anions.csv.gz,
pairs.csv.gz in the same folder), which pubchem_ion_rules.py reads.
"""

import csv
import gzip
import json
import multiprocessing
import os
import random
import subprocess
import time
import urllib.parse
import urllib.request
from collections import Counter

from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

from optimil2.data.processing.il_molecules import load_molecules
from optimil2.data.processing.ions import OTHER, PROTONATED, anion_class, cation_class, text_charge
from optimil2.data.processing.molgraph import read_mol
from optimil2.data.raw.download import download_file
from optimil2.paths import DATA

CACHE = DATA / "investigate" / "pubchem_extract"
URL = "https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/CID-SMILES.gz"
PUG = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/property/ConformerCount3D/JSON"

ILGEN_ELEMENTS = {"C", "N", "O", "S", "P", "F", "Cl", "Br", "I"}  # all the ILGen pool contains
ILGEN_MAX_HEAVY = 38
ILGEN_MAX_ROTATABLE = 17
CHUNK = 5_000
SAMPLE_3D = 400


# ---------- pass 1: read every compound as text ----------

def scan(path) -> dict:
    """Collect single ions and 1:1 salts from the whole file, without RDKit."""
    single = {+1: {}, -1: {}}  # SMILES -> CID of single-species ions
    pair_cations: dict[bytes, int] = {}
    pair_anions: dict[bytes, int] = {}
    pairs: set[tuple[int, int]] = set()
    anions_of_inorganic: set[bytes] = set()  # anions whose partner has no carbon (Na+, K+...)
    counts = Counter()

    reader = subprocess.Popen(["gzip", "-dc", str(path)], stdout=subprocess.PIPE, bufsize=1 << 24)
    for line in reader.stdout:
        counts["compounds"] += 1
        if b"+" not in line and b"-" not in line:
            continue
        cid, _, smiles = line.rstrip(b"\n").partition(b"\t")
        fragments = smiles.split(b".")
        if len(fragments) == 1:
            charge = text_charge(smiles)
            if charge in single:
                single[charge].setdefault(smiles, int(cid))
            elif charge:
                counts["single species, other net charge"] += 1
            continue
        charges = [text_charge(fragment) for fragment in fragments]
        charged = [(f, q) for f, q in zip(fragments, charges) if q]
        if not charged:
            continue
        counts["compounds with several species, some charged"] += 1
        if sorted(q for _, q in charged) != [-1, 1]:
            counts["  other ratios or charges (2:1, 2+ ions...)"] += 1
            continue
        counts["  one +1 ion and one -1 ion"] += 1
        if len(fragments) > 2:
            counts["    of which with neutral extras (water, solvent)"] += 1
        cation = next(f for f, q in charged if q > 0)
        anion = next(f for f, q in charged if q < 0)
        if b"C" not in cation and b"c" not in cation:
            counts["    of which cation has no carbon (Na+, K+, NH4+...)"] += 1
            anions_of_inorganic.add(anion)
            continue
        pairs.add((pair_cations.setdefault(cation, len(pair_cations)), pair_anions.setdefault(anion, len(pair_anions))))
    reader.wait()
    return {
        "single": single,
        "pair_cations": pair_cations,
        "pair_anions": pair_anions,
        "pairs": pairs,
        "anions_of_inorganic": anions_of_inorganic,
        "counts": counts,
    }


# ---------- pass 2: RDKit on the distinct ions ----------

def describe(task: tuple[list[bytes], int]) -> list[tuple | None]:
    """(canonical SMILES, class, has carbon, heavy atoms, rotatable bonds, elements outside the ILGen nine) per ion."""
    smiles_list, sign = task
    RDLogger.DisableLog("rdApp.*")
    classify = cation_class if sign > 0 else anion_class
    out = []
    for smiles in smiles_list:
        mol = read_mol(smiles.decode())
        if mol is None or Chem.GetFormalCharge(mol) != sign:
            out.append(None)
            continue
        elements = {atom.GetSymbol() for atom in mol.GetAtoms()}
        out.append(
            (
                Chem.MolToSmiles(mol),
                classify(mol),
                "C" in elements,
                mol.GetNumHeavyAtoms(),
                rdMolDescriptors.CalcNumRotatableBonds(mol),
                tuple(sorted(elements - ILGEN_ELEMENTS)),
            )
        )
    return out


def describe_all(smiles: list[bytes], sign: int, workers) -> dict[bytes, tuple]:
    tasks = [(smiles[i : i + CHUNK], sign) for i in range(0, len(smiles), CHUNK)]
    result = {}
    for (chunk, _), rows in zip(tasks, workers.imap(describe, tasks)):
        for text, row in zip(chunk, rows):
            if row is not None:
                result[text] = row
    return result


def is_permanent(row: tuple) -> bool:
    return row[2] and row[1] not in (PROTONATED, OTHER)


def profile(rows: list[tuple], label: str) -> dict:
    """Counts for a set of distinct ions."""
    classes = Counter(row[1] for row in rows)
    outside = Counter(element for row in rows for element in row[5])
    result = {
        "count": len(rows),
        "with_carbon": sum(row[2] for row in rows),
        "classes": dict(classes.most_common()),
        "with_element_outside_ilgen_nine": sum(bool(row[5]) for row in rows),
        "outside_elements": dict(outside.most_common(12)),
        f"over_{ILGEN_MAX_HEAVY}_heavy_atoms": sum(row[3] > ILGEN_MAX_HEAVY for row in rows),
        f"over_{ILGEN_MAX_ROTATABLE}_rotatable_bonds": sum(row[4] > ILGEN_MAX_ROTATABLE for row in rows),
    }
    print(f"\n{label}: {len(rows):,} distinct")
    for name, count in classes.most_common():
        print(f"  {name:45s} {count:>10,}  {100 * count / len(rows):5.1f}%")
    print(
        f"  with an element outside the ILGen nine: {result['with_element_outside_ilgen_nine']:,} "
        f"(most common: {', '.join(f'{e} {n:,}' for e, n in outside.most_common(6))})"
    )
    print(
        f"  over {ILGEN_MAX_HEAVY} heavy atoms: {result[f'over_{ILGEN_MAX_HEAVY}_heavy_atoms']:,}; "
        f"over {ILGEN_MAX_ROTATABLE} rotatable bonds: {result[f'over_{ILGEN_MAX_ROTATABLE}_rotatable_bonds']:,}"
    )
    return result


# ---------- tables for later probes ----------

def write_ions(path, rows: dict[str, tuple], occurs: dict[str, set[str]]) -> None:
    """One row per distinct ion: what `describe` found, and one 0/1 column per place it occurs in PubChem."""
    with gzip.open(path, "wt", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["smiles", "kind", "has_carbon", "heavy_atoms", "rotatable_bonds", "elements_outside_ilgen_nine", *occurs])
        for smiles, row in rows.items():
            writer.writerow([smiles, row[1], int(row[2]), row[3], row[4], " ".join(row[5]), *(int(smiles in where) for where in occurs.values())])


def write_pairs(path, pairs: set[tuple[str, str]]) -> None:
    with gzip.open(path, "wt", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["cation", "anion"])
        writer.writerows(sorted(pairs))


# ---------- 3D conformers on offer ----------

def conformer_counts(cids: list[int]) -> dict[int, int]:
    """Number of computed 3D conformers PubChem holds for each CID (0 if none)."""
    counts = {}
    for start in range(0, len(cids), 100):
        batch = cids[start : start + 100]
        data = urllib.parse.urlencode({"cid": ",".join(map(str, batch))}).encode()
        with urllib.request.urlopen(urllib.request.Request(PUG, data=data), timeout=60) as response:
            rows = json.load(response)["PropertyTable"]["Properties"]
        for row in rows:
            counts[row["CID"]] = row.get("ConformerCount3D", 0)
        time.sleep(0.3)
    return counts


def sample_3d(label: str, candidates: list[tuple[int, tuple]]) -> dict:
    """Share of a random sample of ions for which PubChem offers a 3D conformer."""
    random.Random(0).shuffle(candidates)
    sample = candidates[:SAMPLE_3D]
    counts = conformer_counts([cid for cid, _ in sample])
    with_3d = sum(counts.get(cid, 0) > 0 for cid, _ in sample)
    print(f"  {label}: {with_3d} of {len(sample)} sampled have a PubChem 3D conformer ({100 * with_3d / len(sample):.0f}%)")
    return {"sampled": len(sample), "with_3d_conformer": with_3d}


def main() -> None:
    RDLogger.DisableLog("rdApp.*")
    path = CACHE / "CID-SMILES.gz"
    download_file(URL, path)

    started = time.time()
    found = scan(path)
    counts = found["counts"]
    print(f"Read {counts['compounds']:,} compounds in {time.time() - started:.0f} s")
    for name, count in counts.items():
        print(f"  {name:55s} {count:>12,}")
    print(f"  {'single species with net charge +1':55s} {len(found['single'][+1]):>12,}")
    print(f"  {'single species with net charge -1':55s} {len(found['single'][-1]):>12,}")

    with multiprocessing.Pool(max(1, (os.cpu_count() or 2) - 2)) as workers:
        cation_text = list(set(found["single"][+1]) | set(found["pair_cations"]))
        anion_text = list(set(found["single"][-1]) | set(found["pair_anions"]) | found["anions_of_inorganic"])
        cations = describe_all(cation_text, +1, workers)
        anions = describe_all(anion_text, -1, workers)
    print(f"Described {len(cations):,} cation and {len(anions):,} anion SMILES in {time.time() - started:.0f} s in total")

    summary: dict = {"pubchem_compounds": counts["compounds"], "scan": dict(counts)}

    # 1. Single ions.
    single_cations = {cations[s][0]: cations[s] for s in found["single"][+1] if s in cations}
    single_anions = {anions[s][0]: anions[s] for s in found["single"][-1] if s in anions}
    summary["single_cations"] = profile(list(single_cations.values()), "Single-species +1 cations")
    summary["single_anions"] = profile(list(single_anions.values()), "Single-species -1 anions")
    permanent_single = sum(is_permanent(row) for row in single_cations.values())
    print(f"\nSingle cations with carbon and a permanent charge: {permanent_single:,}")
    summary["single_cations"]["permanent_with_carbon"] = permanent_single

    # 2. Salts as 1:1 pairs with a carbon-containing cation.
    cation_by_id = {i: cations.get(s) for s, i in found["pair_cations"].items()}
    anion_by_id = {i: anions.get(s) for s, i in found["pair_anions"].items()}
    pairs = set()
    for cation_id, anion_id in found["pairs"]:
        cation, anion = cation_by_id[cation_id], anion_by_id[anion_id]
        if cation is not None and anion is not None and cation[2]:
            pairs.add((cation[0], anion[0]))
    canonical_cations = {row[0]: row for row in cations.values()}
    canonical_anions = {row[0]: row for row in anions.values()}
    permanent_pairs = {(c, a) for c, a in pairs if is_permanent(canonical_cations[c])}
    organic_both = sum(canonical_anions[a][2] for _, a in permanent_pairs)
    top_anions = Counter(a for _, a in permanent_pairs).most_common(15)
    print(f"\nDistinct 1:1 salts with a carbon-containing cation: {len(pairs):,}")
    print(f"  cation has a permanent charge: {len(permanent_pairs):,}")
    print(f"    distinct cations in them: {len({c for c, _ in permanent_pairs}):,}; distinct anions: {len({a for _, a in permanent_pairs}):,}")
    print(f"    anion also contains carbon: {organic_both:,}")
    print("    most common anions:")
    for anion, count in top_anions:
        print(f"      {anion:45s} {count:>9,}")
    summary["pairs"] = {
        "distinct_with_carbon_cation": len(pairs),
        "cation_classes": dict(Counter(canonical_cations[c][1] for c, _ in pairs).most_common()),
        "permanent_cation": len(permanent_pairs),
        "permanent_distinct_cations": len({c for c, _ in permanent_pairs}),
        "permanent_distinct_anions": len({a for _, a in permanent_pairs}),
        "permanent_anion_with_carbon": organic_both,
        "permanent_top_anions": top_anions,
    }

    # Every permanent-charge organic cation PubChem knows, alone or in a salt.
    all_permanent = {c for c, row in canonical_cations.items() if is_permanent(row)}
    borates = sum(row[1] == "borate" for row in canonical_anions.values())
    print(f"\nDistinct permanent-charge organic cations anywhere in PubChem: {len(all_permanent):,}")
    print(f"Distinct -1 anions anywhere in PubChem: {len(canonical_anions):,}, of which borates: {borates:,}")
    summary["all_permanent_cations"] = len(all_permanent)
    summary["all_anions"] = {"count": len(canonical_anions), "borates": borates}

    # Tables: every distinct ion, and every distinct salt with a carbon-containing cation.
    inorganic_partner = {anions[s][0] for s in found["anions_of_inorganic"] if s in anions}
    write_ions(
        CACHE / "cations.csv.gz",
        canonical_cations,
        {"alone": set(single_cations), "in_salt": {c for c, _ in pairs}},
    )
    write_ions(
        CACHE / "anions.csv.gz",
        canonical_anions,
        {
            "alone": set(single_anions),
            "with_organic_cation": {a for _, a in pairs},
            "with_permanent_cation": {a for _, a in permanent_pairs},
            "with_inorganic_cation": inorganic_partner,
        },
    )
    write_pairs(CACHE / "pairs.csv.gz", pairs)

    # 3. The real ILs.
    ils = load_molecules().ils()
    real_pairs = {(il.cation, il.anion) for il in ils}
    real_cations = {il.cation for il in ils}
    real_anions = {il.anion for il in ils}
    pairs_found = len(real_pairs & pairs)
    cations_found = len(real_cations & set(canonical_cations))
    anions_found = len(real_anions & set(canonical_anions))
    known_anion_pairs = {(c, a) for c, a in permanent_pairs if a in real_anions}
    new_cation_pairs = {(c, a) for c, a in known_anion_pairs if c not in real_cations}
    print(f"\nReal ILs in PubChem as a salt: {pairs_found:,} of {len(real_pairs):,} ({100 * pairs_found / len(real_pairs):.1f}%)")
    print(f"Real IL cations in PubChem: {cations_found:,} of {len(real_cations):,} ({100 * cations_found / len(real_cations):.1f}%)")
    print(f"Real IL anions in PubChem: {anions_found:,} of {len(real_anions):,} ({100 * anions_found / len(real_anions):.1f}%)")
    print(f"PubChem salts of a permanent cation with a real IL anion: {len(known_anion_pairs):,}")
    print(f"  of which the cation is not among the real IL cations: {len(new_cation_pairs):,} ({len({c for c, _ in new_cation_pairs}):,} distinct cations)")
    summary["real_ils"] = {
        "pairs": len(real_pairs),
        "pairs_in_pubchem": pairs_found,
        "cations": len(real_cations),
        "cations_in_pubchem": cations_found,
        "anions": len(real_anions),
        "anions_in_pubchem": anions_found,
        "pubchem_pairs_permanent_cation_with_real_il_anion": len(known_anion_pairs),
        "of_which_cation_not_in_real_ils": len(new_cation_pairs),
        "distinct_new_cations": len({c for c, _ in new_cation_pairs}),
    }

    # 4. 3D conformers PubChem already offers, on a sample of single ions.
    print("\nPubChem 3D conformers (computed with a force field), sampled:")
    cation_cids = [(cid, cations[s]) for s, cid in found["single"][+1].items() if s in cations and is_permanent(cations[s])]
    anion_cids = [(cid, anions[s]) for s, cid in found["single"][-1].items() if s in anions and anions[s][2]]
    summary["pubchem_3d"] = {
        "permanent_cations": sample_3d("permanent-charge cations", cation_cids),
        "organic_anions": sample_3d("carbon-containing anions", anion_cids),
    }

    (CACHE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved to {CACHE / 'summary.json'}")


if __name__ == "__main__":
    main()
