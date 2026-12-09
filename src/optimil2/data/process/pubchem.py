"""Build the inventory of distinct PubChem ions and observed salt pairs."""

import csv
import gzip
import json
import multiprocessing
import os
import subprocess
import time
from collections import Counter
from pathlib import Path

from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

from optimil2.data.ions import OTHER, PROTONATED, anion_class, cation_class, text_charge
from optimil2.data.molgraph import read_mol, skeleton_key
from optimil2.data.publish import published_directory
from optimil2.data.raw.download import sha256_of
from optimil2.data.raw.pubchem import CID_SMILES
from optimil2.paths import PROCESS_PUBCHEM, display

INVENTORY = PROCESS_PUBCHEM / "inventory"

CHUNK = 5_000  # ion SMILES per task handed to a worker process

CATION_COLUMNS = ("alone", "in_salt")
ANION_COLUMNS = ("alone", "with_organic_cation", "with_permanent_cation", "with_inorganic_cation")


def scan(path: Path) -> dict:
    """Collect singly charged species and 1:1 salts from the whole file, without RDKit."""
    single: dict[int, dict[bytes, int]] = {+1: {}, -1: {}}  # SMILES -> an example CID
    pair_cations: dict[bytes, int] = {}  # SMILES -> small integer id
    pair_anions: dict[bytes, int] = {}
    pairs: set[tuple[int, int]] = set()
    inorganic_partner: set[bytes] = set()  # anions whose cation has no carbon
    example_cid: dict[bytes, int] = {}
    counts: Counter = Counter()

    reader = subprocess.Popen(["gzip", "-dc", str(path)], stdout=subprocess.PIPE, bufsize=1 << 24)
    assert reader.stdout is not None
    for line in reader.stdout:
        counts["compounds"] += 1
        if b"+" not in line and b"-" not in line:
            continue
        cid_text, _, smiles = line.rstrip(b"\n").partition(b"\t")
        cid = int(cid_text)
        fragments = smiles.split(b".")
        if len(fragments) == 1:
            charge = text_charge(smiles)
            if charge in single:
                single[charge].setdefault(smiles, cid)
                example_cid.setdefault(smiles, cid)
            elif charge:
                counts["single species, other net charge"] += 1
            continue
        charges = [text_charge(fragment) for fragment in fragments]
        charged = [(f, q) for f, q in zip(fragments, charges) if q]
        if not charged:
            continue
        counts["several species, some charged"] += 1
        if sorted(q for _, q in charged) != [-1, 1]:
            counts["  other ratios or charges (2:1, 2+ ions...)"] += 1
            continue
        counts["  one +1 ion and one -1 ion"] += 1
        if len(fragments) > 2:
            counts["    with neutral extras (water, solvent)"] += 1
        cation = next(f for f, q in charged if q > 0)
        anion = next(f for f, q in charged if q < 0)
        example_cid.setdefault(cation, cid)
        example_cid.setdefault(anion, cid)
        if b"C" not in cation and b"c" not in cation:
            counts["    cation has no carbon (Na+, K+, NH4+...)"] += 1
            inorganic_partner.add(anion)
            continue
        pairs.add(
            (
                pair_cations.setdefault(cation, len(pair_cations)),
                pair_anions.setdefault(anion, len(pair_anions)),
            )
        )
    reader.wait()
    if reader.returncode:
        raise RuntimeError(f"gzip -dc {path} exited with {reader.returncode}")
    return {
        "single": single,
        "pair_cations": pair_cations,
        "pair_anions": pair_anions,
        "pairs": pairs,
        "inorganic_partner": inorganic_partner,
        "example_cid": example_cid,
        "counts": counts,
    }


# ---------- step 2b: RDKit on the distinct ions only ----------

def describe(task: tuple[list[bytes], int]) -> list[tuple | None]:
    """Measure one chunk of ion SMILES. None for anything RDKit rejects or that is not the right charge."""
    smiles_list, sign = task
    RDLogger.DisableLog("rdApp.*")
    classify = cation_class if sign > 0 else anion_class
    out: list[tuple | None] = []
    for smiles in smiles_list:
        mol = read_mol(smiles.decode())
        if mol is None or Chem.GetFormalCharge(mol) != sign:
            out.append(None)
            continue
        elements = sorted({atom.GetSymbol() for atom in mol.GetAtoms()})
        out.append(
            (
                Chem.MolToSmiles(mol),
                classify(mol),
                "C" in elements,
                mol.GetNumHeavyAtoms(),
                rdMolDescriptors.CalcNumRotatableBonds(mol),
                tuple(elements),
                skeleton_key(mol),
            )
        )
    return out


def describe_all(smiles: list[bytes], sign: int, workers) -> dict[bytes, tuple]:
    """Map each source SMILES to its measurements, dropping the ones RDKit rejects."""
    tasks = [(smiles[i : i + CHUNK], sign) for i in range(0, len(smiles), CHUNK)]
    result: dict[bytes, tuple] = {}
    for (chunk, _), rows in zip(tasks, workers.imap(describe, tasks)):
        for text, row in zip(chunk, rows):
            if row is not None:
                result[text] = row
    return result


def is_permanent(row: tuple) -> bool:
    """A cation that carries its charge without a removable proton, and contains carbon."""
    return row[2] and row[1] not in (PROTONATED, OTHER)


# ---------- step 2c: write the tables ----------

def write_ions(path: Path, rows: dict[str, tuple], cids: dict[str, int], occurs: dict[str, set[str]]) -> None:
    """One row per distinct ion: what `describe` measured, plus a 0/1 column per place it occurs."""
    with gzip.open(path, "wt", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["smiles", "cid", "kind", "has_carbon", "heavy_atoms", "rotatable_bonds", "elements", "skeleton", *occurs])
        for smiles, row in sorted(rows.items()):
            writer.writerow(
                [
                    smiles,
                    cids.get(smiles, ""),
                    row[1],
                    int(row[2]),
                    row[3],
                    row[4],
                    " ".join(row[5]),
                    row[6],
                    *(int(smiles in where) for where in occurs.values()),
                ]
            )


def write_pairs(path: Path, pairs: set[tuple[str, str]]) -> None:
    with gzip.open(path, "wt", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["cation", "anion"])
        writer.writerows(sorted(pairs))


SCHEMA = 3  # raise when the stored ion SMILES change, so that a cached inventory is rebuilt


def build_inventory(source: Path = CID_SMILES, out: Path = INVENTORY, processes: int | None = None) -> Path:
    """Scan PubChem and write cations.csv.gz, anions.csv.gz, pairs.csv.gz and summary.json."""
    if not source.exists():
        raise FileNotFoundError(f"{source} not found. Run scripts/data/get_ions.py to download it first.")
    fingerprint = sha256_of(source)
    expected = ["cations.csv.gz", "anions.csv.gz", "pairs.csv.gz", "summary.json"]
    if all((out / name).is_file() for name in expected):
        previous = json.loads((out / "summary.json").read_text())
        if previous.get("source_sha256") == fingerprint and previous.get("schema") == SCHEMA:
            return out
    with published_directory(out) as stage:
        write_inventory(source, stage, processes, fingerprint)
    return out


def write_inventory(source, out, processes, fingerprint):
    started = time.time()
    print(f"[inventory] scanning {display(source)} as text")
    found = scan(source)
    counts = found["counts"]
    print(f"[inventory] {counts['compounds']:,} compounds read in {time.time() - started:.0f} s")
    for name, count in counts.most_common():
        if name != "compounds":
            print(f"  {name:55s} {count:>12,}")

    processes = processes or int(os.environ.get("SLURM_CPUS_PER_TASK") or max(1, (os.cpu_count() or 2) - 1))
    print(f"[inventory] measuring the distinct ions with RDKit on {processes} processes")
    started = time.time()
    with multiprocessing.Pool(processes) as workers:
        cation_text = sorted(set(found["single"][+1]) | set(found["pair_cations"]))
        anion_text = sorted(set(found["single"][-1]) | set(found["pair_anions"]) | found["inorganic_partner"])
        cations = describe_all(cation_text, +1, workers)
        anions = describe_all(anion_text, -1, workers)
    print(
        f"[inventory] {len(cations):,} cation and {len(anions):,} anion SMILES "
        f"measured in {time.time() - started:.0f} s"
    )

    # Collapse to canonical SMILES: two source strings can be the same ion.
    canonical_cations = {row[0]: row for row in cations.values()}
    canonical_anions = {row[0]: row for row in anions.values()}
    cid_by_ion: dict[str, int] = {}
    for text, row in list(cations.items()) + list(anions.items()):
        cid = found["example_cid"].get(text)
        if cid is not None:
            cid_by_ion.setdefault(row[0], cid)

    # Salts, as canonical cation-anion pairs. Only carbon-containing cations are recorded.
    cation_by_id = {i: cations.get(s) for s, i in found["pair_cations"].items()}
    anion_by_id = {i: anions.get(s) for s, i in found["pair_anions"].items()}
    pairs: set[tuple[str, str]] = set()
    for cation_id, anion_id in found["pairs"]:
        cation, anion = cation_by_id[cation_id], anion_by_id[anion_id]
        if cation is not None and anion is not None and cation[2]:
            pairs.add((cation[0], anion[0]))
    permanent_pairs = {(c, a) for c, a in pairs if is_permanent(canonical_cations[c])}

    where_cation = {
        "alone": {cations[s][0] for s in found["single"][+1] if s in cations},
        "in_salt": {c for c, _ in pairs},
    }
    where_anion = {
        "alone": {anions[s][0] for s in found["single"][-1] if s in anions},
        "with_organic_cation": {a for _, a in pairs},
        "with_permanent_cation": {a for _, a in permanent_pairs},
        "with_inorganic_cation": {anions[s][0] for s in found["inorganic_partner"] if s in anions},
    }
    write_ions(out / "cations.csv.gz", canonical_cations, cid_by_ion, where_cation)
    write_ions(out / "anions.csv.gz", canonical_anions, cid_by_ion, where_anion)
    write_pairs(out / "pairs.csv.gz", pairs)

    summary = {
        "source": display(source),
        "source_sha256": fingerprint,
        "schema": SCHEMA,
        "pubchem_compounds": counts["compounds"],
        "scan": dict(counts),
        "distinct_cations": len(canonical_cations),
        "distinct_anions": len(canonical_anions),
        "cations_with_carbon_and_permanent_charge": sum(is_permanent(r) for r in canonical_cations.values()),
        "distinct_salts": len(pairs),
        "distinct_salts_permanent_cation": len(permanent_pairs),
        "cation_kinds": dict(Counter(r[1] for r in canonical_cations.values()).most_common()),
        "anion_kinds": dict(Counter(r[1] for r in canonical_anions.values()).most_common()),
        "occurrence_cations": {name: len(members) for name, members in where_cation.items()},
        "occurrence_anions": {name: len(members) for name, members in where_anion.items()},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(f"[inventory] {len(canonical_cations):,} distinct cations, {len(canonical_anions):,} distinct anions")
    print(f"[inventory] {len(pairs):,} distinct salts, {len(permanent_pairs):,} with a permanent-charge cation")
    print(f"[inventory] saved to {display(out)}")
    return out
