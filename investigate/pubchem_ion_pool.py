"""Is the PubChem ion pool the right pretraining data for IL ions?

Question: the plan is to pretrain on the +1/-1 PubChem ions and fine-tune on
the real ILs. Does that pool actually contain IL chemistry? Measured on
data/processed/pubchem_ions/ against the ions of the cleaned real ILs
(il_molecules.py, the set every model trains on):

  1. Composition. What kind of charge does each ion carry? A cation is
     "protonated" if removing H+ would leave a neutral molecule (a hydrogen on
     the charged atom, or on a nitrogen in resonance with it), otherwise its
     charge is permanent (quaternary ammonium, imidazolium, phosphonium...).
     Anions are grouped by the charged group (carboxylate, sulfonate...).
  2. Precision. For each pool ion, how similar is the nearest real IL ion?
     Says how much of the pool lies near IL chemistry.
  3. Coverage. For each real IL ion, how similar is the nearest pool ion?
     Says whether IL chemistry is in the pool at all. For the held-out
     validation cations this is compared with their nearest training cation:
     where the pool is closer, it knows something about unseen IL cations
     that the training ILs do not.

Similarity is Tanimoto on Morgan fingerprints (radius 2, 2048 bits). As a
rough guide, 0.4 is a loose relative and 0.7 a close analogue.

Usage:
    python scripts/data/ilgen.py           # once, to download
    python scripts/data/filter_charge.py   # once, to build the pool
    python investigate/pubchem_ion_pool.py # about 3 minutes, uses all cores

Prints the tables and writes them to
data/investigate/pubchem_ion_pool/summary.json.
"""

import csv
import json
import multiprocessing
import multiprocessing.pool
import os
from collections import Counter

import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

from optimil2.data.processing.charge import PUBCHEM_IONS_OUT
from optimil2.data.processing.il_molecules import load_molecules
from optimil2.data.processing.molgraph import read_mol
from optimil2.paths import DATA

OUT = DATA / "investigate" / "pubchem_ion_pool"
FP_BITS = 2048
CHUNK = 5_000  # SMILES per worker task
POOL_BLOCK = 40_000  # pool ions per similarity block
THRESHOLDS = (0.4, 0.55, 0.7)

AMIDE = Chem.MolFromSmarts("[CX3](=O)[NX3]")
_generator = None


# ---------- classifying one ion ----------

def charged_centres(mol: Chem.Mol, sign: int) -> list[Chem.Atom]:
    """Atoms that carry the ion's charge.

    An atom whose neighbour has the opposite charge is skipped: that is a
    charge-separated group (nitro, N-oxide), not the ion's charge.
    """
    centres = []
    for atom in mol.GetAtoms():
        if atom.GetFormalCharge() * sign <= 0:
            continue
        if any(neighbour.GetFormalCharge() * sign < 0 for neighbour in atom.GetNeighbors()):
            continue
        centres.append(atom)
    return centres


def _unsaturated(bond: Chem.Bond) -> bool:
    return bond.GetIsAromatic() or bond.GetBondType() == Chem.BondType.DOUBLE


def is_protonated(centre: Chem.Atom) -> bool:
    """True if removing H+ leaves a neutral molecule."""
    if centre.GetTotalNumHs() > 0:
        return True
    # N+=C-NH, as in a protonated amidine, guanidine or imidazole: the
    # hydrogen sits on the other nitrogen of the resonance pair.
    for bond in centre.GetBonds():
        if not _unsaturated(bond):
            continue
        carbon = bond.GetOtherAtom(centre)
        for other in carbon.GetNeighbors():
            if other.GetIdx() != centre.GetIdx() and other.GetSymbol() == "N" and other.GetTotalNumHs() > 0:
                return True
    return False


def cation_class(mol: Chem.Mol) -> str:
    centres = charged_centres(mol, +1)
    if len(centres) != 1:
        return "other"  # no clear centre, or several (zwitterion-like)
    centre = centres[0]
    if is_protonated(centre):
        return "protonated"
    symbol = centre.GetSymbol()
    if symbol == "N":
        if centre.GetIsAromatic():
            return "aromatic N+ (imidazolium, pyridinium...)"
        if any(_unsaturated(bond) for bond in centre.GetBonds()):
            return "iminium-type N+ (C=N+)"
        return "quaternary ammonium"
    if symbol == "P":
        return "phosphonium"
    if symbol == "S":
        return "sulfonium"
    return "other"


def anion_class(mol: Chem.Mol) -> str:
    centres = charged_centres(mol, -1)
    if len(centres) != 1:
        return "other"
    centre = centres[0]
    symbol = centre.GetSymbol()
    neighbours = centre.GetNeighbors()
    if symbol == "B":
        return "borate"
    if symbol == "N":
        if any(n.GetSymbol() == "S" for n in neighbours):
            return "sulfonyl imide or amide (N-)"
        return "other N- (azolide, cyanamide...)"
    if symbol == "O":
        if not neighbours:
            return "other"
        attached = neighbours[0]
        if attached.GetSymbol() == "S":
            return "sulfonate or sulfate"
        if attached.GetSymbol() == "P":
            return "phosphate or phosphonate"
        if attached.GetSymbol() == "C":
            carbonyl = any(
                bond.GetBondType() == Chem.BondType.DOUBLE and bond.GetOtherAtom(attached).GetSymbol() == "O"
                for bond in attached.GetBonds()
            )
            return "carboxylate" if carbonyl else "phenolate, alkoxide or enolate"
        return "other"
    if symbol == "S":
        return "thiolate or other S-"
    if symbol == "C":
        return "carbanion"
    if symbol == "P":
        return "fluorophosphate or other P-"
    if symbol in ("F", "Cl", "Br", "I") and mol.GetNumAtoms() == 1:
        return "halide"
    return "other"


# ---------- fingerprints, in worker processes ----------

def featurize(task: tuple[list[str], int]) -> dict:
    """Class, fingerprint and a few descriptors for each SMILES of one chunk."""
    global _generator
    smiles_list, sign = task
    RDLogger.DisableLog("rdApp.*")
    if _generator is None:
        _generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP_BITS)
    classify = cation_class if sign > 0 else anion_class
    classes, canonical, bits, rings, amides, heavy, rotatable, fluorine = [], [], [], [], [], [], [], []
    for smiles in smiles_list:
        mol = read_mol(smiles)
        if mol is None:
            continue
        classes.append(classify(mol))
        canonical.append(Chem.MolToSmiles(mol))
        bits.append(np.packbits(_generator.GetFingerprintAsNumPy(mol).astype(np.uint8)))
        rings.append(rdMolDescriptors.CalcNumRings(mol))
        amides.append(len(mol.GetSubstructMatches(AMIDE)))
        heavy.append(mol.GetNumHeavyAtoms())
        rotatable.append(rdMolDescriptors.CalcNumRotatableBonds(mol))
        fluorine.append(any(atom.GetSymbol() == "F" for atom in mol.GetAtoms()))
    return {
        "classes": classes,
        "canonical": canonical,
        "bits": np.stack(bits) if bits else np.zeros((0, FP_BITS // 8), np.uint8),
        "rings": rings,
        "amides": amides,
        "heavy": heavy,
        "rotatable": rotatable,
        "fluorine": fluorine,
    }


def featurize_all(smiles: list[str], sign: int, workers: multiprocessing.pool.Pool | None) -> dict:
    tasks = [(smiles[i : i + CHUNK], sign) for i in range(0, len(smiles), CHUNK)]
    parts = workers.imap(featurize, tasks) if workers else map(featurize, tasks)
    merged: dict = {key: [] for key in ("classes", "canonical", "bits", "rings", "amides", "heavy", "rotatable", "fluorine")}
    for part in parts:
        for key, value in part.items():
            if key == "bits":
                merged[key].append(value)
            else:
                merged[key].extend(value)
    merged["bits"] = np.concatenate(merged["bits"])
    for key in ("rings", "amides", "heavy", "rotatable", "fluorine"):
        merged[key] = np.array(merged[key])
    merged["classes"] = np.array(merged["classes"])
    return merged


# ---------- nearest-neighbour similarity ----------

def _dense(bits: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(np.unpackbits(bits, axis=1)).to(device=device, dtype=torch.float32)


def nearest(
    query_bits: np.ndarray, pool_bits: np.ndarray, subsets: dict[str, np.ndarray], device: torch.device
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Highest Tanimoto similarity in both directions.

    Returns (for each named subset of the pool, the best similarity of every
    query to that subset; the best similarity of every pool ion to any query).
    `subsets` maps a name to a boolean mask over the pool.
    """
    queries = _dense(query_bits, device)
    query_counts = queries.sum(1, keepdim=True)
    best_for_query = {name: torch.zeros(len(query_bits), device=device) for name in subsets}
    best_for_pool = np.zeros(len(pool_bits), np.float32)
    for start in range(0, len(pool_bits), POOL_BLOCK):
        block = _dense(pool_bits[start : start + POOL_BLOCK], device)
        shared = queries @ block.T
        similarity = shared / (query_counts + block.sum(1) - shared).clamp(min=1)
        best_for_pool[start : start + POOL_BLOCK] = similarity.max(0).values.cpu().numpy()
        for name, mask in subsets.items():
            columns = torch.from_numpy(mask[start : start + POOL_BLOCK]).to(device)
            if columns.any():
                best = similarity[:, columns].max(1).values
                best_for_query[name] = torch.maximum(best_for_query[name], best)
    return {name: values.cpu().numpy() for name, values in best_for_query.items()}, best_for_pool


# ---------- reporting ----------

def shares_at(values: np.ndarray) -> dict[str, float]:
    return {f">={t}": round(float((values >= t).mean()), 4) for t in THRESHOLDS}


def composition(pool: dict, real: dict, pool_near_real: np.ndarray) -> list[dict]:
    """One row per class: its share of the pool and of the real ions, and how much of it is near IL chemistry."""
    rows = []
    pool_counts = Counter(pool["classes"].tolist())
    real_counts = Counter(real["classes"].tolist())
    for name in sorted(set(pool_counts) | set(real_counts), key=lambda n: -pool_counts.get(n, 0)):
        mask = pool["classes"] == name
        row = {
            "class": name,
            "pool_count": int(mask.sum()),
            "pool_share": round(float(mask.mean()), 4),
            "real_count": real_counts.get(name, 0),
            "real_share": round(real_counts.get(name, 0) / len(real["classes"]), 4),
        }
        if mask.any():
            row["pool_near_real"] = shares_at(pool_near_real[mask])
            row["pool_mean_rings"] = round(float(pool["rings"][mask].mean()), 2)
            row["pool_share_with_amide"] = round(float((pool["amides"][mask] > 0).mean()), 4)
            row["pool_median_heavy_atoms"] = float(np.median(pool["heavy"][mask]))
        rows.append(row)
    return rows


def print_composition(title: str, rows: list[dict]) -> None:
    print(f"\n{title}")
    print(f"{'class':45s} {'pool':>9s} {'pool %':>7s} {'real %':>7s} {'near IL (>=0.4)':>16s} {'rings':>6s} {'amide %':>8s}")
    for row in rows:
        near = row.get("pool_near_real", {}).get(">=0.4")
        print(
            f"{row['class']:45s} {row['pool_count']:9,d} {100 * row['pool_share']:6.1f}% {100 * row['real_share']:6.1f}% "
            f"{'' if near is None else f'{100 * near:15.1f}%':>16s} "
            f"{row.get('pool_mean_rings', float('nan')):6.2f} {100 * row.get('pool_share_with_amide', float('nan')):7.1f}%"
        )


def coverage(name: str, best: dict[str, np.ndarray], exact: np.ndarray) -> dict:
    result = {"count": int(len(exact)), "exact_match_in_pool": round(float(exact.mean()), 4)}
    print(f"\n{name}: {len(exact):,} ions, {100 * exact.mean():.1f}% are in the pool exactly")
    for subset, values in best.items():
        result[subset] = {"median": round(float(np.median(values)), 3), **shares_at(values)}
        shares = "  ".join(f">={t}: {100 * (values >= t).mean():5.1f}%" for t in THRESHOLDS)
        print(f"  nearest in {subset:28s} median {np.median(values):.2f}   {shares}")
    return result


def read_smiles(path) -> list[str]:
    with open(path, newline="") as file:
        return [row["smiles"] for row in csv.DictReader(file)]


def main() -> None:
    RDLogger.DisableLog("rdApp.*")
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    summary: dict = {"fingerprint": f"Morgan radius 2, {FP_BITS} bits", "thresholds": THRESHOLDS}

    molecules = load_molecules()
    train, val = molecules.ils("train"), molecules.ils("val")
    real_smiles = {
        "cations": sorted({il.cation for il in train + val}),
        "anions": sorted({il.anion for il in train + val}),
    }
    train_cations = sorted({il.cation for il in train})
    val_cations = sorted({il.cation for il in val})

    with multiprocessing.Pool(max(1, (os.cpu_count() or 2) - 2)) as workers:
        for kind, sign, filename in (("cations", +1, "pubchem_cations.csv"), ("anions", -1, "pubchem_anions.csv")):
            print(f"\n================ {kind} ================")
            pool = featurize_all(read_smiles(PUBCHEM_IONS_OUT / filename), sign, workers)
            real = featurize_all(real_smiles[kind], sign, None)
            print(f"pool: {len(pool['classes']):,} ions; real IL {kind}: {len(real['classes']):,}")

            # Subsets of the pool that the real ions are compared against.
            subsets = {"whole pool": np.ones(len(pool["classes"]), bool)}
            if kind == "cations":
                protonated = pool["classes"] == "protonated"
                other = pool["classes"] == "other"
                subsets["protonated part"] = protonated
                subsets["permanent-charge part"] = ~protonated & ~other
            best_for_real, pool_near_real = nearest(real["bits"], pool["bits"], subsets, device)

            rows = composition(pool, real, pool_near_real)
            print_composition(f"Composition of the pool, and how much of each class is near a real IL {kind[:-1]}", rows)
            overall = shares_at(pool_near_real)
            print(f"whole pool near a real IL {kind[:-1]}: " + "  ".join(f"{k}: {100 * v:.1f}%" for k, v in overall.items()))

            pool_set = set(pool["canonical"])
            exact = np.array([s in pool_set for s in real["canonical"]])
            result = {
                "pool_count": len(pool["classes"]),
                "composition": rows,
                "pool_near_real": overall,
                "pool_fluorinated": round(float(pool["fluorine"].mean()), 4),
                "real_fluorinated": round(float(real["fluorine"].mean()), 4),
                "real_mean_rings": round(float(real["rings"].mean()), 2),
                "real_share_with_amide": round(float((real["amides"] > 0).mean()), 4),
                "coverage_of_real": coverage(f"Coverage of the real IL {kind}", best_for_real, exact),
            }
            print(
                f"real IL {kind}: mean rings {real['rings'].mean():.2f}, with amide {100 * (real['amides'] > 0).mean():.1f}%, "
                f"fluorinated {100 * real['fluorine'].mean():.1f}% (pool {100 * pool['fluorine'].mean():.1f}%)"
            )

            # Size range: does the pool stop short of the real ions?
            size_range = {}
            for key, label in (("heavy", "heavy atoms"), ("rotatable", "rotatable bonds")):
                pool_max = int(pool[key].max())
                beyond = float((real[key] > pool_max).mean())
                size_range[label] = {
                    "pool_max": pool_max,
                    "pool_median": float(np.median(pool[key])),
                    "real_median": float(np.median(real[key])),
                    "real_max": int(real[key].max()),
                    "real_share_beyond_pool_max": round(beyond, 4),
                }
                print(
                    f"{label}: pool median {np.median(pool[key]):.0f}, max {pool_max}; real median {np.median(real[key]):.0f}, "
                    f"max {real[key].max()}; real ions beyond the pool's max: {100 * beyond:.1f}%"
                )
            result["size_range"] = size_range

            if kind == "cations":
                # Coverage of the real ions by class: which real cations does the pool miss?
                by_class = {}
                print("\nCoverage of real IL cations by their own class (nearest in whole pool):")
                for name, count in Counter(real["classes"].tolist()).most_common():
                    values = best_for_real["whole pool"][real["classes"] == name]
                    by_class[name] = {"count": count, "median": round(float(np.median(values)), 3), **shares_at(values)}
                    print(f"  {name:45s} {count:5d}  median {np.median(values):.2f}  >=0.7: {100 * (values >= 0.7).mean():5.1f}%")
                result["coverage_of_real_by_class"] = by_class

                # Held-out cations: is the pool closer to them than the training cations are?
                index = {s: i for i, s in enumerate(real_smiles["cations"])}
                val_rows = np.array([index[s] for s in val_cations])
                train_rows = np.array([index[s] for s in train_cations])
                to_train, _ = nearest(
                    real["bits"][val_rows], real["bits"][train_rows], {"train": np.ones(len(train_rows), bool)}, device
                )
                to_train = to_train["train"]
                to_pool = best_for_real["whole pool"][val_rows]
                to_permanent = best_for_real["permanent-charge part"][val_rows]
                either = np.maximum(to_train, to_pool)
                held_out = {
                    "count": int(len(val_rows)),
                    "nearest_training_cation": {"median": round(float(np.median(to_train)), 3), **shares_at(to_train)},
                    "nearest_pool_cation": {"median": round(float(np.median(to_pool)), 3), **shares_at(to_pool)},
                    "pool_closer_than_training": round(float((to_pool > to_train).mean()), 4),
                    "training_closer_than_pool": round(float((to_train > to_pool).mean()), 4),
                    "permanent_part_closer_than_training": round(float((to_permanent > to_train).mean()), 4),
                    "exact_match_in_pool": round(float(exact[val_rows].mean()), 4),
                    "exact_match_count": int(exact[val_rows].sum()),
                    "nearest_in_either": {"median": round(float(np.median(either)), 3), **shares_at(either)},
                }
                result["held_out_cations"] = held_out
                print(f"\nHeld-out validation cations ({len(val_rows)}): nearest training cation vs nearest pool cation")
                print(f"  nearest training cation: median {np.median(to_train):.2f}  " + "  ".join(f">={t}: {100 * (to_train >= t).mean():.1f}%" for t in THRESHOLDS))
                print(f"  nearest pool cation:     median {np.median(to_pool):.2f}  " + "  ".join(f">={t}: {100 * (to_pool >= t).mean():.1f}%" for t in THRESHOLDS))
                print(f"  nearest in either:       median {np.median(either):.2f}  " + "  ".join(f">={t}: {100 * (either >= t).mean():.1f}%" for t in THRESHOLDS))
                print(f"  pool closer: {100 * (to_pool > to_train).mean():.1f}%   training closer: {100 * (to_train > to_pool).mean():.1f}%")
                print(f"  in the pool exactly: {int(exact[val_rows].sum())} ({100 * exact[val_rows].mean():.1f}%)")

            summary[kind] = result

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved to {OUT / 'summary.json'}")


if __name__ == "__main__":
    main()
