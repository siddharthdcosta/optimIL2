"""Which PubChem ions should go into pretraining, and how many is that?

Question: The PubChem inventory lists every +1 cation and -1 anion in PubChem.
Which rules should decide what an ion model is pretrained on? Each candidate
rule is judged two ways:

  - how many PubChem ions it removes;
  - how many real IL ions it would remove. A rule that removes real IL ions
    cuts away ionic liquid chemistry, so it is too strict.

  1. Yardstick: how large are real IL ions, and which elements do they hold?
  2. Cations: the rules one after another, with the count left after each.
     What is left is then split into permanent-charge and protonated cations,
     because the two differ: real protic IL cations are small amines, and
     PubChem's protonated cations are mostly drugs.
  3. What the remaining cations look like: kinds of charge, closeness to real
     IL cations, and how many validation cations they contain (a leak).
  4. Anions: candidate sets (every anion, anions seen as the partner of an
     organic cation, anions seen as the partner of a permanent-charge cation,
     every small anion), each with how many real IL anions it contains and
     how close its members are to real IL anions.
  5. Salts whose anion passes and whose cation passes with a permanent charge.

"Real IL ions" are the ions of the cleaned real ILs (il_molecules.py).
Limits on size and elements are read off them, not chosen by hand: a size
limit is the size that 99% of the real IL ions of that kind stay within.

Reads cations.csv.gz, anions.csv.gz and pairs.csv.gz, which
the processor writes to data/process/pubchem/inventory/.

Usage:
    python scripts/data/filter_ions.py --inventory-only     # once, about 10 minutes
    python investigate/pubchem_ion_rules.py   # about half a minute

Prints the counts and writes them to
data/investigate/pubchem_ion_rules/summary.json.
"""

import csv
import gzip
import json
import random
import statistics
from collections import Counter

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

from optimil2.data.build.il_molecules import load_molecules
from optimil2.data.ions import OTHER, PROTONATED, anion_class, cation_class
from optimil2.data.process.pubchem import INVENTORY as TABLES
from optimil2.paths import DATA

CACHE = DATA / "investigate" / "pubchem_ion_rules"
NINE = {"C", "N", "O", "S", "P", "F", "Cl", "Br", "I"}  # the tables list each ion's elements outside these
SIZE_STEPS = (15, 20, 25, 30, 40, 50, 60)
BINS = ((0.7, 1.01), (0.5, 0.7), (0.3, 0.5), (0.0, 0.3))
SAMPLE = 5_000

_generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


# ---------- reading ----------

def read_ions(name: str) -> list[dict]:
    """The rows of one ion table from the PubChem inventory."""
    ions = []
    with gzip.open(TABLES / name, "rt", newline="") as file:
        for row in csv.DictReader(file):
            ion = {
                "smiles": row["smiles"],
                "kind": row["kind"],
                "has_carbon": row["has_carbon"] == "1",
                "heavy_atoms": int(row["heavy_atoms"]),
                "rotatable_bonds": int(row["rotatable_bonds"]),
                "extra": frozenset(row["elements"].split()) - NINE,
            }
            ion.update({key: value == "1" for key, value in row.items() if key in {"alone", "in_salt", "with_organic_cation", "with_permanent_cation", "with_inorganic_cation"}})
            ions.append(ion)
    return ions


def describe(smiles: str, sign: int) -> dict:
    """The same columns as the tables, for a real IL ion."""
    mol = Chem.MolFromSmiles(smiles)
    elements = {atom.GetSymbol() for atom in mol.GetAtoms()}
    return {
        "smiles": smiles,
        "kind": (cation_class if sign > 0 else anion_class)(mol),
        "has_carbon": "C" in elements,
        "heavy_atoms": mol.GetNumHeavyAtoms(),
        "rotatable_bonds": rdMolDescriptors.CalcNumRotatableBonds(mol),
        "extra": frozenset(elements - NINE),
    }


# ---------- 1. yardstick ----------

def percentile(values: list[int], share: float) -> int:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(share * len(ordered)))]


def yardstick(label: str, real: list[dict]) -> dict:
    result = {"count": len(real)}
    print(f"\nReal IL {label}: {len(real):,}")
    for column in ("heavy_atoms", "rotatable_bonds"):
        values = [ion[column] for ion in real]
        result[column] = {
            "median": int(statistics.median(values)),
            "p90": percentile(values, 0.90),
            "p99": percentile(values, 0.99),
            "max": max(values),
        }
        spread = result[column]
        print(f"  {column.replace('_', ' '):16s} median {spread['median']}, 90% at most {spread['p90']}, 99% at most {spread['p99']}, largest {spread['max']}")
    extra = Counter(element for ion in real for element in ion["extra"])
    result["elements_outside_nine"] = dict(extra.most_common())
    print(f"  elements outside C N O S P F Cl Br I: {', '.join(f'{e} in {n}' for e, n in extra.most_common()) or 'none'}")
    return result


# ---------- 2. rules ----------

def funnel(label: str, ions: list[dict], real: list[dict], rules: list[tuple[str, object]]) -> tuple[list[dict], list[dict]]:
    """Apply the rules in order to the PubChem ions and to the real IL ions; print what is left after each."""
    steps = []
    print(f"\n{label}")
    print(f"  {'rule':52s} {'PubChem ions left':>18s} {'removed':>10s} {'real IL ions left':>18s}")
    print(f"  {'(no rule)':52s} {len(ions):>18,} {'':>10s} {len(real):>12,} of {len(real):,}")
    total_real = len(real)
    for name, keep in rules:
        before = len(ions)
        ions = [ion for ion in ions if keep(ion)]
        real = [ion for ion in real if keep(ion)]
        steps.append({"rule": name, "pubchem_left": len(ions), "removed": before - len(ions), "real_left": len(real)})
        print(f"  {name:52s} {len(ions):>18,} {before - len(ions):>10,} {len(real):>12,} of {total_real:,}")
    return ions, steps


def by_size(ions: list[dict], real: list[dict]) -> dict:
    """How the count depends on the size limit."""
    result = {}
    print("Under other size limits:")
    for limit in SIZE_STEPS:
        kept = sum(ion["heavy_atoms"] <= limit for ion in ions)
        real_kept = sum(ion["heavy_atoms"] <= limit for ion in real)
        result[limit] = {"pubchem": kept, "real": real_kept}
        print(f"  at most {limit} heavy atoms: {kept:>9,} in PubChem, {100 * real_kept / len(real):5.1f}% of the real IL ions of this kind")
    return result


# ---------- 3. what is left ----------

def kinds(label: str, ions: list[dict], real: list[dict]) -> dict:
    counts, real_counts = Counter(ion["kind"] for ion in ions), Counter(ion["kind"] for ion in real)
    print(f"\n{label}")
    print(f"  {'':45s} {'PubChem':>10s} {'share':>7s} {'real IL share':>14s}")
    for name, count in counts.most_common():
        print(f"  {name:45s} {count:>10,} {100 * count / len(ions):6.1f}% {100 * real_counts[name] / len(real):13.1f}%")
    return {"pubchem": dict(counts.most_common()), "real": dict(real_counts.most_common())}


def closeness(ions: list[dict], known: set[str], what: str = "cation") -> dict:
    """Similarity of a random sample to the nearest known IL ion of the same sign."""
    known_fps = [_generator.GetFingerprint(Chem.MolFromSmiles(s)) for s in sorted(known)]
    sample = random.Random(0).sample(ions, min(SAMPLE, len(ions)))
    groups = Counter()
    for ion in sample:
        if ion["smiles"] in known:
            groups[f"is a known IL {what}"] += 1
            continue
        fp = _generator.GetFingerprint(Chem.MolFromSmiles(ion["smiles"]))
        nearest = max(DataStructs.BulkTanimotoSimilarity(fp, known_fps))
        for low, high in BINS:
            if low <= nearest < high:
                groups[f"nearest known IL {what} {low:.1f}-{min(high, 1.0):.1f}"] += 1
    print(f"A random {len(sample):,} of them by similarity to known IL {what}s (estimated count in brackets):")
    result = {}
    for name in [f"is a known IL {what}"] + [f"nearest known IL {what} {low:.1f}-{min(high, 1.0):.1f}" for low, high in BINS]:
        share = groups[name] / len(sample)
        result[name] = {"share": share, "estimated_count": round(share * len(ions))}
        print(f"  {name:40s} {100 * share:5.1f}%  ({round(share * len(ions)):,})")
    return result


def main() -> None:
    RDLogger.DisableLog("rdApp.*")
    CACHE.mkdir(parents=True, exist_ok=True)
    molecules = load_molecules()
    ils = molecules.ils()
    real_cations = [describe(s, +1) for s in sorted({il.cation for il in ils})]
    real_anions = [describe(s, -1) for s in sorted({il.anion for il in ils})]
    val_cations = {il.cation for il in molecules.ils("val")}
    summary: dict = {}

    # 1. Yardstick.
    summary["real_cations"] = yardstick("cations", real_cations)
    summary["real_anions"] = yardstick("anions", real_anions)

    # 2. Cations.
    cations = read_ions("cations.csv.gz")
    elements = frozenset(element for ion in real_cations + real_anions for element in ion["extra"])
    real_protonated = [ion for ion in real_cations if ion["kind"] == PROTONATED]
    summary["real_protonated_cations"] = yardstick("cations that are protonated", real_protonated)
    cation_size = summary["real_cations"]["heavy_atoms"]["p99"]
    cation_rules = [
        ("contains carbon", lambda ion: ion["has_carbon"]),
        ("one clear charged atom (kind is not 'other')", lambda ion: ion["kind"] != OTHER),
        ("only elements found in real ILs", lambda ion: ion["extra"] <= elements),
        (f"at most {cation_size} heavy atoms", lambda ion: ion["heavy_atoms"] <= cation_size),
    ]
    kept_cations, steps = funnel("Cations: rules applied in order", cations, real_cations, cation_rules)
    summary["cations"] = {"rules": steps}
    before_size = [ion for ion in cations if all(keep(ion) for _, keep in cation_rules[:3])]

    # 3. What is left, for permanent-charge and protonated cations separately.
    summary["cations"]["kinds"] = kinds("The remaining cations by kind of charge", kept_cations, real_cations)
    known = {ion["smiles"] for ion in real_cations}
    groups = (("permanent charge", lambda ion: ion["kind"] != PROTONATED), ("protonated", lambda ion: ion["kind"] == PROTONATED))
    for name, keep in groups:
        members = [ion for ion in kept_cations if keep(ion)]
        real = [ion for ion in real_cations if keep(ion) and ion["kind"] != OTHER]
        smiles = {ion["smiles"] for ion in members}
        present = len({ion["smiles"] for ion in real} & smiles)
        leak = len(val_cations & smiles)
        print(f"\n--- Remaining cations with a {name}: {len(members):,} ---" if name != "protonated" else f"\n--- Remaining protonated cations: {len(members):,} ---")
        print(f"Real IL cations of this kind among them: {present:,} of {len(real):,}")
        print(f"Validation cations among them, to be removed before pretraining: {leak:,} of {len(val_cations):,}")
        summary["cations"][name] = {
            "count": len(members),
            "real_il_cations_of_this_kind": len(real),
            "real_il_cations_present": present,
            "validation_cations_present": leak,
            "by_size_limit": by_size([ion for ion in before_size if keep(ion)], real),
            "closeness": closeness(members, known),
        }

    # 4. Anions.
    anions = read_ions("anions.csv.gz")
    anion_size = summary["real_anions"]["heavy_atoms"]["p99"]
    anion_rules = [
        ("only elements found in real ILs", lambda ion: ion["extra"] <= elements),
        (f"at most {anion_size} heavy atoms", lambda ion: ion["heavy_atoms"] <= anion_size),
    ]
    kept_anions, steps = funnel("Anions: rules applied in order", anions, real_anions, anion_rules)
    print()
    summary["anions"] = {
        "rules": steps,
        "by_size_limit": by_size([ion for ion in anions if anion_rules[0][1](ion)], real_anions),
        "sets": {},
    }
    known_anions = {ion["smiles"] for ion in real_anions}
    il_anion_use = Counter(il.anion for il in ils)
    candidates = (
        ("every anion that passes", lambda ion: True),
        ("seen as the partner of an organic cation", lambda ion: ion["with_organic_cation"]),
        ("seen as the partner of a permanent-charge cation", lambda ion: ion["with_permanent_cation"]),
    )
    print("\nCandidate anion sets (after the rules above):")
    print(f"  {'':50s} {'anions':>9s} {'real IL anions in it':>21s} {'real ILs using them':>20s}")
    small = summary["real_anions"]["heavy_atoms"]["p90"]
    candidates += ((f"every anion with at most {small} heavy atoms", lambda ion: ion["heavy_atoms"] <= small),)
    for name, keep in candidates:
        members = [ion for ion in kept_anions if keep(ion)]
        smiles = {ion["smiles"] for ion in members}
        covered = known_anions & smiles
        used = sum(il_anion_use[s] for s in covered)
        top = Counter(ion["kind"] for ion in members).most_common(4)
        summary["anions"]["sets"][name] = {
            "anions": len(members),
            "real_il_anions": len(covered),
            "real_ils_using_them": used,
            "kinds": dict(Counter(ion["kind"] for ion in members).most_common()),
        }
        print(f"  {name:50s} {len(members):>9,} {len(covered):>14,} of {len(known_anions):,} {100 * used / len(ils):>19.1f}%")
        print(f"    {'most common kinds:':20s} {', '.join(f'{kind} {100 * n / len(members):.0f}%' for kind, n in top)}")
        print(f"    median size {int(statistics.median(ion['heavy_atoms'] for ion in members))} heavy atoms")
        summary["anions"]["sets"][name]["closeness"] = closeness(members, known_anions, "anion")

    # 5. Salts whose two ions both pass.
    anion_smiles = {ion["smiles"] for ion in kept_anions}
    anion_kind = {ion["smiles"]: ion["kind"] for ion in kept_anions}
    with gzip.open(TABLES / "pairs.csv.gz", "rt", newline="") as file:
        pairs = [(row["cation"], row["anion"]) for row in csv.DictReader(file)]
    kept_smiles = {ion["smiles"] for ion in kept_cations if ion["kind"] != PROTONATED}
    passing = [(c, a) for c, a in pairs if c in kept_smiles and a in anion_smiles]
    not_halide = [(c, a) for c, a in passing if anion_kind[a] != "halide"]
    known_anion = [(c, a) for c, a in passing if a in known_anions]
    print(f"\nSalts in PubChem whose anion passes and whose cation passes with a permanent charge: {len(passing):,}")
    print(f"  distinct cations {len({c for c, _ in passing}):,}, distinct anions {len({a for _, a in passing}):,}")
    print(f"  anion is not a halide: {len(not_halide):,} ({len({c for c, _ in not_halide}):,} distinct cations)")
    print(f"  anion is a real IL anion: {len(known_anion):,}")
    summary["pairs"] = {
        "both_pass": len(passing),
        "distinct_cations": len({c for c, _ in passing}),
        "distinct_anions": len({a for _, a in passing}),
        "anion_not_halide": len(not_halide),
        "anion_not_halide_distinct_cations": len({c for c, _ in not_halide}),
        "anion_is_real_il_anion": len(known_anion),
    }

    (CACHE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved to {CACHE / 'summary.json'}")


if __name__ == "__main__":
    main()
