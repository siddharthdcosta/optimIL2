"""Which PubChem ions to pretrain on: the rules, and how strict to be.

Reads the raw ion inventory from data/process/pubchem/inventory/ (process/pubchem.py) and
writes the ions that pass to data/process/pubchem/<level>/.

The rules come from investigate/pubchem_ion_rules.py, run on 2026-11-28, and
are recorded with their counts in docs/ideas.md. Each one was judged two
ways: how many PubChem ions it removes, and how many of the 2,930 real IL
cations it would remove. A rule that cuts real IL ions cuts ionic liquid
chemistry, so it is too strict. That is a COVERAGE test, not a resemblance
test: nothing here selects ions for looking like known IL ions, and the pool
that passes is deliberately broader than the target (PubChem cations run to
a median of 22 heavy atoms against 14 for real IL cations, and 40% have
fused rings against 9%). Pretraining is meant to teach general chemistry.

Everything the rules compare against is measured off the real ILs at run
time, never hard-coded: the allowed elements are the elements that occur in
the cleaned real ILs, and each size cap is the size that a given share of
the real IL ions of that kind stays within. So the rules follow the data if
the IL set changes.

The one place a distribution is matched rather than covered is the size cap
on protonated cations. Taken whole they would be 43% of the pool against 16%
of real IL cations, and PubChem's are mostly drug molecules while real protic
IL cations are small amines (median 11 heavy atoms). `PROTONATED_MAX_HEAVY`
of 20 brings their share to about 17%. `summary.json` records both shares so
the match stays visible.

Strictness levels, cumulative, chosen with --strictness (default 0):

    0  broad       The rules above. All permanent-charge cations, protonated
                   cations up to PROTONATED_MAX_HEAVY, every anion that
                   passes. About 760k cations and 437k anions. The repo's
                   recommendation; see docs/ideas.md.
    1  counterion  Also requires an anion to have served as the counter-ion
                   of an organic cation somewhere in PubChem. About 13k
                   anions. More concentrated, but it drops roughly 15,000 of
                   the 17,000 anions that are near a real IL anion, which is
                   why it is not the default.
    2  compact     Also lowers both size caps to the 90th percentile of the
                   real IL ions instead of the 99th. The cheapest way to
                   shrink the set.
    3  il_like     Also keeps only ions within --similarity Tanimoto of some
                   known IL ion of the same sign. Whether this helps or
                   hurts is an open question in docs/ideas.md that only
                   training both can settle, so it is a flag, not a default.

Validation ions are removed at every level, because the extraction finds most
real IL ions and would otherwise leak the held-out cations into pretraining.
"""

import csv
import gzip
import json
import multiprocessing
import os
import statistics
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

from optimil2.data.build.il_molecules import COLLECTED_ILS, MoleculeConfig, load_molecules
from optimil2.data.ions import OTHER, PROTONATED, anion_class, cation_class
from optimil2.data.process.pubchem import INVENTORY
from optimil2.data.molgraph import skeleton_key
from optimil2.data.raw.download import sha256_of
from optimil2.data.publish import published_directory
from optimil2.paths import PROCESS_PUBCHEM, display

PUBCHEM_IONS_DIR = PROCESS_PUBCHEM

PROTONATED_MAX_HEAVY = 20  # see the module docstring: a share match, not a coverage cap
FINGERPRINT = dict(radius=2, fpSize=2048)  # Morgan, as in every similarity figure in docs/
SIMILARITY_CHUNK = 2_000


@dataclass(frozen=True)
class Strictness:
    """One strictness level. Higher levels add conditions, they never relax one."""

    level: int
    name: str
    cation_size_share: float  # share of real IL cations the cation size cap must cover
    anion_size_share: float
    counterion_anions_only: bool  # anion must have served as the counter-ion of an organic cation
    il_like_only: bool  # ion must be within `similarity` of a known IL ion of the same sign


LEVELS = (
    Strictness(0, "broad", 0.99, 0.99, False, False),
    Strictness(1, "counterion", 0.99, 0.99, True, False),
    Strictness(2, "compact", 0.90, 0.90, True, False),
    Strictness(3, "il_like", 0.90, 0.90, True, True),
)
BY_LEVEL = {level.level: level for level in LEVELS}
BY_NAME = {level.name: level for level in LEVELS}


def strictness(value: int | str) -> Strictness:
    """Look a level up by number (0-3) or by name ("broad", "counterion"...)."""
    if isinstance(value, str) and value not in BY_NAME:
        value = int(value)
    if isinstance(value, str):
        return BY_NAME[value]
    if value not in BY_LEVEL:
        raise ValueError(f"strictness must be one of {sorted(BY_LEVEL)} or {sorted(BY_NAME)}, got {value!r}")
    return BY_LEVEL[value]


@dataclass
class IonRow:
    """One row of the raw inventory."""

    smiles: str
    cid: str
    kind: str
    has_carbon: bool
    heavy_atoms: int
    rotatable_bonds: int
    elements: frozenset[str]
    skeleton: str
    occurs: dict[str, bool] = field(default_factory=dict)

    @property
    def protonated(self) -> bool:
        return self.kind == PROTONATED


FIXED_COLUMNS = ("smiles", "cid", "kind", "has_carbon", "heavy_atoms", "rotatable_bonds", "elements", "skeleton")


def read_inventory(path: Path) -> list[IonRow]:
    """Read one ion table written by process/pubchem.py."""
    ions = []
    with gzip.open(path, "rt", newline="") as file:
        for row in csv.DictReader(file):
            ions.append(
                IonRow(
                    smiles=row["smiles"],
                    cid=row["cid"],
                    skeleton=row.get("skeleton") or skeleton_key(Chem.MolFromSmiles(row["smiles"])),
                    kind=row["kind"],
                    has_carbon=row["has_carbon"] == "1",
                    heavy_atoms=int(row["heavy_atoms"]),
                    rotatable_bonds=int(row["rotatable_bonds"]),
                    elements=frozenset(row["elements"].split()),
                    occurs={k: v == "1" for k, v in row.items() if k not in FIXED_COLUMNS},
                )
            )
    return ions


def measure(smiles: str, sign: int) -> IonRow:
    """The same measurements as the inventory, for a real IL ion."""
    mol = Chem.MolFromSmiles(smiles)
    elements = {atom.GetSymbol() for atom in mol.GetAtoms()}
    return IonRow(
        smiles=smiles,
        cid="",
        skeleton=skeleton_key(mol),
        kind=(cation_class if sign > 0 else anion_class)(mol),
        has_carbon="C" in elements,
        heavy_atoms=mol.GetNumHeavyAtoms(),
        rotatable_bonds=rdMolDescriptors.CalcNumRotatableBonds(mol),
        elements=frozenset(elements),
    )


def covering_size(ions: list[IonRow], share: float) -> int:
    """Smallest heavy-atom count that at least `share` of ions stay within."""
    sizes = sorted(ion.heavy_atoms for ion in ions)
    return sizes[min(len(sizes) - 1, int(share * len(sizes)))]


# ---------- the similarity gate of level 3 ----------

_generator = None


def _fingerprint(smiles: str):
    global _generator
    if _generator is None:
        RDLogger.DisableLog("rdApp.*")
        _generator = rdFingerprintGenerator.GetMorganGenerator(**FINGERPRINT)
    mol = Chem.MolFromSmiles(smiles)
    return None if mol is None else _generator.GetFingerprint(mol)


def _nearest(task: tuple[list[str], list[str]]) -> list[float]:
    """Highest Tanimoto similarity of each SMILES to any reference."""
    smiles_list, references = task
    reference_fps = [fp for fp in (_fingerprint(s) for s in references) if fp is not None]
    out = []
    for smiles in smiles_list:
        fp = _fingerprint(smiles)
        out.append(max(DataStructs.BulkTanimotoSimilarity(fp, reference_fps)) if fp is not None else 0.0)
    return out


def nearest_similarity(ions: list[IonRow], known: list[str], processes: int) -> list[float]:
    """For each ion, its similarity to the nearest known IL ion of the same sign."""
    tasks = [(([ion.smiles for ion in ions[i : i + SIMILARITY_CHUNK]]), known) for i in range(0, len(ions), SIMILARITY_CHUNK)]
    out: list[float] = []
    with multiprocessing.Pool(processes) as workers:
        for chunk in workers.imap(_nearest, tasks):
            out.extend(chunk)
    return out


# ---------- the rules ----------

def funnel(label: str, ions: list[IonRow], real: list[IonRow], rules: list[tuple[str, object]]) -> tuple[list[IonRow], list[dict]]:
    """Apply the rules in order to both sets, printing what each one costs."""
    steps = []
    total_real = len(real)
    print(f"\n{label}")
    print(f"  {'rule':54s} {'PubChem left':>14s} {'removed':>10s} {'real IL ions left':>18s}")
    print(f"  {'(no rule)':54s} {len(ions):>14,} {'':>10s} {len(real):>12,} of {total_real:,}")
    for name, keep in rules:
        before = len(ions)
        ions = [ion for ion in ions if keep(ion)]
        real = [ion for ion in real if keep(ion)]
        steps.append({"rule": name, "pubchem_left": len(ions), "removed": before - len(ions), "real_left": len(real)})
        print(f"  {name:54s} {len(ions):>14,} {before - len(ions):>10,} {len(real):>12,} of {total_real:,}")
    return ions, steps


def write_ions(path: Path, ions: list[IonRow]) -> None:
    """The model input has one SMILES column. The inventory retains the evidence."""
    with gzip.open(path, "wt", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["smiles"])
        writer.writerows((ion.smiles,) for ion in ions)


def filter_ions(
    level: int | str = 0,
    similarity: float = 0.3,
    keep_val_ions: bool = False,
    config: MoleculeConfig = MoleculeConfig(),
    source: Path = COLLECTED_ILS,
    inventory: Path = INVENTORY,
    out: Path | None = None,
    processes: int | None = None,
) -> Path:
    """Apply the rules at one strictness level and write the pretraining ion set."""
    RDLogger.DisableLog("rdApp.*")
    rule = strictness(level)
    out = out or PUBCHEM_IONS_DIR / rule.name
    out.mkdir(parents=True, exist_ok=True)
    processes = processes or int(os.environ.get("SLURM_CPUS_PER_TASK") or max(1, (os.cpu_count() or 2) - 1))

    # The yardstick: the real ILs decide the elements and the size caps.
    molecules = load_molecules(config, source)
    ils = molecules.ils("train")
    real_cations = [measure(s, +1) for s in sorted({il.cation for il in ils})]
    real_anions = [measure(s, -1) for s in sorted({il.anion for il in ils})]
    val_cations = {il.cation for il in molecules.ils("val")}
    val_anions = {il.anion for il in molecules.ils("val")} - {il.anion for il in molecules.ils("train")}
    held_cations = {skeleton_key(Chem.MolFromSmiles(s)) for s in val_cations}
    held_anions = {skeleton_key(Chem.MolFromSmiles(s)) for s in val_anions} - {ion.skeleton for ion in real_anions}
    allowed = frozenset().union(*(ion.elements for ion in real_cations + real_anions))
    real_protonated = [ion for ion in real_cations if ion.protonated]
    cation_cap = covering_size(real_cations, rule.cation_size_share)
    anion_cap = covering_size(real_anions, rule.anion_size_share)

    print(f"[filter] strictness {rule.level} ({rule.name})")
    print(f"[filter] real ILs: {len(ils):,} pairs, {len(real_cations):,} cations, {len(real_anions):,} anions")
    print(f"[filter] elements allowed, read off the real ILs: {' '.join(sorted(allowed))}")
    print(
        f"[filter] size caps at the {rule.cation_size_share:.0%}/{rule.anion_size_share:.0%} point of the real IL "
        f"ions: {cation_cap} heavy atoms for a cation, {anion_cap} for an anion"
    )
    print(f"[filter] protonated cations capped at {PROTONATED_MAX_HEAVY}; {len(real_protonated):,} real IL cations are protonated")
    print(f"[filter] holding out {len(val_cations):,} validation cations" + ("" if not keep_val_ions else " (DISABLED by --keep-val-ions)"))

    summary: dict = {
        "strictness": {"level": rule.level, "name": rule.name, **{k: getattr(rule, k) for k in ("counterion_anions_only", "il_like_only")}},
        "exclude_validation_cations": not keep_val_ions,
        "molecule_config": vars(config),
        "il_catalogue_sha256": sha256_of(source),
        "similarity_threshold": similarity if rule.il_like_only else None,
        "real_ils": {
            "source": display(source),
            "pairs": len(ils),
            "cations": len(real_cations),
            "anions": len(real_anions),
            "protonated_cations": len(real_protonated),
            "protonated_share": round(len(real_protonated) / len(real_cations), 4),
            "validation_cations": len(val_cations),
            "validation_only_anions": len(val_anions),
        },
        "elements_allowed": sorted(allowed),
        "caps": {"cation_heavy_atoms": cation_cap, "anion_heavy_atoms": anion_cap, "protonated_heavy_atoms": PROTONATED_MAX_HEAVY},
    }

    # ---- cations ----
    cations = read_inventory(inventory / "cations.csv.gz")
    print(f"\n[filter] read {len(cations):,} cations and ", end="", flush=True)
    anions = read_inventory(inventory / "anions.csv.gz")
    print(f"{len(anions):,} anions from {display(inventory)}")

    cation_rules: list[tuple[str, object]] = [
        ("contains carbon", lambda ion: ion.has_carbon),
        ("one clear charged atom (kind is not 'other')", lambda ion: ion.kind != OTHER),
        ("only elements found in the real ILs", lambda ion: ion.elements <= allowed),
        (f"at most {cation_cap} heavy atoms", lambda ion: ion.heavy_atoms <= cation_cap),
        (
            f"if protonated, at most {PROTONATED_MAX_HEAVY} heavy atoms",
            lambda ion: not ion.protonated or ion.heavy_atoms <= PROTONATED_MAX_HEAVY,
        ),
    ]
    if not keep_val_ions:
        cation_rules.append(("not a held-out validation cation", lambda ion: ion.skeleton not in held_cations))
    kept_cations, steps = funnel("Cations: rules applied in order", cations, real_cations, cation_rules)
    summary["cations"] = {"rules": steps}

    # ---- anions ----
    anion_rules: list[tuple[str, object]] = [
        ("only elements found in the real ILs", lambda ion: ion.elements <= allowed),
        (f"at most {anion_cap} heavy atoms", lambda ion: ion.heavy_atoms <= anion_cap),
    ]
    if not keep_val_ions:
        anion_rules.append(("exclude validation-only anion skeletons", lambda ion: ion.skeleton not in held_anions))
    if rule.counterion_anions_only:
        anion_rules.append(
            ("has served as the counter-ion of an organic cation", lambda ion: ion.occurs["with_organic_cation"])
        )
    observed_counterions = {ion.smiles for ion in anions if ion.occurs["with_organic_cation"]}
    for ion in real_anions:
        ion.occurs["with_organic_cation"] = ion.smiles in observed_counterions
    kept_anions, steps = funnel("Anions: rules applied in order", anions, real_anions, anion_rules)
    summary["anions"] = {"rules": steps}

    # ---- level 3: the similarity gate ----
    cation_similarity = anion_similarity = None
    if rule.il_like_only:
        print(f"\n[filter] similarity gate: keeping ions within {similarity} Tanimoto of a known IL ion")
        known_cations = sorted({ion.smiles for ion in real_cations})
        known_anions = sorted({ion.smiles for ion in real_anions})
        cation_similarity = nearest_similarity(kept_cations, known_cations, processes)
        anion_similarity = nearest_similarity(kept_anions, known_anions, processes)
        before = len(kept_cations), len(kept_anions)
        kept = [(ion, s) for ion, s in zip(kept_cations, cation_similarity) if s >= similarity]
        kept_cations, cation_similarity = [i for i, _ in kept], [s for _, s in kept]
        kept = [(ion, s) for ion, s in zip(kept_anions, anion_similarity) if s >= similarity]
        kept_anions, anion_similarity = [i for i, _ in kept], [s for _, s in kept]
        print(f"[filter] cations {before[0]:,} -> {len(kept_cations):,}; anions {before[1]:,} -> {len(kept_anions):,}")
        summary["cations"]["similarity_gate"] = {"before": before[0], "after": len(kept_cations)}
        summary["anions"]["similarity_gate"] = {"before": before[1], "after": len(kept_anions)}

    # ---- what came out ----
    protonated = sum(ion.protonated for ion in kept_cations)
    summary["cations"].update(
        {
            "count": len(kept_cations),
            "permanent_charge": len(kept_cations) - protonated,
            "protonated": protonated,
            "protonated_share": round(protonated / len(kept_cations), 4) if kept_cations else 0,
            "kinds": dict(Counter(ion.kind for ion in kept_cations).most_common()),
            "heavy_atoms_median": statistics.median([ion.heavy_atoms for ion in kept_cations]) if kept_cations else 0,
            "real_il_cations_present": len({ion.smiles for ion in real_cations} & {ion.smiles for ion in kept_cations}),
            "validation_cations_present": len(val_cations & {ion.smiles for ion in kept_cations}),
        }
    )
    summary["anions"].update(
        {
            "count": len(kept_anions),
            "served_as_counterion": sum(ion.occurs["with_organic_cation"] for ion in kept_anions),
            "kinds": dict(Counter(ion.kind for ion in kept_anions).most_common()),
            "heavy_atoms_median": statistics.median([ion.heavy_atoms for ion in kept_anions]) if kept_anions else 0,
            "real_il_anions_present": len({ion.smiles for ion in real_anions} & {ion.smiles for ion in kept_anions}),
        }
    )

    # ---- salts whose two ions both pass ----
    cation_set = {ion.smiles for ion in kept_cations if not ion.protonated}
    anion_kind = {ion.smiles: ion.kind for ion in kept_anions}
    with gzip.open(inventory / "pairs.csv.gz", "rt", newline="") as file:
        pairs = [(row["cation"], row["anion"]) for row in csv.DictReader(file)]
    passing = [(c, a) for c, a in pairs if c in cation_set and a in anion_kind]
    not_halide = [(c, a) for c, a in passing if anion_kind[a] != "halide"]
    summary["pairs"] = {
        "in_inventory": len(pairs),
        "both_ions_pass": len(passing),
        "distinct_cations": len({c for c, _ in passing}),
        "distinct_anions": len({a for _, a in passing}),
        "anion_not_halide": len(not_halide),
    }

    with published_directory(out) as stage:
        write_ions(stage / "cations.csv.gz", kept_cations)
        write_ions(stage / "anions.csv.gz", kept_anions)
        with gzip.open(stage / "pairs.csv.gz", "wt", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["cation", "anion"])
            writer.writerows(sorted(passing))
        (stage / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(f"\n[filter] kept {len(kept_cations):,} cations ({protonated:,} protonated, {100 * protonated / max(1, len(kept_cations)):.0f}% "
          f"against {100 * len(real_protonated) / len(real_cations):.0f}% of real IL cations)")
    print(f"[filter] kept {len(kept_anions):,} anions ({summary['anions']['served_as_counterion']:,} have served as a counter-ion)")
    print(f"[filter] {len(passing):,} PubChem salts have both ions inside the set ({len(not_halide):,} not a halide)")
    print(f"[filter] real IL ions inside: {summary['cations']['real_il_cations_present']:,} of {len(real_cations):,} cations, "
          f"{summary['anions']['real_il_anions_present']:,} of {len(real_anions):,} anions")
    print(f"[filter] validation cations inside: {summary['cations']['validation_cations_present']:,} (want 0 unless --keep-val-ions)")
    print(f"[filter] saved to {display(out)}")
    return out
