"""Validate source structures and reconcile candidates without assigning unresolved isomers."""
import csv
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from rdkit import Chem, rdBase
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from optimil2.data.process.opsin import parse_names

OVERRIDES = Path(__file__).resolve().parents[1] / "overrides" / "il_structures.csv"


@dataclass
class Compound:
    name: str
    formulas: set = field(default_factory=set)
    smiles: set = field(default_factory=set)
    pure: bool = False
    melting: set = field(default_factory=set)


def elements(formula):
    tokens = re.findall(r"([A-Z][a-z]?)(\d*)", formula)
    if not tokens or "".join(e + n for e, n in tokens) != formula:
        return None
    counts = Counter()
    for element, count in tokens:
        counts[element] += int(count or 1)
    return counts


@lru_cache(maxsize=30000)
def candidate(smiles, formula):
    mol = Chem.MolFromSmiles(smiles)
    if not mol or any(a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
        return None
    ions = sorted(Chem.GetMolFrags(mol, asMols=True), key=Chem.GetFormalCharge, reverse=True)
    if [Chem.GetFormalCharge(i) for i in ions] != [1, -1]:
        return None
    if not any(a.GetAtomicNum() == 6 for a in ions[0].GetAtoms()):
        return None
    if elements(CalcMolFormula(mol)) != elements(formula) or not elements(formula):
        return None
    # Per-ion identifiers preserve the partition, formal charges and fixed hydrogen positions.
    strings = tuple(Chem.MolToSmiles(i) for i in ions)
    key = tuple(Chem.MolToInchi(i, options="/FixedH") or s for i, s in zip(ions, strings))
    return key, strings


def overrides(path):
    decisions = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            key = (row["source"], row["release"], row["compound_id"])
            if key in decisions or not all(row.get(k, "").strip() for k in
                    ("source", "release", "compound_id", "name", "smiles", "evidence", "reason")):
                raise ValueError(f"Invalid or duplicate reviewed decision: {key}")
            decisions[key] = row
    return decisions


def resolve(compounds, override_path=OVERRIDES):
    by_name = defaultdict(list)
    for key, compound in compounds.items():
        by_name[compound.name].append(key)
    parsed = parse_names(sorted(by_name))
    reviewed = overrides(override_path)
    with rdBase.BlockLogs():
        for name, keys in sorted(by_name.items()):
            refs = [compounds[k] for k in keys]
            formulas = set().union(*(c.formulas for c in refs))
            candidates = sorted(set().union(*(c.smiles for c in refs)))
            status, generated = parsed[name]
            for key, compound in zip(keys, refs):
                # Borrow a formula only when every namesake with a formula agrees.
                fs = compound.formulas or formulas
                formula = next(iter(fs)) if len(fs) == 1 else ""
                groups = defaultdict(dict)
                for method, smiles in [*(("CEMP", s) for s in candidates), ("OPSIN", generated if status == "SUCCESS" else "")]:
                    result = candidate(smiles, formula) if smiles and formula else None
                    if result:
                        identity, ions = result
                        groups[identity].setdefault(method, ions)
                ions = ("", "")
                if len(groups) == 1:
                    methods, = groups.values()
                    ions = methods.get("CEMP") or methods["OPSIN"]
                    decision = "agreement" if len(methods) == 2 else "provisional_" + next(iter(methods))
                elif groups:
                    decision = "disagreement"
                else:
                    decision = "no_valid_candidate" if formula else "missing_or_ambiguous_formula"
                if key in reviewed:
                    row = reviewed[key]
                    checked = candidate(row["smiles"], formula) if formula else None
                    if row["name"] != name or not checked or checked[0] not in groups:
                        raise ValueError(f"Reviewed decision no longer matches source candidates: {key}")
                    ions = checked[1]
                    decision = "reviewed"
                yield key, formula, decision, ions, candidates, status, generated
