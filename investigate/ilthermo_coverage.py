"""Audit downloaded ILThermo sources. Usage: python investigate/ilthermo_coverage.py INPUT_DIR HISTORICAL_ZIP."""
import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path
from zipfile import ZipFile

from rdkit import Chem, rdBase
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from optimil2.data.process.il_catalogue import csv_rows, worksheet
from optimil2.data.molgraph import Rejected, read_il

MELT = "Normal melting temperature"
SALTY = {
    "density": "Density",
    "cpt": "Heat capacity at constant pressure",
    "viscosity": "Viscosity",
    "electrical_conductivity": "Electrical conductivity",
    "thermal_conductivity": "Thermal conductivity",
    "melting_point": MELT,
}


@cache
def pair(smiles):
    if not smiles:
        return None
    try:
        salt = read_il(smiles)
    except (Rejected, ValueError, RuntimeError):
        return None
    if not any(a.GetAtomicNum() == 6 for a in Chem.MolFromSmiles(salt.cation).GetAtoms()):
        return None
    return salt.cation, salt.anion


@cache
def protic(cation):
    return any(a.GetAtomicNum() == 7 and a.GetFormalCharge() > 0 and a.GetTotalNumHs() > 0
               for a in Chem.MolFromSmiles(cation).GetAtoms())


def dimensions(pairs):
    candidates = {p for p in pairs if protic(p[0])}
    return [len(pairs), len({c for c, _ in pairs}), len({a for _, a in pairs}),
            len(candidates), len({c for c, _ in candidates}), len({a for _, a in candidates})]


@cache
def formula_ok(smiles, formula):
    # Compare elemental totals regardless of element order. Reject unknown formula syntax.
    def elements(text):
        tokens = re.findall(r"([A-Z][a-z]?)([0-9]*)", text)
        if not tokens or "".join(el + n for el, n in tokens) != text:
            return None
        counts = Counter()
        for el, n in tokens:
            counts[el] += int(n or 1)
        return counts
    computed = elements(CalcMolFormula(Chem.MolFromSmiles(smiles)))
    return computed is not None and computed == elements(formula)


def num(value):
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def key(name):
    return name.strip().casefold()


def main(directory, historical):
    pools = defaultdict(set)
    names = defaultdict(set)
    old_names = defaultdict(set)
    current_ids = {}
    sources = defaultdict(lambda: defaultdict(set))
    counts = Counter()
    cemp_props = Counter()
    cemp_ids = defaultdict(set)
    cemp_pairs = defaultdict(set)
    cemp_rows = Counter()
    observations, sets = set(), set()
    cemp_values = defaultdict(list)
    salty_values = defaultdict(list)
    nist_ids = defaultdict(set)
    mixture_status = Counter()
    identity = defaultdict(set)
    evidence_names = defaultdict(lambda: defaultdict(set))
    cemp_by_id = defaultdict(set)
    cemp_unresolved = defaultdict(set)
    cemp_valid_ids = set()
    cemp_protic_ids = set()

    def attach(source, p, name, prop):
        sources[source][p].add(prop)
        evidence_names[p][prop].add(key(name))

    def register(source, gid, name, smiles):
        p = pair(smiles)
        if p:
            names[key(name)].add(p)
            pools[source].add(p)
            identity[p].add((source, gid, name))
            if source in {"mix", "pure"}:
                cemp_by_id[gid].add(p)
        return p

    for label, file, member in (("old", historical, "compounds.csv"),
                                ("new", directory / "latest.whl", "ilthermopy/data/compounds.csv")):
        with ZipFile(file) as archive:
            for r in csv_rows(archive, member):
                p = register(label, r["id"], r["name"], r["smiles"])
                counts[label + "_rows"] += 1
                if label == "old":
                    old_names[key(r["name"])].add((r["id"], p))
                else:
                    assert r["id"] not in current_ids
                    current_ids[r["id"]] = key(r["name"]), p
                if p:
                    counts[label + "_valid_rows"] += 1
                    counts[label + "_protic_rows"] += int(protic(p[0]))

    with ZipFile(directory / "mixtures.zip") as archive:
        mixture_meta = json.loads(archive.read("EXPORT_SUMMARY.json"))["tables"]
        experimental_components = {
            (r["graph_id"], key(r["name"])) for r in csv_rows(archive, "dataset_component.csv")
            if r["set_id"].strip()
        }
        for r in csv_rows(archive, "compound.csv"):
            mixture_status[r["review_status"]] += 1
            if r["review_status"] in {"verified", "accepted_best"}:
                p = register("mix", r["graph_id"], r["name"], r["selected_smiles"])
                if p and (r["graph_id"], key(r["name"])) in experimental_components:
                    pools["experimental_component"].add(p)

    for r in worksheet(directory / "cemp.xlsx"):
        obs = r["observation_id"]
        assert obs and obs not in observations
        observations.add(obs)
        sets.add(r["set_id"])
        prop, gid = r["Property_Name"], r["graph_id"]
        cemp_props[prop] += 1
        cemp_ids[prop].add(gid)
        cemp_ids["*"].add(gid)
        smiles = r.get("SMILES", "")
        p = register("pure", gid, r["Name"], smiles)
        value = num(r.get("Property_Value"))
        if p and value is not None:
            attach("cemp", p, r["Name"], prop)
            cemp_valid_ids.add(gid)
            if protic(p[0]):
                cemp_protic_ids.add(gid)
            cemp_pairs[prop].add(p)
            cemp_rows[prop] += 1
            if formula_ok(smiles, r.get("Formula", "")):
                pools["formula"].add(p)
                if prop == MELT:
                    pools["formula_melt"].add(p)
            if prop == MELT:
                assert r["Property_Unit"] == "K" and value > 0
                cemp_values[p].append(value)
        elif value is not None:
            cemp_unresolved[(gid, key(r["Name"]), r.get("Formula", ""))].add(prop)
        elif value is None:
            counts["cemp_non_numeric"] += 1

    with ZipFile(historical) as archive:
        for member, prop in SALTY.items():
            for r in csv_rows(archive, member + ".csv"):
                hits = old_names[key(r["salt_name"])]
                if len(hits) != 1:
                    continue
                _, p = next(iter(hits))
                if not p:
                    continue
                for col, value in r.items():
                    if col in {"salt_name", "Temperature, K", "Pressure, kPa", "Frequency, MHz"}:
                        continue
                    number = num(value)
                    if number is None:
                        continue
                    label = col.split(",")[0].replace("<SUP>*</SUP>", "")
                    if label == "Specific density":
                        label = "Density"
                    attach("salty", p, r["salt_name"], label)
                    if prop == MELT and label == MELT:
                        salty_values[p].append(number)

    nist = json.loads((directory / "nist.json").read_text())
    assert not nist["errors"] and len(nist["res"]) == nist["cnt"] == len({r[0] for r in nist["res"]})
    for raw in nist["res"]:
        r = dict(zip(nist["header"], raw))
        gid, nm, prop = r["cmp1"], key(r["nm1"]), r["prp"]
        assert r["np"] > 0 and r["cmp2"] is None and r["cmp3"] is None
        nist_ids["all"].add(gid)
        nist_ids[prop].add(gid)
        counts["nist_points"] += r["np"]
        match = current_ids.get(gid)
        p = match[1] if match and match[0] == nm else None
        if not p and len(names[nm]) == 1:
            p = next(iter(names[nm]))
        if p:
            attach("nist", p, nm, prop)
            nist_ids["resolved"].add(gid)
            if prop == MELT:
                nist_ids["resolved_melt"].add(gid)

    union = set.union(*(pools[k] for k in ["old", "new", "mix", "pure"]))
    rows = {}
    for label in ("old", "new", "mix", "pure", "formula", "formula_melt"):
        rows[label] = pools[label]
    rows["cemp_all"] = set(sources["cemp"])
    rows["cemp_melt"] = set(cemp_values)
    rows["cemp_low"] = {p for p, vals in cemp_values.items() if min(vals) < 373.15}
    rows["cemp_pure_or_mix"] = pools["pure"] | pools["mix"]
    rows["salty_all"] = set(sources["salty"])
    rows["salty_melt"] = set(salty_values)
    rows["nist_all"] = set(sources["nist"])
    rows["nist_cemp_pure_property"] = rows["nist_all"] | rows["cemp_all"]
    rows["nist_cemp_component_only"] = pools["experimental_component"] - rows["nist_cemp_pure_property"]
    rows["nist_cemp_experimental"] = rows["nist_cemp_pure_property"] | pools["experimental_component"]
    rows["nist_melt"] = {p for p, props in sources["nist"].items() if MELT in props}
    rows["union"] = union
    rows["numeric_any"] = rows["cemp_all"] | rows["salty_all"]
    rows["numeric_melt"] = rows["cemp_melt"] | rows["salty_melt"]
    rows["any"] = rows["numeric_any"] | rows["nist_all"]
    rows["melt"] = rows["numeric_melt"] | rows["nist_melt"]
    rows["low"] = rows["cemp_low"] | {p for p, vals in salty_values.items() if min(vals) < 373.15}
    rows["no_property"] = union - rows["any"]
    rows["cemp_gain_any"] = rows["cemp_all"] - rows["salty_all"]
    rows["cemp_gain_melt"] = rows["cemp_melt"] - rows["salty_melt"]
    rows["conflicting_names"] = set().union(*(ps for ps in names.values() if len(ps) > 1))
    unambiguous = {name for name, ps in names.items() if len(ps) == 1}
    rows["unambiguous_structure"] = {next(iter(names[nm])) for nm in unambiguous}
    rows["unambiguous_any"] = {p for p, props in evidence_names.items()
                               if any(nms & unambiguous for nms in props.values())}
    rows["unambiguous_melt"] = {p for p, props in evidence_names.items()
                                if props.get(MELT, set()) & unambiguous}
    rows["unambiguous_cemp_id"] = {next(iter(ps)) for ps in cemp_by_id.values() if len(ps) == 1}
    rows["reconciled_cemp"] = set()
    rows["reconciled_cemp_melt"] = set()
    for (gid, nm, formula), props in cemp_unresolved.items():
        matches = {p for p in names[nm] if formula_ok(".".join(p), formula)}
        if len(matches) == 1:
            p, = matches
            rows["reconciled_cemp"].add(p)
            if MELT in props:
                rows["reconciled_cemp_melt"].add(p)
    rows["reconciled_cemp_new"] = rows["reconciled_cemp"] - rows["cemp_all"]
    rows["reconciled_cemp_new_melt"] = rows["reconciled_cemp_melt"] - rows["cemp_melt"]
    for group in rows.values():
        assert group <= union

    with (directory / "coverage_pairs.csv").open("w") as f:
        out = csv.writer(f)
        out.writerow(["cation", "anion", "N_H_candidate", "structure_sources", "cemp_properties",
                      "salty_properties", "nist_index_properties", "cemp_melting_K", "salty_melting_K",
                      "identities_json", "unambiguous_name_properties", "cemp_formula_match"])
        for p in sorted(union):
            out.writerow([*p, int(protic(p[0])), "|".join(s for s in ["pure", "mix", "old", "new"] if p in pools[s]),
                          *("|".join(sorted(sources[s].get(p, set()))) for s in ("cemp", "salty", "nist")),
                          "|".join(map(str, cemp_values.get(p, []))), "|".join(map(str, salty_values.get(p, []))), json.dumps(sorted(identity[p])),
                          "|".join(sorted(prop for prop, nms in evidence_names[p].items() if nms & unambiguous)),
                          int(p in pools["formula"])])
    all_properties = set().union(*(set(props) for props in evidence_names.values()))
    report = {
        "properties_including_index": {
            prop: dimensions({p for p, props in evidence_names.items() if prop in props})
            for prop in sorted(all_properties)
        },
        "outside_screen": {k: dimensions({p for p in ps if not protic(p[0])})[:3]
                           for k, ps in rows.items()},
        "dimensions": {k: dimensions(v) for k, v in rows.items()},
        "counts": dict(counts), "cemp_observations": len(observations), "cemp_sets": len(sets),
        "cemp_pair_ids": len(cemp_valid_ids), "cemp_protic_ids": len(cemp_protic_ids),
        "cemp_pure_mix_pair_ids": len(cemp_by_id), "cemp_ambiguous_pair_ids": sum(len(v)>1 for v in cemp_by_id.values()),
        "cemp_ids": len(cemp_ids["*"]), "conflicting_names": sum(len(ps) > 1 for ps in names.values()),
        "cemp_properties": {prop: [cemp_props[prop], len(cemp_ids[prop]), cemp_rows[prop], *dimensions(cemp_pairs[prop])]
                            for prop in sorted(cemp_props)},
        "nist_ids": {k: len(v) for k, v in nist_ids.items()}, "nist_sets": nist["cnt"],
        "mixture_summary": {k: v["rows"] for k, v in mixture_meta.items()},
        "mixture_status": dict(mixture_status),
    }
    (directory / "coverage.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("historical", type=Path)
    args = parser.parse_args()
    with rdBase.BlockLogs():
        main(args.directory, args.historical)
