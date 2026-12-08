"""Keep experimental sources, systems, and observations linked through structure resolution."""
import csv
import gzip
import html
import json
import math
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from io import TextIOWrapper
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

from optimil2.data.process.structures import Compound, OVERRIDES, resolve
from optimil2.data.publish import published_directory
from optimil2.data.raw import cemp, ilthermo
from optimil2.paths import PROCESS_IL, RAW_IL

MELTING = "Normal melting temperature"


def csv_rows(archive, member):
    with archive.open(member) as stream:
        yield from csv.DictReader(TextIOWrapper(stream, encoding="utf-8-sig", newline=""))


def worksheet(path):
    """Stream CEMP's pinned single-sheet inline-string workbook."""
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    with ZipFile(path) as book, book.open("xl/worksheets/sheet1.xml") as sheet:
        header = {}
        for _, row in ElementTree.iterparse(sheet, events=("end",)):
            if row.tag == ns + "row":
                cells = {c.attrib["r"].rstrip("0123456789"): "".join(c.itertext()) for c in row}
                if header:
                    yield {header[col]: val for col, val in cells.items()}
                else:
                    header = cells
                row.clear()


class Catalogue:
    def __init__(self, systems, observations):
        self.systems = systems
        self.observations = observations
        self.compounds = {}
        self.counts = Counter()

    def component(self, key, name, formula, pure=False, smiles=""):
        name = name.strip()
        compound = self.compounds.setdefault(key, Compound(name))
        if compound.name != name:
            raise ValueError(f"Conflicting component names for {key}: {name}, {compound.name}")
        if formula:
            compound.formulas.add(html.unescape(re.sub("<[^>]+>", "", formula)).strip())
        if smiles:
            compound.smiles.add(smiles)
        compound.pure |= pure
        return compound

    def system(self, source, release, dataset, keys, metadata):
        row = dict(source=source, release=release, set_id=dataset, component_ids=keys, reported=metadata)
        self.systems.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.counts[source + "_systems"] += 1

    def observation(self, source, release, dataset, observation, prop, value, unit, reported):
        row = dict(source=source, release=release, set_id=dataset, observation_id=observation,
                   property=prop, value=value, unit=unit, reported=reported)
        self.observations.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.counts[source + "_observations"] += 1


def add_melting(compound, value):
    try:
        kelvin = float(value)
    except (TypeError, ValueError):
        return
    if math.isfinite(kelvin) and kelvin > 0:
        compound.melting.add(kelvin)


def import_nist(cat, archive, limit):
    with closing(sqlite3.connect(archive.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        meta = dict(db.execute("SELECT key,value FROM metadata"))
        if "coverage" not in meta:
            raise ValueError(f"Incomplete NIST archive: {archive}")
        coverage = json.loads(meta["coverage"])
        release = ilthermo.release_id(meta["status"])
        for size in (1, 2, 3):
            index = json.loads(db.execute("SELECT body FROM responses WHERE url=?", (ilthermo.search_url(size),)).fetchone()[0])
            rows = index["res"][:limit] if limit else index["res"]
            check = coverage[str(size)]
            if len(rows) != check["fetched"] or len(index["res"]) != check["indexed"]:
                raise ValueError(f"Incomplete NIST scope {size} in {archive}")
            for raw in rows:
                r = dict(zip(index["header"], raw))
                dataset = r["setid"]
                url = f"{ilthermo.BASE}/ilset?set={dataset}"
                data = json.loads(db.execute("SELECT body FROM responses WHERE url=?", (url,)).fetchone()[0])
                values = data.pop("data")
                keys = []
                for comp in data["components"]:
                    key = ("nist", release, comp["idout"])
                    keys.append(key)
                    compound = cat.component(key, comp["name"], comp.get("formula"), pure=size == 1)
                cat.system("nist", release, dataset, keys, data)
                labels = [h[0] for h in data["dhead"]]
                melt_col = labels.index(MELTING + ", K") if MELTING + ", K" in labels else None
                for i, cells in enumerate(values, 1):
                    # Columns (including units and phases) are stored once on the parent system.
                    cat.observation("nist", release, dataset, i, r["prp"], cells, None, None)
                    if size == 1 and melt_col is not None:
                        add_melting(compound, cells[melt_col][0])
        return release, coverage


def import_cemp(cat, folder):
    release = cemp.RELEASE
    systems = {}
    for r in worksheet(folder / cemp.PURE):
        key = ("cemp_pure", release, r["graph_id"])
        compound = cat.component(key, r["Name"], r.get("Formula"), pure=True,
                                 smiles=r.get("SMILES") if r.get("Review_Status") in {"accepted_best", "verified"} else "")
        dataset = r["set_id"]
        if dataset not in systems:
            cat.system(key[0], release, dataset, [key], {"reference": r.get("Reference")})
        if systems.setdefault(dataset, key) != key:
            raise ValueError(f"Multiple compounds in CEMP pure dataset {dataset}")
        value, unit = r.get("Property_Value"), r.get("Property_Unit")
        cat.observation(key[0], release, dataset, r["observation_id"], r["Property_Name"], value, unit, r)
        if r["Property_Name"] == MELTING and unit == "K":
            add_melting(compound, value)

    source = "cemp_mixture"
    with ZipFile(folder / cemp.MIXTURES) as archive:
        for r in csv_rows(archive, "dataset_component.csv"):
            if r["set_id"]:
                cat.component((source, release, r["graph_id"]), r["name"], r["formula_text"])
        for r in csv_rows(archive, "compound.csv"):
            key = (source, release, r["graph_id"])
            if key in cat.compounds and r["review_status"] in {"accepted_best", "verified"}:
                cat.component(key, r["name"], r["formula_text"], smiles=r["selected_smiles"])
        mixture_sets = {}
        for r in csv_rows(archive, "set_manifest.csv"):
            keys = [(source, release, gid) for gid in json.loads(r["component_graph_ids_json"])]
            if len(keys) != int(r["ncmp"]) or any(k not in cat.compounds for k in keys):
                raise ValueError(f"Invalid CEMP system {r['set_id']}")
            cat.system(source, release, r["set_id"], keys, r)
            mixture_sets[r["set_id"]] = (r["system_id"], r["ncmp"])
        for r in csv_rows(archive, "property_observation.csv"):
            if mixture_sets[r["set_id"]] != (r["system_id"], r["ncmp"]):
                raise ValueError(f"Unlinked CEMP observation {r['observation_id']}")
            cat.observation(source, release, r["set_id"], r["observation_id"], r["property_name"],
                            r["property_value_text"], r["property_unit"], r)


def write_structures(stage, compounds, cutoff, override_path):
    pairs = defaultdict(list)
    melting = defaultdict(set)
    statuses = Counter()
    drawings = defaultdict(set)
    for (source, release, gid), comp in compounds.items():
        if source == "nist":
            drawings[comp.name].add(f"{ilthermo.BASE}/ilimage?key={gid}")
    with (stage / "compounds.csv").open("w", newline="") as catalog, (stage / "structure_review.csv").open("w", newline="") as issues:
        writer, review = csv.writer(catalog), csv.writer(issues)
        header = ["source", "release", "compound_id", "name", "formula", "status"]
        writer.writerow([*header, "cation", "anion", "pure_record", "normal_melting_K",
                         "CEMP_candidates_json", "OPSIN_status", "OPSIN_candidate"])
        review.writerow([*header, "CEMP_candidates_json", "OPSIN_status", "OPSIN_candidate", "nist_drawing"])
        for key, formula, status, ions, cemp_smiles, opsin_status, generated in resolve(compounds, override_path):
            comp = compounds[key]
            common = [*key, comp.name, formula, status]
            writer.writerow([*common, *ions, int(comp.pure), json.dumps(sorted(comp.melting)),
                             json.dumps(cemp_smiles), opsin_status, generated])
            statuses[status] += 1
            if all(ions):
                pairs[ions].append(key)
                melting[ions].update(comp.melting)
            if status == "disagreement":
                drawing = " ".join(sorted(drawings[comp.name]))
                review.writerow([*common, json.dumps(cemp_smiles), opsin_status, generated, drawing])
    def write_pairs(path, selected):
        with path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["smiles", "cation", "anion", "component_ids", "normal_melting_K"])
            for ions in selected:
                writer.writerow([".".join(ions), *ions, json.dumps(sorted(pairs[ions])), json.dumps(sorted(melting[ions]))])
    write_pairs(stage / "pairs.csv", sorted(pairs))
    if cutoff is not None:
        write_pairs(stage / f"melting_below_{cutoff:g}K.csv",
                    [p for p in sorted(pairs) if any(k < cutoff for k in melting[p])])
    return dict(source_compounds=len(compounds), statuses=statuses, unique_pairs=len(pairs),
                pairs_with_normal_melting=sum(bool(v) for v in melting.values()))


def process_ils(raw: Path = RAW_IL, out: Path = PROCESS_IL, melting_below_k=None, preview=0, override_path=OVERRIDES):
    if preview < 0 or (melting_below_k is not None and not (0 < melting_below_k < math.inf)):
        raise ValueError("Preview size must be nonnegative and melting cutoff must be positive and finite")
    releases = sorted(p for p in (raw / "ilthermo").glob("????-??-??") if p.is_dir())
    if not releases:
        raise FileNotFoundError(f"Run get_ils.py to populate {raw}")
    archive = releases[-1] / (f"preview_{preview}.sqlite" if preview else "ilthermo.sqlite")
    if not archive.is_file():
        raise FileNotFoundError(archive)
    if preview:
        out = out.parents[1] / "previews" / f"nist_{preview}" / "process" / "IL"
    with published_directory(out) as stage:
        with gzip.open(stage / "systems.jsonl.gz", "wt", compresslevel=3) as systems, gzip.open(
                stage / "observations.jsonl.gz", "wt", compresslevel=3) as observations:
            cat = Catalogue(systems, observations)
            release, coverage = import_nist(cat, archive, preview)
            import_cemp(cat, raw / "cemp" / cemp.RELEASE)
        summary = write_structures(stage, cat.compounds, melting_below_k, override_path)
        summary.update(cat.counts, nist_release=release, nist_coverage=coverage, cemp_snapshot=cemp.RELEASE)
        (stage / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return out
