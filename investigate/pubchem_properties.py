"""What does PubChem record for its salts besides the structure?

Question: pubchem_extract.py found about 247k salts in PubChem made of an
organic cation with a permanent charge and a -1 anion. A structure does not
say whether the salt melts below 100 °C, or whether anyone made it. What else
does PubChem hold for these salts?

  1. Measured properties. PubChem lists every compound that has a measured
     melting point (and physical description, density, viscosity). How many
     of those compounds are such salts, and how many melt below 100 °C?
  2. Evidence that the salt exists. For a random sample of the salts: how
     many are sold by a chemical vendor, named in a patent, or named in a
     paper?
  3. How close are the sampled cations to known IL cations, and which kinds
     of anion come with them?

"Salt" here means exactly one +1 ion and one -1 ion, the cation containing
carbon; neutral extras such as water are ignored. "Permanent charge" is every
cation class in optimil2.data.processing.ions except protonated and other.

Reads CID-SMILES.gz, which pubchem_extract.py downloads. The property lists
(about 220 MB) and the sample's records are downloaded from PubChem once to
data/investigate/pubchem_properties/.

Usage:
    python investigate/pubchem_extract.py      # once, for CID-SMILES.gz
    python investigate/pubchem_properties.py   # about 10 minutes the first time, 2 after

Prints the counts and writes them to
data/investigate/pubchem_properties/summary.json.
"""

import csv
import json
import random
import re
import statistics
import subprocess
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

from optimil2.data.processing.il_molecules import load_molecules
from optimil2.data.processing.ions import OTHER, PROTONATED, anion_class, cation_class, text_charge
from optimil2.data.processing.molgraph import read_mol
from optimil2.data.raw.ilgen import ILGEN_DIR
from optimil2.paths import DATA

CACHE = DATA / "investigate" / "pubchem_properties"
SMILES_FILE = DATA / "investigate" / "pubchem_extract" / "CID-SMILES.gz"
ANNOTATIONS = "https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/annotations/heading/JSON"
PROPERTIES = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/property/PatentCount,LiteratureCount,SourceCategories/JSON"
HEADINGS = ("Melting Point", "Physical Description", "Density", "Viscosity")
ILGEN_MELTING = (("il_melting_points.csv", "Melting point (K)"), ("general_melting_points.csv", "mpK"))

CANDIDATES = 40_000  # multi-species charged compounds drawn at random; about 1 in 8 is a salt with a permanent-charge cation
PAUSE = 0.25  # seconds between requests; PubChem allows 5 per second
BINS = ((0.7, 1.01), (0.5, 0.7), (0.3, 0.5), (0.0, 0.3))

# A temperature or a range of two, then its unit: "5.5 °C", "307 to 309 °F", "146-148 deg C", "> 300 °C".
TEMPERATURE = re.compile(
    r"(?<![\w.])(-?\d+(?:\.\d+)?)"
    r"(?:\s*(?:-|–|to)\s*(-?\d+(?:\.\d+)?))?"
    r"\s*(?:°|º|deg\.?|degrees?)?\s*(C|F|K)\b"
)

_generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


# ---------- PubChem's property lists ----------

def fetch(url: str, dest) -> None:
    """Download url to dest unless it is already there."""
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(url, timeout=300) as response:
        partial.write_bytes(response.read())
    partial.replace(dest)
    time.sleep(PAUSE)


def annotations(heading: str) -> dict[int, list[str]]:
    """CID -> every value PubChem lists for it under one property heading."""
    folder = CACHE / "annotations" / heading.replace(" ", "_")
    values = defaultdict(list)
    page, pages = 1, 1
    while page <= pages:
        dest = folder / f"page_{page}.json"
        query = urllib.parse.urlencode({"heading": heading, "heading_type": "Compound", "page": page})
        fetch(f"{ANNOTATIONS}?{query}", dest)
        body = json.loads(dest.read_text())["Annotations"]
        pages = body["TotalPages"]
        for annotation in body["Annotation"]:
            texts = []
            for item in annotation.get("Data", []):
                value = item.get("Value", {})
                texts += [part["String"] for part in value.get("StringWithMarkup", []) if "String" in part]
                texts += [f"{number} {value.get('Unit', '')}" for number in value.get("Number", [])]
            for cid in annotation.get("LinkedRecords", {}).get("CID", []):
                values[cid] += texts
        page += 1
    return values


def celsius(text: str) -> float | None:
    """The first temperature in a melting-point note, in °C; a range gives its middle."""
    match = TEMPERATURE.search(text)
    if match is None:
        return None
    low, high, unit = match.groups()
    value = (float(low) + float(high)) / 2 if high else float(low)
    if unit == "F":
        return (value - 32) / 1.8
    if unit == "K":
        return value - 273.15
    return value


# ---------- reading the salts ----------

def scan(wanted: set[int]) -> tuple[dict[int, bytes], list[tuple[int, bytes]]]:
    """One pass over PubChem: the SMILES of the wanted CIDs, and a random draw of multi-species charged compounds."""
    found: dict[int, bytes] = {}
    drawn: list[tuple[int, bytes]] = []
    rng = random.Random(0)
    seen = 0
    reader = subprocess.Popen(["gzip", "-dc", str(SMILES_FILE)], stdout=subprocess.PIPE, bufsize=1 << 24)
    for line in reader.stdout:
        cid_text, _, smiles = line.rstrip(b"\n").partition(b"\t")
        cid = int(cid_text)
        if cid in wanted:
            found[cid] = smiles
        if b"." in smiles and b"+" in smiles and b"-" in smiles:
            seen += 1
            if len(drawn) < CANDIDATES:
                drawn.append((cid, smiles))
            elif (slot := rng.randrange(seen)) < CANDIDATES:
                drawn[slot] = (cid, smiles)
    reader.wait()
    return found, drawn


def salt(smiles: bytes) -> tuple[str, str, str, str] | None:
    """(cation, anion, cation class, anion class) if the compound is a salt as defined in the module docstring."""
    if sorted(q for q in map(text_charge, smiles.split(b".")) if q) != [-1, 1]:
        return None  # checked in the text first: RDKit hangs on some large multiply charged cages
    mol = read_mol(smiles.decode())
    if mol is None:
        return None
    charged = [(f, Chem.GetFormalCharge(f)) for f in Chem.GetMolFrags(mol, asMols=True)]
    charged = [(f, q) for f, q in charged if q]
    if sorted(q for _, q in charged) != [-1, 1]:
        return None
    cation = next(f for f, q in charged if q > 0)
    anion = next(f for f, q in charged if q < 0)
    if not any(atom.GetSymbol() == "C" for atom in cation.GetAtoms()):
        return None
    return Chem.MolToSmiles(cation), Chem.MolToSmiles(anion), cation_class(cation), anion_class(anion)


def is_permanent(row: tuple) -> bool:
    return row[2] not in (PROTONATED, OTHER)


def ilgen_measured() -> set[tuple[str, str]]:
    """The salts that already have a melting point in ILGen's files."""
    pairs = set()
    for name, _ in ILGEN_MELTING:
        with open(ILGEN_DIR / name, newline="") as file:
            for row in csv.DictReader(file):
                found = salt(row["smiles"].encode())
                if found is not None:
                    pairs.add(found[:2])
    return pairs


# ---------- the questions ----------

def measured_properties(listed: dict[str, dict[int, list[str]]], salts: dict[int, tuple]) -> dict:
    """Question 1: how many of the compounds with a measured property are salts."""
    result = {}
    print("\nCompounds for which PubChem lists a measured property, and how many are salts:")
    print(f"  {'':24s} {'compounds':>10s} {'salts':>8s} {'permanent-charge cation':>25s}")
    for heading, values in listed.items():
        in_salts = [cid for cid in values if cid in salts]
        permanent = {salts[cid][:2] for cid in in_salts if is_permanent(salts[cid])}
        result[heading] = {
            "compounds": len(values),
            "salts": len({salts[cid][:2] for cid in in_salts}),
            "salts_with_permanent_cation": len(permanent),
        }
        print(f"  {heading:24s} {len(values):>10,} {result[heading]['salts']:>8,} {len(permanent):>25,}")
    return result


def melting_points(values: dict[int, list[str]], salts: dict[int, tuple]) -> dict:
    """Question 1, melting point in detail: how many salts melt below 100 °C, and how many are new to us."""
    by_pair = defaultdict(list)
    unparsed = []
    for cid, texts in values.items():
        if cid not in salts:
            continue
        parsed = [c for c in map(celsius, texts) if c is not None]
        if parsed:
            by_pair[salts[cid]].append(statistics.median(parsed))
        else:
            unparsed += texts
    known = ilgen_measured()
    result = {"notes_without_a_temperature": unparsed[:20]}
    print("\nSalts with a melting point in PubChem:")
    print(f"  {'':34s} {'salts':>7s} {'< 100 °C':>9s} {'< 25 °C':>8s} {'not in ILGen files':>19s} {'of those < 100 °C':>18s}")
    for label, keep in (("any carbon-containing cation", lambda row: True), ("permanent-charge cation", is_permanent)):
        rows = {row: statistics.median(v) for row, v in by_pair.items() if keep(row)}
        new = {row: c for row, c in rows.items() if row[:2] not in known}
        counts = {
            "salts": len(rows),
            "below_100C": sum(c < 100 for c in rows.values()),
            "below_25C": sum(c < 25 for c in rows.values()),
            "not_in_ilgen_files": len(new),
            "not_in_ilgen_files_below_100C": sum(c < 100 for c in new.values()),
        }
        result[label] = counts
        print(f"  {label:34s} {counts['salts']:>7,} {counts['below_100C']:>9,} {counts['below_25C']:>8,} {len(new):>19,} {counts['not_in_ilgen_files_below_100C']:>18,}")
    kinds = Counter(row[3] for row in by_pair if is_permanent(row))
    result["permanent_anion_kinds"] = dict(kinds.most_common())
    print(f"  anions of the permanent-charge ones: {', '.join(f'{kind} {n}' for kind, n in kinds.most_common(6))}")
    return result


def record_properties(cids: list[int]) -> dict[int, dict]:
    """Patent count, paper count and source categories for each CID."""
    dest = CACHE / "sample_records.json"
    if dest.exists():
        cached = {int(cid): row for cid, row in json.loads(dest.read_text()).items()}
        if set(cids) <= set(cached):
            return cached
    rows = {}
    for start in range(0, len(cids), 100):
        data = urllib.parse.urlencode({"cid": ",".join(map(str, cids[start : start + 100]))}).encode()
        with urllib.request.urlopen(urllib.request.Request(PROPERTIES, data=data), timeout=120) as response:
            for row in json.load(response)["PropertyTable"]["Properties"]:
                rows[row["CID"]] = row
        time.sleep(PAUSE)
    dest.write_text(json.dumps(rows))
    return rows


def evidence(sample: dict[int, tuple]) -> dict:
    """Question 2: is there a sign that somebody made or sold the salt?"""
    records = record_properties(sorted(sample))
    result = {}
    groups = (
        ("all", lambda row: True),
        ("halide anion", lambda row: row[3] == "halide"),
        ("other anion", lambda row: row[3] != "halide"),
    )
    print(f"\nRandom sample of PubChem salts with a permanent-charge cation ({len(sample):,} records):")
    print(f"  {'':14s} {'records':>8s} {'vendor':>8s} {'patent':>8s} {'paper':>8s} {'none of these':>14s}")
    for label, keep in groups:
        cids = [cid for cid, row in sample.items() if keep(row) and cid in records]
        vendor = sum("Chemical Vendors" in records[cid].get("SourceCategories", "") for cid in cids)
        patent = sum(records[cid].get("PatentCount", 0) > 0 for cid in cids)
        paper = sum(records[cid].get("LiteratureCount", 0) > 0 for cid in cids)
        none = sum(
            "Chemical Vendors" not in records[cid].get("SourceCategories", "")
            and not records[cid].get("PatentCount", 0)
            and not records[cid].get("LiteratureCount", 0)
            for cid in cids
        )
        result[label] = {"records": len(cids), "vendor": vendor, "patent": patent, "paper": paper, "none": none}
        shares = "".join(f"{100 * n / len(cids):>7.0f}%" for n in (vendor, patent, paper))
        print(f"  {label:14s} {len(cids):>8,} {shares} {100 * none / len(cids):>13.0f}%")
    return result


def resemblance(sample: dict[int, tuple]) -> dict:
    """Question 3: how close the sampled cations are to known IL cations, and the kinds of anion."""
    ils = load_molecules().ils()
    known = sorted({il.cation for il in ils})
    known_fps = [_generator.GetFingerprint(Chem.MolFromSmiles(s)) for s in known]
    known_set = set(known)
    pairs = {row[:2]: row for row in sample.values()}
    nearest = {}
    groups = Counter()
    for cation, _ in pairs:
        if cation in known_set:
            groups["is a known IL cation"] += 1
            continue
        if cation not in nearest:
            fp = _generator.GetFingerprint(Chem.MolFromSmiles(cation))
            nearest[cation] = max(DataStructs.BulkTanimotoSimilarity(fp, known_fps))
        for low, high in BINS:
            if low <= nearest[cation] < high:
                groups[f"nearest known IL cation {low:.1f}-{min(high, 1.0):.1f}"] += 1
    kinds = Counter(row[3] for row in pairs.values())
    print(f"\nThe sampled salts ({len(pairs):,} distinct) by the cation's similarity to known IL cations:")
    for name, count in groups.most_common():
        print(f"  {name:40s} {count:>6,}  {100 * count / len(pairs):5.1f}%")
    print("By kind of anion:")
    for name, count in kinds.most_common():
        print(f"  {name:40s} {count:>6,}  {100 * count / len(pairs):5.1f}%")
    return {"distinct_salts": len(pairs), "cation_similarity": dict(groups), "anion_kinds": dict(kinds.most_common())}


def main() -> None:
    RDLogger.DisableLog("rdApp.*")
    listed = {heading: annotations(heading) for heading in HEADINGS}
    wanted = set().union(*listed.values())
    print(f"PubChem lists a measured property under {', '.join(HEADINGS)} for {len(wanted):,} compounds")

    started = time.time()
    found, drawn = scan(wanted)
    print(f"Read PubChem in {time.time() - started:.0f} s")
    salts = {cid: row for cid, smiles in found.items() if (row := salt(smiles)) is not None}
    sample = {cid: row for cid, smiles in drawn if (row := salt(smiles)) is not None and is_permanent(row)}

    summary = {
        "measured_properties": measured_properties(listed, salts),
        "melting_points": melting_points(listed["Melting Point"], salts),
        "evidence": evidence(sample),
        "sample": resemblance(sample),
    }
    (CACHE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved to {CACHE / 'summary.json'}")


if __name__ == "__main__":
    main()
