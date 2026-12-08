"""Build 2D graph tensors from the filtered PubChem ions: the pretraining set.

Reads data/process/pubchem/<level>/ (optimil2.data.process.filtration) and
writes data/build/pubchem/<level>/:

    train.pt, val.pt   dict of three tensors, "x": uint8 (M, n_max),
                       "e": uint8 (M, n_max, n_max) and "sign": int8 (M,)
    vocab.json         class numbering and n_max (molgraph.Vocab)
    stats.json         rows kept and dropped, split sizes, class frequencies,
                       the class marginals of the train split, and how this
                       vocabulary relates to the real ILs' one
    ions.csv           one row per kept ion: split, row in that split's
                       tensors, sign, kind of charge and SMILES
    dropped.csv        one row per dropped ion, with the reason

The format is the one in molgraph.py: atoms are heavy atoms, an atom class is
an (element, formal charge) pair, bonds are Kekule. A single ion is a graph
with one connected component, where an IL is a graph with two
(molgraph.Ion against molgraph.IL).

Decisions made here:

- ONE set for both signs, not one per sign, with the sign stored alongside
  each graph so the model can be told which to make. Chains, rings and bond
  geometry are the same chemistry either way, and anions have by far the
  least real data to fine-tune on, so they gain most from sharing. See
  docs/ideas.md, "One model for both signs".
- n_max is the largest ion in the set, so it follows the size caps that
  filtration.py read off the real ILs rather than repeating them.
- The ATOM AND BOND CLASSES ARE NUMBERED AS THE REAL ILs NUMBER THEM
  (il_graphs.derive_vocab), with the classes only PubChem has appended after
  them, most widespread first. So this vocabulary covers the real ILs' one
  with the same indices (`Vocab.covers`, asserted below), which is what lets
  a model pretrained here be fine-tuned on the IL pair graphs without
  renumbering its embedding tables. Pairs need a larger n_max than single
  ions; `Vocab.with_n_max` changes that without touching the numbering.
- The split is random over ions, drawn separately per sign so both splits
  hold both signs. It is only for watching pretraining; the split that
  matters for the project's claims is the held-out IL cations, and
  filtration.py has already removed those from this set.
- Storage is plain dense tensors, as for the IL graphs. The (n_max, n_max)
  bond matrix dominates: about 1.5 kB per ion, so roughly 1.8 GB for the
  1.2 M ions of the broad level. The arrays are filled in place rather than
  stacked from a list, which would double that at peak.
- Encoding runs in two parallel passes over the ions: the first measures
  them and decides the vocabulary, the second fills the tensors. Parsing
  twice is cheaper than holding 1.2 M RDKit molecules in memory.

Usage:
    python scripts/data/build_ion_graphs.py --strictness 0
"""

import csv
import gzip
import json
import multiprocessing
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, RDLogger

from optimil2.data.ions import anion_class, cation_class
from optimil2.data.process.filtration import PUBCHEM_IONS_DIR, strictness
from optimil2.data.build.il_graphs import derive_vocab
from optimil2.data.build.il_molecules import COLLECTED_ILS, SPLITS, MoleculeConfig, load_molecules
from optimil2.data.molgraph import BOND_TYPES, AtomClass, Rejected, Vocab, encode, read_ion
from optimil2.data.raw.download import sha256_of
from optimil2.data.publish import published_directory
from optimil2.paths import BUILD_DATA, display

ION_GRAPHS_DIR = BUILD_DATA / "pubchem"
CHUNK = 5_000


# ---------- pass 1: measure every ion ----------

def _measure_chunk(smiles_list: list[str]) -> list[tuple]:
    """Per ion: (reason or None, sign, num_atoms, atom class counts, bond name counts)."""
    RDLogger.DisableLog("rdApp.*")
    out = []
    for smiles in smiles_list:
        try:
            ion = read_ion(smiles)
        except Rejected as rejected:
            out.append((str(rejected), 0, 0, (), ()))
            continue
        atoms = Counter((a.symbol, a.charge) for a in ion.atom_classes())
        bonds = Counter(ion.bond_names())
        mol = Chem.MolFromSmiles(smiles)
        kind = cation_class(mol) if ion.sign == 1 else anion_class(mol)
        out.append((None, ion.sign, ion.num_atoms, tuple(atoms.items()), tuple(bonds.items()), kind))
    return out


# ---------- pass 2: fill the tensors ----------

_vocab: Vocab | None = None


def _init_encode(vocab_json: dict) -> None:
    global _vocab
    RDLogger.DisableLog("rdApp.*")
    _vocab = Vocab.from_json(vocab_json)


def _encode_chunk(smiles_list: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(x, e, ok) for one chunk. ok is False where the ion failed, and its rows are left empty."""
    assert _vocab is not None
    n_max = _vocab.n_max
    x = np.zeros((len(smiles_list), n_max), dtype=np.uint8)
    e = np.zeros((len(smiles_list), n_max, n_max), dtype=np.uint8)
    ok = np.zeros(len(smiles_list), dtype=bool)
    for index, smiles in enumerate(smiles_list):
        try:
            ion = read_ion(smiles)
            x[index], e[index] = encode(ion, _vocab)
        except (Rejected, ValueError, KeyError):
            continue
        ok[index] = True
    return x, e, ok


# ---------- the builder ----------

def read_ion_table(path: Path) -> list[dict]:
    with gzip.open(path, "rt", newline="") as file:
        return list(csv.DictReader(file))


def class_marginals(tensors: dict[str, torch.Tensor], vocab: Vocab) -> dict[str, list[float]]:
    """Share of each atom class over all slots, and of each bond class over all slot pairs."""
    rows, cols = torch.triu_indices(vocab.n_max, vocab.n_max, offset=1)
    atom = torch.zeros(vocab.num_atom_classes, dtype=torch.float64)
    bond = torch.zeros(vocab.num_bond_classes, dtype=torch.float64)
    for start in range(0, len(tensors["x"]), 20_000):  # in blocks: the full bond matrix is large
        x = tensors["x"][start : start + 20_000]
        e = tensors["e"][start : start + 20_000]
        atom += torch.bincount(x.flatten().long(), minlength=vocab.num_atom_classes).double()
        bond += torch.bincount(e[:, rows, cols].flatten().long(), minlength=vocab.num_bond_classes).double()
    return {"atom": (atom / atom.sum()).tolist(), "bond": (bond / bond.sum()).tolist()}


def build_ion_graphs(
    level: int | str = 0,
    val_fraction: float = 0.01,
    seed: int = 0,
    include_il_classes: bool = True,
    verify_sample: int = 20_000,
    config: MoleculeConfig = MoleculeConfig(),
    il_source: Path = COLLECTED_ILS,
    ions: Path | None = None,
    out: Path | None = None,
    processes: int | None = None,
) -> Path:
    """Encode the filtered ions of one strictness level and return the output folder."""
    RDLogger.DisableLog("rdApp.*")
    rule = strictness(level)
    ions = ions or PUBCHEM_IONS_DIR / rule.name
    out = out or ION_GRAPHS_DIR / rule.name
    destination = out
    with published_directory(destination) as out:
        processes = processes or int(os.environ.get("SLURM_CPUS_PER_TASK") or max(1, (os.cpu_count() or 2) - 1))

        filter_summary = json.loads((ions / "summary.json").read_text())
        if filter_summary.get("il_catalogue_sha256") != sha256_of(il_source):
            raise ValueError("IL catalogue changed. Rerun filter_ions.py before building ion graphs.")
        if filter_summary["molecule_config"] != vars(config):
            raise ValueError("The ion builder and filter must use the same IL split and geometry settings")
        rows = [
            {**row, "sign": sign}
            for name, sign in (("cations.csv.gz", +1), ("anions.csv.gz", -1))
            for row in read_ion_table(ions / name)
        ]
        if not rows:
            raise RuntimeError(f"no ions in {display(ions)}; run scripts/data/filter_ions.py first")
        smiles = [row["smiles"] for row in rows]
        print(f"[ion graphs] {len(rows):,} ions from {display(ions)} (strictness {rule.level}, {rule.name})")

        # ---- pass 1: measure, and decide the vocabulary ----
        started = time.time()
        measured: list[tuple] = []
        with multiprocessing.Pool(processes) as workers:
            for chunk in workers.imap(_measure_chunk, [smiles[i : i + CHUNK] for i in range(0, len(smiles), CHUNK)]):
                measured.extend(chunk)
        print(f"[ion graphs] measured in {time.time() - started:.0f} s on {processes} processes")

        dropped = [(row["smiles"], reason) for row, (reason, *_) in zip(rows, measured) if reason]
        keep = [(row, m) for row, m in zip(rows, measured) if m[0] is None]
        if not keep:
            raise RuntimeError("every ion was rejected")
        n_max = max(m[2] for _, m in keep)

        ions_with_class: Counter = Counter()
        atoms_with_class: Counter = Counter()
        bond_counts: Counter = Counter()
        for _, m in keep:
            for (symbol, charge), count in m[3]:
                ions_with_class[AtomClass(symbol, charge)] += 1
                atoms_with_class[AtomClass(symbol, charge)] += count
            for name, count in m[4]:
                bond_counts[name] += count

        # The real ILs' numbering first, so this vocabulary covers theirs index for index.
        il_vocab = derive_vocab(load_molecules(config, il_source).ils(), config.n_max) if include_il_classes else None
        ordered = list(il_vocab.atoms[1:]) if il_vocab else []
        ordered += sorted(
            (atom for atom in ions_with_class if atom not in set(ordered)),
            key=lambda atom: (-ions_with_class[atom], atom),
        )
        bonds = list(il_vocab.bonds[1:]) if il_vocab else []
        bonds += [name for name in BOND_TYPES if name in bond_counts and name not in bonds]
        vocab = Vocab(ordered, bonds, n_max)
        if il_vocab is not None and not vocab.covers(il_vocab.with_n_max(n_max)):
            raise RuntimeError("the ion vocabulary does not cover the IL vocabulary index for index")
        print(f"[ion graphs] n_max {n_max}; {vocab.num_atom_classes} atom classes, {vocab.num_bond_classes} bond classes")
        if il_vocab is not None:
            print(f"[ion graphs] the first {il_vocab.num_atom_classes} atom classes are the real ILs', in their order")

        # ---- split, separately per sign ----
        generator = np.random.default_rng(seed)
        assignment: list[str] = [""] * len(keep)
        for sign in (+1, -1):
            members = [i for i, (row, _) in enumerate(keep) if row["sign"] == sign]
            held = set(generator.choice(members, size=int(round(val_fraction * len(members))), replace=False).tolist())
            for i in members:
                assignment[i] = "val" if i in held else "train"

        # ---- pass 2: encode, straight into preallocated arrays ----
        started = time.time()
        order = {split: [i for i, name in enumerate(assignment) if name == split] for split in SPLITS}
        tensors: dict[str, dict[str, torch.Tensor]] = {}
        failures: list[tuple[str, str]] = []
        for split in SPLITS:
            indices = order[split]
            x = np.zeros((len(indices), n_max), dtype=np.uint8)
            e = np.zeros((len(indices), n_max, n_max), dtype=np.uint8)
            sign = np.array([keep[i][0]["sign"] for i in indices], dtype=np.int8)
            good = np.zeros(len(indices), dtype=bool)
            split_smiles = [keep[i][0]["smiles"] for i in indices]
            with multiprocessing.Pool(processes, initializer=_init_encode, initargs=(vocab.to_json(),)) as workers:
                at = 0
                for xs, es, ok in workers.imap(_encode_chunk, [split_smiles[i : i + CHUNK] for i in range(0, len(split_smiles), CHUNK)]):
                    x[at : at + len(ok)] = xs
                    e[at : at + len(ok)] = es
                    good[at : at + len(ok)] = ok
                    at += len(ok)
            failures += [(split_smiles[i], "encode_failed") for i in np.flatnonzero(~good).tolist()]
            x, e, sign = x[good], e[good], sign[good]
            tensors[split] = {"x": torch.from_numpy(x), "e": torch.from_numpy(e), "sign": torch.from_numpy(sign)}
            order[split] = [i for i, ok in zip(indices, good) if ok]
            print(f"[ion graphs] {split}: {len(x):,} graphs, {x.nbytes + e.nbytes:,} bytes")
        print(f"[ion graphs] encoded in {time.time() - started:.0f} s")
        dropped += failures

        for split in SPLITS:
            torch.save(tensors[split], out / f"{split}.pt")
        vocab.save(out / "vocab.json")

        with open(out / "ions.csv", "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["split", "row", "sign", "kind", "heavy_atoms", "smiles"])
            for split in SPLITS:
                for row_index, i in enumerate(order[split]):
                    row, m = keep[i]
                    writer.writerow([split, row_index, row["sign"], m[5], m[2], row["smiles"]])
        with open(out / "dropped.csv", "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["smiles", "reason"])
            writer.writerows(dropped)

        marginals = class_marginals(tensors["train"], vocab)
        missing = [label for label, p in zip(vocab.atom_labels(), marginals["atom"]) if p == 0]
        stats = {
            "source": display(ions),
            "strictness": {"level": rule.level, "name": rule.name},
            "config": {"val_fraction": val_fraction, "seed": seed, "include_il_classes": include_il_classes},
            "ions": {
                "read": len(rows),
                "kept": sum(len(order[split]) for split in SPLITS),
                "dropped": dict(Counter(reason for _, reason in dropped).most_common()),
            },
            "splits": {
                split: {
                    "ions": len(order[split]),
                    "cations": int((tensors[split]["sign"] > 0).sum()),
                    "anions": int((tensors[split]["sign"] < 0).sum()),
                }
                for split in SPLITS
            },
            "n_max": n_max,
            "atom_classes": [
                {
                    "index": vocab.atom_index(atom),
                    "label": atom.label,
                    "ions": ions_with_class[atom],
                    "atoms": atoms_with_class[atom],
                    "in_real_ils": bool(il_vocab and atom in set(il_vocab.atoms[1:])),
                }
                for atom in vocab.atoms[1:]
            ],
            "bond_classes": [
                {"index": vocab.bond_index(name), "label": name, "bonds": bond_counts[name]} for name in vocab.bonds[1:]
            ],
            "atom_classes_never_in_train": missing,
            "il_vocab": None
            if il_vocab is None
            else {
                "atom_classes": il_vocab.num_atom_classes,
                "bond_classes": il_vocab.num_bond_classes,
                "covered_with_same_indices": True,
                "note": "load with Vocab.load(...).with_n_max(n) to encode IL pairs against this numbering",
            },
            "train_marginals": marginals,
        }
        (out / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")

        checked = verify(out, sample=verify_sample)
        print(f"[ion graphs] verified {checked:,} saved graphs decode back to their SMILES")
        if missing:
            print(f"[ion graphs] warning: {len(missing)} atom classes never occur in the train split: {' '.join(missing)}")
        print(f"[ion graphs] saved to {display(out)}")
    return destination


def verify(folder: Path, sample: int = 20_000, seed: int = 0) -> int:
    """Check that saved graphs decode to the SMILES listed for them in ions.csv.

    `sample` graphs are drawn at random, or all of them when sample is 0.
    Raises RuntimeError on any mismatch. Returns how many were checked.
    """
    from optimil2.data.molgraph import decode_ion  # local: only needed here

    vocab = Vocab.load(folder / "vocab.json")
    tensors = {split: torch.load(folder / f"{split}.pt") for split in SPLITS}
    with open(folder / "ions.csv", newline="") as file:
        rows = list(csv.DictReader(file))
    if len(rows) != sum(len(t["x"]) for t in tensors.values()):
        raise RuntimeError("ions.csv and the tensors disagree on the number of ions")
    chosen = rows
    if sample and sample < len(rows):
        picks = np.random.default_rng(seed).choice(len(rows), size=sample, replace=False)
        chosen = [rows[i] for i in picks.tolist()]
    for row in chosen:
        graph = tensors[row["split"]]
        index = int(row["row"])
        ion = decode_ion(graph["x"][index], graph["e"][index], vocab)
        if ion is None or ion.smiles != row["smiles"]:
            raise RuntimeError(f"{row['split']} row {index} decodes to {ion and ion.smiles}, expected {row['smiles']}")
        if ion.sign != int(row["sign"]) or ion.sign != int(graph["sign"][index]):
            raise RuntimeError(f"{row['split']} row {index} has sign {ion.sign}, expected {row['sign']}")
    return len(chosen)
