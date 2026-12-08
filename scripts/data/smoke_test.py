"""Check the pretraining data pipeline end to end on a handful of ions.

Usage:
    python scripts/data/smoke_test.py

Exercises the real functions, not copies of them, on a synthetic ion
inventory of about thirty ions in a temporary folder: the filter rules at
three strictness levels, the single-ion graph encoder, the vocabulary
agreement with the IL pair graphs, and the decode-back check. Takes a few
seconds and writes nothing outside the temporary folder.

It uses the resolved NIST catalogue for the filter reference.

This is a wiring check, not a test of the chemistry: it says the pipeline
runs and round-trips, not that the counts are right. The counts come out of
the real run, in summary.json and stats.json.
"""

import gzip
import tempfile
from pathlib import Path

import torch

from optimil2.data.process.filtration import PUBCHEM_IONS_DIR, filter_ions, strictness
from optimil2.data.build.il_graphs import IL_GRAPHS_DIR, derive_vocab
from optimil2.data.build.il_molecules import COLLECTED_ILS, MoleculeConfig, load_molecules
from optimil2.data.build.ion_graphs import build_ion_graphs
from optimil2.data.molgraph import Vocab, decode_ion
from optimil2.data.process.pubchem import describe, write_ions, write_pairs

# A spread of real IL chemistry plus the cases the rules exist to remove.
CATIONS = [
    "CCCCn1cc[n+](C)c1",  # BMIM, the commonest IL cation
    "CCn1cc[n+](C)c1",  # EMIM
    "CCCC[N+](CCCC)(CCCC)CCCC",  # tetrabutylammonium
    "CCCC[P+](CCCC)(CCCC)CCCC",  # tetrabutylphosphonium
    "c1cc[n+](C)cc1",  # N-methylpyridinium
    "CC[NH+](CC)CC",  # protonated, small: kept
    "C[NH+](C)CCCCCCCCCCCCCCCCCCCCCCCCCC",  # protonated, too big: dropped by the protonated cap
    "[Na+]",  # no carbon: dropped
    "CC[Si+](CC)CC",  # silicon, not an element of the real ILs: dropped
]
ANIONS = [
    "F[B-](F)(F)F",  # BF4
    "F[P-](F)(F)(F)(F)F",  # PF6
    "[Cl-]",
    "[Br-]",
    "O=S(=O)([N-]S(=O)(=O)C(F)(F)F)C(F)(F)F",  # NTf2
    "CC(=O)[O-]",  # acetate
    "O=S(=O)([O-])C(F)(F)F",  # triflate
    "[O-]c1ccccc1",  # phenolate
    "F[As-](F)(F)(F)(F)F",  # arsenic: dropped by the element rule
]


def fake_inventory(folder: Path) -> Path:
    """Write the three tables process/pubchem.py produces, for the ions above."""
    folder.mkdir(parents=True, exist_ok=True)
    rows = {}
    for smiles_list, sign, name, occurs in (
        (CATIONS, +1, "cations.csv.gz", ("alone", "in_salt")),
        (ANIONS, -1, "anions.csv.gz", ("alone", "with_organic_cation", "with_permanent_cation", "with_inorganic_cation")),
    ):
        measured = describe((([s.encode() for s in smiles_list]), sign))
        kept = {row[0]: row for row in measured if row is not None}
        rows[sign] = kept
        # Every ion is "alone"; only the first four anions ever served as a counter-ion,
        # so strictness 1 has something to remove.
        counterions = set(list(kept)[:4])
        where = {column: (set(kept) if column == "alone" else counterions) for column in occurs}
        write_ions(folder / name, kept, {s: 1 for s in kept}, where)
    write_pairs(
        folder / "pairs.csv.gz",
        {(c, a) for c in list(rows[+1])[:3] for a in list(rows[-1])[:3]},
    )
    print(f"[smoke] inventory of {len(rows[+1])} cations and {len(rows[-1])} anions")
    return folder


def main() -> None:
    if not COLLECTED_ILS.exists():
        raise FileNotFoundError(f"Missing {COLLECTED_ILS}. Run get_ils.py and process_ils.py first.")

    config = MoleculeConfig()
    with tempfile.TemporaryDirectory(prefix="optimil2-smoke-") as temporary:
        root = Path(temporary)
        inventory = fake_inventory(root / "inventory")

        for level in (0, 1, 2, 3):
            rule = strictness(level)
            print(f"\n[smoke] ---- strictness {rule.level} ({rule.name}) ----")
            ions = filter_ions(
                level=level,
                similarity=0.2,
                inventory=inventory,
                out=root / "filtered" / rule.name,
                processes=2,
            )
            graphs = build_ion_graphs(
                level=level,
                val_fraction=0.2,
                ions=ions,
                out=root / "graphs" / rule.name,
                verify_sample=0,  # check every graph: there are only a few
                processes=2,
            )

            train = torch.load(graphs / "train.pt")
            vocab = Vocab.load(graphs / "vocab.json")
            assert train["x"].shape[1] == vocab.n_max, "x width must be n_max"
            assert train["e"].shape[1:] == (vocab.n_max, vocab.n_max), "e must be n_max by n_max"
            assert len(train["sign"]) == len(train["x"]), "one sign per graph"
            assert set(train["sign"].tolist()) <= {1, -1}, "signs must be +1 or -1"
            assert (train["e"] == train["e"].transpose(1, 2)).all(), "bond matrix must be symmetric"
            assert (train["e"].diagonal(dim1=1, dim2=2) == 0).all(), "no self bonds"

            # The numbering must cover the IL pair graphs' numbering index for index,
            # or pretrained embeddings cannot be reused for fine-tuning.
            il_vocab = derive_vocab(load_molecules(config).ils(), config.n_max)
            assert vocab.covers(il_vocab.with_n_max(vocab.n_max)), "ion vocab must cover the IL vocab"

            # And a decoded graph must come back as the ion it was built from.
            with open(graphs / "ions.csv") as file:
                header = file.readline().strip().split(",")
                first = dict(zip(header, file.readline().strip().split(",")))
            split = torch.load(graphs / f"{first['split']}.pt")
            index = int(first["row"])
            back = decode_ion(split["x"][index], split["e"][index], vocab)
            assert back is not None and back.smiles == first["smiles"], f"{first['smiles']} did not round-trip"
            print(f"[smoke] {len(train['x'])} train graphs, n_max {vocab.n_max}, "
                  f"{vocab.num_atom_classes} atom classes; {first['smiles']} round-trips")

    print("\n[smoke] the pipeline runs and round-trips at every level")
    print(f"[smoke] a real run writes to {PUBCHEM_IONS_DIR} and the IL graphs to {IL_GRAPHS_DIR}")


if __name__ == "__main__":
    main()
