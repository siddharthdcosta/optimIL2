"""Salts as two padded ion blocks: the tensors that move between the data, the flow and the network.

A salt is a cation block and an anion block. A block is one ion as a dense
heavy-atom graph: an atom class per slot and a bond class per pair of slots
inside the block. There are no labels between blocks, so a pair of ions is
stored as two rows of the same tensors, linked by `partner`:

    atoms    (M, N)      atom class of each slot, PAD beyond the ion's size
    bonds    (M, N, N)   bond class of each slot pair, symmetric
    size     (M,)        heavy atoms of the ion
    sign     (M,)        +1 for a cation, -1 for an anion
    partner  (M,)        row of the salt's other ion, or -1 for an ion on its own

M counts ions, not salts: a batch of B salts has M = 2B rows, cation then
anion, and a batch of lone ions has M = B. The network treats every row as
its own sequence, which is what makes attention block-diagonal, and reads
`partner` only inside the exchange (modules/ion_heads.py).

Decisions:
- PAD is a batching device only. N is the largest ion of the batch, not a
  fixed width, so a batch of small ions costs what small ions cost. PAD
  slots are excluded from attention, losses and counts, and are never
  predicted: the size of an ion is drawn before sampling starts.
- Ions are stored once each. `Salts` holds a table of distinct ions and two
  index lists, so the real ILs (a few thousand ions in thousands of pairs)
  can be sampled per pair or per distinct ion from the same tensors.
- Batches group ions of similar size. The cost of a batch grows with N
  squared, and PubChem ions run from 1 to 38 heavy atoms. The grouping is a
  function of the seed alone, so every model compared sees the same batches.
"""

import csv
import gzip
import multiprocessing
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, RDLogger
from torch import Tensor

from optimil2.data.build.il_molecules import read_table
from optimil2.data.molgraph import EMPTY, Rejected, Vocab, encode, ion_from_mol, read_ion
from optimil2.data.molgraph import decode as decode_graph

PAD = EMPTY  # atom class of a slot beyond the ion's size
HALIDES = ("[F-]", "[Cl-]", "[Br-]", "[I-]")


class _Slots:
    """Which slots and slot pairs of a batch are real. Shared by Batch and State."""

    size: Tensor
    atoms: Tensor

    @property
    def mask(self) -> Tensor:
        """(M, N) bool: slots that hold an atom."""
        return torch.arange(self.atoms.shape[1], device=self.size.device) < self.size[:, None]

    @property
    def pairs(self) -> Tensor:
        """(M, N, N) bool: unordered pairs of real slots, each once (i < j)."""
        mask = self.mask
        upper = torch.ones(mask.shape[1], mask.shape[1], dtype=torch.bool, device=mask.device).triu(1)
        return mask[:, :, None] & mask[:, None, :] & upper


@dataclass
class Batch(_Slots):
    """Clean ions. `key` names each ion for keyed randomness: 2 x example, plus 1 for the anion of a salt."""

    atoms: Tensor
    bonds: Tensor
    size: Tensor
    sign: Tensor
    partner: Tensor
    key: Tensor

    def __len__(self) -> int:
        return len(self.size)


@dataclass
class State(_Slots):
    """Partly revealed ions, as the network sees them.

    Hidden atoms hold the MASK symbol (index num_atom_classes) and hidden
    bonds the bond MASK symbol (index num_bond_classes). `time` is each
    ion's clock: the share of its labels revealed in expectation, 0 for
    fully hidden and 1 for complete. The network reads it only when
    Config.clock_inputs is on.
    """

    atoms: Tensor
    bonds: Tensor
    size: Tensor
    sign: Tensor
    partner: Tensor
    time: Tensor


@dataclass
class Ions:
    """A table of ions, one row each, at a common width W."""

    atoms: Tensor  # (M, W) uint8
    bonds: Tensor  # (M, W, W) uint8
    sign: Tensor  # (M,) int8
    smiles: list[str] | None = None

    def __post_init__(self) -> None:
        self.size = (self.atoms != PAD).sum(1)

    def __len__(self) -> int:
        return len(self.sign)

    def to(self, device: str | torch.device) -> "Ions":
        return Ions(self.atoms.to(device), self.bonds.to(device), self.sign.to(device), self.smiles)

    def take(self, rows: Tensor) -> "Ions":
        """The ions at `rows`, cut to the width of the largest of them."""
        width = int(self.size[rows].max())
        smiles = None if self.smiles is None else [self.smiles[i] for i in rows.tolist()]
        return Ions(self.atoms[rows, :width], self.bonds[rows, :width, :width], self.sign[rows], smiles)

    def gather(self, rows: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """(atoms, bonds, size, sign) of `rows` as int64 tensors for a batch, cut to its largest ion."""
        size = self.size[rows]
        width = int(size.max())
        return self.atoms[rows, :width].long(), self.bonds[rows, :width, :width].long(), size, self.sign[rows].long()


class LoneIons:
    """Single ions as a training source. Every ion is on its own: no partner, no exchange."""

    def __init__(self, ions: Ions, key_offset: int = 0):
        self.ions = ions
        self.key_offset = key_offset  # keeps keys apart when two sources feed one batch

    def __len__(self) -> int:
        return len(self.ions)

    @property
    def sizes(self) -> Tensor:
        return self.ions.size

    def batch(self, rows: Tensor) -> Batch:
        rows = rows.to(self.ions.sign.device)
        atoms, bonds, size, sign = self.ions.gather(rows)
        return Batch(atoms, bonds, size, sign, torch.full_like(rows, -1), 2 * rows + self.key_offset)


class Salts:
    """Ion pairs as a training source: two rows of a table of distinct ions per salt."""

    def __init__(self, ions: Ions, cation: Tensor, anion: Tensor):
        self.ions = ions
        self.cation = cation.to(ions.sign.device)  # (P,) row of each salt's cation in `ions`
        self.anion = anion.to(ions.sign.device)

    def __len__(self) -> int:
        return len(self.cation)

    @property
    def sizes(self) -> Tensor:
        """Size of the larger ion of each salt, which sets the width of a batch that holds it."""
        return torch.maximum(self.ions.size[self.cation], self.ions.size[self.anion])

    def to(self, device: str | torch.device) -> "Salts":
        return Salts(self.ions.to(device), self.cation, self.anion)

    def take(self, rows: Tensor) -> "Salts":
        """The salts at `rows`, over the same table of ions."""
        rows = rows.to(self.cation.device)
        return Salts(self.ions, self.cation[rows], self.anion[rows])

    def batch(self, rows: Tensor) -> Batch:
        """Salts `rows` as 2 x len(rows) ions: the cation of salt b at row 2b, its anion at row 2b + 1."""
        rows = rows.to(self.cation.device)
        ions = torch.stack([self.cation[rows], self.anion[rows]], 1).flatten()
        atoms, bonds, size, sign = self.ions.gather(ions)
        index = torch.arange(len(ions), device=ions.device)
        return Batch(atoms, bonds, size, sign, index ^ 1, 2 * rows.repeat_interleave(2) + (index & 1))

    def lone(self, key_offset: int = 1 << 40) -> LoneIons:
        """The distinct ions of these salts as a source of lone ions, each ion once however many salts hold it."""
        rows = torch.unique(torch.cat([self.cation, self.anion]))
        return LoneIons(self.ions.take(rows), key_offset)


def join(first: Batch, second: Batch) -> Batch:
    """One batch holding the ions of both, padded to the wider of the two."""
    width = max(first.atoms.shape[1], second.atoms.shape[1])

    def widen(batch: Batch) -> tuple[Tensor, Tensor]:
        extra = width - batch.atoms.shape[1]
        return (
            torch.nn.functional.pad(batch.atoms, (0, extra), value=PAD),
            torch.nn.functional.pad(batch.bonds, (0, extra, 0, extra), value=0),
        )

    (atoms_a, bonds_a), (atoms_b, bonds_b) = widen(first), widen(second)
    partner = torch.where(second.partner >= 0, second.partner + len(first), second.partner)
    return Batch(
        torch.cat([atoms_a, atoms_b]),
        torch.cat([bonds_a, bonds_b]),
        torch.cat([first.size, second.size]),
        torch.cat([first.sign, second.sign]),
        torch.cat([first.partner, partner]),
        torch.cat([first.key, second.key]),
    )


def epoch(sizes: Tensor, batch_size: int, seed: int, number: int, bucket: int = 32) -> Iterator[Tensor]:
    """Rows for each batch of one pass over a source, grouping similar sizes.

    The rows are shuffled, cut into chunks of `bucket` batches, sorted by
    size inside each chunk and cut into batches, and the batches are then
    shuffled. Everything follows from (seed, number), so two models trained
    with the same seed see the same batches in the same order.
    """
    generator = torch.Generator().manual_seed(seed * 1_000_003 + number)
    sizes = sizes.cpu()
    order = torch.randperm(len(sizes), generator=generator)
    batches: list[Tensor] = []
    for chunk in order.split(batch_size * bucket):
        chunk = chunk[sizes[chunk].argsort(stable=True)]
        batches += list(chunk.split(batch_size))
    for index in torch.randperm(len(batches), generator=generator).tolist():
        yield batches[index]


def load_ions(folder: Path, split: str) -> tuple[Ions, Vocab]:
    """One split of a single-ion build (data/build/pubchem/<level>/) and its class numbering."""
    tensors = torch.load(folder / f"{split}.pt")
    return Ions(tensors["x"], tensors["e"], tensors["sign"]), Vocab.load(folder / "vocab.json")


def check_numbering(vocab: Vocab, folder: Path) -> None:
    """Raise if the IL build in `folder` numbers its classes differently from `vocab`.

    A PubChem ion build takes its numbering from the IL collection it was
    filtered against (build_data.py --reference). Weights trained on it read
    another collection's graphs as the wrong atoms, without any error.
    """
    if not vocab.covers(Vocab.load(folder / "vocab.json")):
        raise ValueError(
            f"{folder} numbers its atom classes differently from the model. Pass the --source "
            "that the PubChem ions were filtered against (build_data.py --reference)."
        )


def load_salts(folder: Path, split: str) -> Salts:
    """One split of the real ILs (data/build/IL/graphs/), each graph cut into its cation and its anion.

    The IL graphs hold both ions in one set of slots, cation atoms first
    (data/molgraph.py). The cut is after the connected component of slot 0.
    The table of ions holds each distinct ion once, by its SMILES.
    """
    tensors = torch.load(folder / f"{split}.pt")
    x, e = tensors["x"], tensors["e"]
    rows = [row for row in read_table(folder) if row["split"] == split]
    if len(rows) != len(x):
        raise RuntimeError(f"molecules.csv and {split}.pt disagree on the number of ILs")
    reach = (e > 0) | torch.eye(x.shape[1], dtype=torch.bool)
    for _ in range(6):  # paths double each round: 2^6 = 64 bonds reaches across any ion
        reach = (reach.float() @ reach.float()) > 0
    cut = reach[:, 0].sum(1)
    total = (x != PAD).sum(1)
    if not all(bool(reach[i, 0, : cut[i]].all()) for i in range(len(x))):
        raise RuntimeError("cation atoms are not the first slots of every IL graph")

    index: dict[tuple[int, str], int] = {}
    blocks: list[tuple[Tensor, Tensor, int, str]] = []
    cation, anion = [], []
    for i, row in enumerate(rows):
        spans = ((0, int(cut[i]), +1, row["cation"]), (int(cut[i]), int(total[i]), -1, row["anion"]))
        for (start, stop, sign, smiles), member in zip(spans, (cation, anion)):
            if (sign, smiles) not in index:
                index[sign, smiles] = len(blocks)
                blocks.append((x[i, start:stop], e[i, start:stop, start:stop], sign, smiles))
            member.append(index[sign, smiles])
    width = max(len(atoms) for atoms, *_ in blocks)
    atoms = torch.full((len(blocks), width), PAD, dtype=torch.uint8)
    bonds = torch.zeros((len(blocks), width, width), dtype=torch.uint8)
    for i, (block_atoms, block_bonds, _, _) in enumerate(blocks):
        atoms[i, : len(block_atoms)] = block_atoms
        bonds[i, : len(block_atoms), : len(block_atoms)] = block_bonds
    sign = torch.tensor([block[2] for block in blocks], dtype=torch.int8)
    ions = Ions(atoms, bonds, sign, [block[3] for block in blocks])
    return Salts(ions, torch.tensor(cation), torch.tensor(anion))


def pubchem_salts(folder: Path, count: int, seed: int, non_halide_share: float = 0.5) -> list[tuple[str, str]]:
    """A fixed subset of the PubChem salts whose two ions both pass the filter (data/process/pubchem/<level>/).

    Sixty percent of those salts are halides. Drawn at random, the pairing
    stage would mostly see four anions, so `non_halide_share` of the subset
    is drawn from the salts with any other anion. Returns (cation, anion)
    SMILES, in a fixed order for a given seed.
    """
    with gzip.open(folder / "pairs.csv.gz", "rt", newline="") as file:
        pairs = [(row["cation"], row["anion"]) for row in csv.DictReader(file)]
    halide = [pair for pair in pairs if pair[1] in HALIDES]
    other = [pair for pair in pairs if pair[1] not in HALIDES]
    generator = np.random.default_rng(seed)
    wanted_other = min(len(other), int(round(count * non_halide_share)))
    wanted_halide = min(len(halide), count - wanted_other)
    chosen = [other[i] for i in generator.choice(len(other), wanted_other, replace=False)]
    chosen += [halide[i] for i in generator.choice(len(halide), wanted_halide, replace=False)]
    return [chosen[i] for i in generator.permutation(len(chosen))]


_vocab: Vocab | None = None


def _start_encoder(vocab_json: dict) -> None:
    global _vocab
    RDLogger.DisableLog("rdApp.*")
    _vocab = Vocab.from_json(vocab_json)


def _encode_ions(smiles_list: list[str]) -> list[tuple[np.ndarray, np.ndarray, int] | None]:
    """(atoms, bonds, sign) of each SMILES, or None where the ion cannot be read or encoded."""
    assert _vocab is not None
    out: list[tuple[np.ndarray, np.ndarray, int] | None] = []
    for smiles in smiles_list:
        try:
            ion = read_ion(smiles)
            out.append((*encode(ion, _vocab), ion.sign))
        except (Rejected, ValueError, KeyError):
            out.append(None)
    return out


def encode_salts(pairs: list[tuple[str, str]], vocab: Vocab, processes: int = 8) -> Salts:
    """Encode (cation SMILES, anion SMILES) pairs against `vocab`.

    A pair is dropped if either ion cannot be encoded: unparsable, larger
    than vocab.n_max, or holding an atom class the vocabulary lacks.
    """
    smiles = sorted({ion for pair in pairs for ion in pair})
    chunks = [smiles[i : i + 2_000] for i in range(0, len(smiles), 2_000)]
    if processes > 1 and len(chunks) > 1:
        with multiprocessing.Pool(processes, initializer=_start_encoder, initargs=(vocab.to_json(),)) as workers:
            encoded = [graph for chunk in workers.imap(_encode_ions, chunks) for graph in chunk]
    else:
        _start_encoder(vocab.to_json())
        encoded = [graph for chunk in chunks for graph in _encode_ions(chunk)]
    kept = [(name, graph) for name, graph in zip(smiles, encoded) if graph is not None]
    row = {name: i for i, (name, _) in enumerate(kept)}
    ions = Ions(
        torch.from_numpy(np.stack([graph[0] for _, graph in kept])),
        torch.from_numpy(np.stack([graph[1] for _, graph in kept])),
        torch.tensor([graph[2] for _, graph in kept], dtype=torch.int8),
        [name for name, _ in kept],
    )
    usable = [(c, a) for c, a in pairs if c in row and a in row and ions.sign[row[c]] > 0 and ions.sign[row[a]] < 0]
    ions = ions.take(torch.arange(len(ions)))  # cut the table to its largest ion
    return Salts(ions, torch.tensor([row[c] for c, _ in usable]), torch.tensor([row[a] for _, a in usable]))


class SizePrior:
    """How many heavy atoms each ion of a salt gets, drawn before any label is sampled.

    `joint[c, a]` is the probability of a cation of c atoms with an anion of
    a atoms. It is the training histogram mixed with the product of its two
    margins, so that a pair of sizes never seen together is possible as long
    as each size was seen. Sizes are drawn once per comparison and reused by
    every model compared, which keeps size differences out of the result.
    """

    def __init__(self, joint: Tensor):
        self.joint = joint.double() / joint.double().sum()

    @classmethod
    def from_salts(cls, salts: Salts, smoothing: float = 0.1) -> "SizePrior":
        sizes = salts.ions.size.cpu()
        cation, anion = sizes[salts.cation.cpu()], sizes[salts.anion.cpu()]
        width = int(sizes.max()) + 1
        counts = torch.zeros(width, width, dtype=torch.float64)
        counts.index_put_((cation, anion), torch.ones(len(cation), dtype=torch.float64), accumulate=True)
        joint = counts / counts.sum()
        margins = joint.sum(1)[:, None] * joint.sum(0)[None, :]
        return cls((1 - smoothing) * joint + smoothing * margins)

    @classmethod
    def from_ions(cls, ions: Ions) -> "SizePrior":
        """Independent sizes per sign, for a source of lone ions."""
        sizes, sign = ions.size.cpu(), ions.sign.cpu()
        width = int(sizes.max()) + 1
        cation = torch.bincount(sizes[sign > 0], minlength=width).double()
        anion = torch.bincount(sizes[sign < 0], minlength=width).double()
        return cls(cation[:, None] * anion[None, :])

    def draw(self, count: int, generator: torch.Generator) -> tuple[Tensor, Tensor]:
        """(cation sizes, anion sizes) of `count` salts."""
        flat = torch.multinomial(self.joint.flatten(), count, replacement=True, generator=generator)
        return flat // self.joint.shape[1], flat % self.joint.shape[1]

    def draw_partner(self, sign: int, count: int, generator: torch.Generator, given: int | None = None) -> Tensor:
        """Sizes of `count` ions of one sign, for completing a salt whose other ion is given.

        `given` is the size of the other ion. Sizes are drawn from the
        histogram's row or column for it; a size never seen, or none, falls
        back to the sizes of that sign over all salts.
        """
        table = self.joint if sign > 0 else self.joint.T  # rows: the wanted sign
        weights = table.sum(1)
        if given is not None and given < table.shape[1] and table[:, given].sum() > 0:
            weights = table[:, given]
        return torch.multinomial(weights, count, replacement=True, generator=generator)


def blank(sizes: Tensor, sign: Tensor, partner: Tensor) -> Batch:
    """A batch of the given sizes with nothing in it yet: what a sampler starts from."""
    width = int(sizes.max())
    atoms = torch.zeros(len(sizes), width, dtype=torch.long, device=sizes.device)
    bonds = torch.zeros(len(sizes), width, width, dtype=torch.long, device=sizes.device)
    return Batch(atoms, bonds, sizes, sign, partner, torch.arange(len(sizes), device=sizes.device))


def read_out(atoms: Tensor, bonds: Tensor, sign: Tensor, vocab: Vocab) -> list[tuple[str | None, str]]:
    """Each row as (canonical SMILES, "ok") if it is a valid ion of its sign, else (None, what is wrong with it).

    The reasons, tested in this order: "valence" (RDKit rejects the graph,
    nearly always an atom with too many bonds), "pieces" (more than one
    connected component), "charge" (the formal charges do not sum to the
    ion's sign), "radical" (an atom is left with an unpaired electron).
    """
    out: list[tuple[str | None, str]] = []
    for row_atoms, row_bonds, row_sign in zip(atoms.cpu().numpy(), bonds.cpu().numpy(), sign.tolist()):
        mol = decode_graph(row_atoms, row_bonds, vocab)
        if mol is None:
            out.append((None, "valence"))
        elif len(Chem.GetMolFrags(mol)) != 1:
            out.append((None, "pieces"))
        elif Chem.GetFormalCharge(mol) != row_sign:
            out.append((None, "charge"))
        elif any(atom.GetNumRadicalElectrons() for atom in mol.GetAtoms()):
            out.append((None, "radical"))
        else:
            out.append((ion_from_mol(mol).smiles, "ok"))
    return out
