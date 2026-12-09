"""The one configuration every part of the model reads, and the checkpoints that carry it.

`Config` is shared by modules/, train/ and flow.py, so a checkpoint folder is
enough to rebuild a model, continue training it in the next phase, or sample
from it. Phases chain through checkpoints: lone ions, then PubChem salt
pairs, then the real ILs, each starting from the folder the last one wrote.

    data/model/<name>/config.json   the Config, readable without torch
    data/model/<name>/model.pt      weights, plus what the phase recorded (step, losses, size prior)
    data/model/<name>/log.jsonl     one line per evaluation, written as training runs

Decisions:
- The vocabulary lives in the Config (`atom_symbols`, `atom_charges`,
  `bond_names`) instead of beside it. The network needs the formal charge of
  every atom class to compute an ion's remaining charge, and a sampler needs
  the classes to decode, so a model without its numbering is not usable.
- The numbering is the PubChem ion build's whenever that exists, because it
  starts with the real ILs' classes at the real ILs' indices
  (data/build/ion_graphs.py). A network pretrained on PubChem ions can then
  be trained on IL pairs without renumbering anything.
- Atom class 0 is PAD here. It is the EMPTY class of data/molgraph.py, kept
  at index 0 so that graphs go to and from the data code unchanged, but it
  is never predicted: an ion's size is drawn before sampling starts.
"""

import argparse
import json
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

import torch

from optimil2.data.molgraph import AtomClass, Vocab
from optimil2.paths import DATA

MODEL_DIR = DATA / "model"
EXCHANGES = ("none", "vector", "four", "atoms")
VOCABULARY = ("atom_symbols", "atom_charges", "bond_names")  # Config fields that come from the data, not from flags


@dataclass
class Config:
    # ---- vocabulary: filled in by `for_vocab`, never typed by hand ----
    atom_symbols: list[str] = field(default_factory=list)  # element of each atom class; "" for PAD at index 0
    atom_charges: list[int] = field(default_factory=list)  # formal charge of each atom class; 0 for PAD
    bond_names: list[str] = field(default_factory=lambda: ["none", "single", "double", "triple"])
    max_atoms: int = 64  # scale of the count encodings; ions may be smaller, never larger

    # ---- backbone ----
    layers: int = 4
    heads: int = 4
    width: int = 128  # size of an atom vector
    pair_width: int = 32  # size of an atom-pair vector
    clock_inputs: bool = False  # feed each ion's noise level to the network; off because masking makes it redundant
    # The next two tell a pair of atoms how the revealed bonds connect them. On by default: measured on
    # the single-ion backbone they raise valid salts from 709 to 815 per 1,000 draws (docs/model_results.md).
    tree_feature: bool = True  # feed the spanning-tree inclusion value of each hidden bond
    walk_steps: int = 12  # feed how the revealed bonds join each atom pair, as walks of up to this many bonds; 0 is off
    pair_pooling: bool = False  # atoms also read the mean and the maximum of their pair vectors in every layer

    # ---- ion heads: what is added on top of a pretrained backbone ----
    ion_heads: bool = False  # False is the backbone alone, which is all that lone-ion pretraining trains
    adapter_width: int = 16
    exchange: str = "vector"  # what crosses between the two ions: none | vector | four | atoms
    exchange_layers: int = 2  # the exchange sits in this many of the last layers
    exchange_width: int = 32  # width of the attention used by `four` and `atoms`
    exchange_pool: str = "mean"  # how `vector` summarises an ion: mean | attention

    # ---- flow ----
    snap_probability: float = 0.10  # share of salts with one ion snapped to fully revealed or fully hidden
    edge_loss_weight: float = 1.0  # bond term against atom term, each already normalised per ion
    sample_steps: int = 64
    charge_constraint: bool = False  # hard charge-budget rule in the sampler; off unless charge failures dominate
    connect_constraint: bool = False  # sampler rule that keeps every ion in one piece (flow.keep_whole)
    valence_constraint: bool = False  # sampler rule that keeps every atom within its valence (flow.keep_valence)

    # ---- training ----
    seed: int = 0
    batch_size: int = 256  # salts per step in the pair phases, ions per step in lone-ion pretraining
    steps: int = 20_000
    lr: float = 1e-4  # backbone learning rate at its peak
    head_lr_multiplier: float = 10.0  # ion heads start from nothing, so they train faster than the backbone
    freeze_backbone: bool = True  # only read when ion_heads is on
    warmup_steps: int = 500
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    ema: float = 0.0  # decay of the running average of the weights that is validated and saved; 0 keeps the live ones
    lone_fraction: float = 0.0  # lone ions interleaved per salt in the IL phase, to limit forgetting
    eval_every: int = 500
    patience: int = 0  # evaluations without a better validation loss before stopping; 0 never stops early
    amp: bool = True  # bfloat16 autocast on CUDA

    def __post_init__(self) -> None:
        if self.exchange not in EXCHANGES:
            raise ValueError(f"exchange must be one of {EXCHANGES}, got {self.exchange!r}")
        if self.exchange_pool not in ("mean", "attention"):
            raise ValueError(f"exchange_pool must be 'mean' or 'attention', got {self.exchange_pool!r}")
        if self.width % self.heads:
            raise ValueError(f"width {self.width} is not divisible by heads {self.heads}")

    @property
    def num_atom_classes(self) -> int:
        """Atom classes counting PAD at index 0. The MASK input symbol is this index."""
        return len(self.atom_charges)

    @property
    def num_bond_classes(self) -> int:
        """Bond classes counting NO_BOND at index 0. The MASK input symbol is this index."""
        return len(self.bond_names)

    @property
    def bond_orders(self) -> list[int]:
        """Valence a bond of each class uses up at each of its two atoms."""
        return [{"none": 0, "single": 1, "double": 2, "triple": 3}[name] for name in self.bond_names]

    @classmethod
    def for_vocab(cls, vocab: Vocab, **settings) -> "Config":
        """A Config for the class numbering of `vocab`."""
        atoms = vocab.atoms[1:]
        return cls(
            atom_symbols=["", *(atom.symbol for atom in atoms)],
            atom_charges=[0, *(atom.charge for atom in atoms)],
            bond_names=list(vocab.bonds),
            **settings,
        )

    def vocab(self) -> Vocab:
        """The class numbering as the data code's Vocab, for decoding samples into molecules."""
        atoms = [AtomClass(symbol, charge) for symbol, charge in zip(self.atom_symbols[1:], self.atom_charges[1:])]
        return Vocab(atoms, self.bond_names[1:], self.max_atoms)

    def replace(self, **changes) -> "Config":
        return replace(self, **changes)


def save_checkpoint(folder: Path, config: Config, weights: dict, **recorded) -> None:
    """Write config.json and model.pt into folder. Each file is replaced whole, never left half written."""
    folder.mkdir(parents=True, exist_ok=True)
    stage = folder / "config.json.part"
    stage.write_text(json.dumps(asdict(config), indent=2) + "\n")
    stage.replace(folder / "config.json")
    stage = folder / "model.pt.part"
    torch.save({"weights": weights, **recorded}, stage)
    stage.replace(folder / "model.pt")


def load_config(folder: Path) -> Config:
    """The Config of a checkpoint folder. Settings added since it was written take their defaults."""
    saved = json.loads((folder / "config.json").read_text())
    known = {f.name for f in fields(Config)}
    return Config(**{name: value for name, value in saved.items() if name in known})


def load_checkpoint(folder: Path, device: str | torch.device = "cpu") -> tuple[Config, dict]:
    """(config, payload) of a checkpoint folder. payload["weights"] is the model's state dict."""
    return load_config(folder), torch.load(folder / "model.pt", map_location=device, weights_only=False)


def add_flags(parser: argparse.ArgumentParser) -> None:
    """Give `parser` one flag per Config setting: --exchange, --edge-loss-weight, --no-freeze-backbone, ...

    No flag has a default here. A setting that is not given on the command
    line keeps the value of the phase or of the checkpoint being continued.
    """
    group = parser.add_argument_group("model and training settings (default: the phase's or the checkpoint's)")
    for setting in fields(Config):
        if setting.name in VOCABULARY:
            continue
        flag = "--" + setting.name.replace("_", "-")
        if isinstance(setting.default, bool):
            group.add_argument(flag, action=argparse.BooleanOptionalAction, default=None)
        else:
            group.add_argument(flag, type=type(setting.default), default=None, metavar=str(setting.default))


def flag_settings(args: argparse.Namespace) -> dict:
    """The Config settings that were given on the command line, and only those."""
    names = [setting.name for setting in fields(Config) if setting.name not in VOCABULARY]
    return {name: getattr(args, name) for name in names if getattr(args, name, None) is not None}
