"""Phase 1: teach the backbone what ions look like, one ion at a time.

The real ILs hold a few thousand distinct cations and a few hundred distinct
anions. PubChem holds over a million ions that pass the project's filter
(data/process/filtration.py, which also removes the held-out validation
cations). This phase trains the backbone alone on those ions, each on its
own: no partner, no ion heads, no exchange.

Decisions:
- Signs are balanced. PubChem has more cations than anions, and anions are
  where the real ILs are thin, so every pass over the data uses all ions of
  the scarcer sign and an equally large random draw of the other.
- Two validation sets. The held-out PubChem ions decide which checkpoint is
  kept. The ions of the real validation ILs are logged beside them: that
  loss says how far a backbone that has never seen an ionic liquid is from
  the target, before any pairing or fine-tuning.
"""

from pathlib import Path

import torch
from torch import Tensor

from optimil2.data.build.il_graphs import IL_GRAPHS_DIR
from optimil2.data.build.ion_graphs import ION_GRAPHS_DIR
from optimil2.model.config import Config
from optimil2.model.data import LoneIons, SizePrior, check_numbering, epoch, load_ions, load_salts
from optimil2.model.flow import IonPairFlow
from optimil2.model.train import fit, fixed_batches

# Peak learning rate 1e-3: on 6,000-step runs the validation loss was 0.656 at 1e-4, 0.644 at 3e-4, 0.637 at 1e-3.
DEFAULTS = {"lr": 1e-3, "steps": 60_000, "batch_size": 256, "eval_every": 2_000}


def balanced(sign: Tensor, seed: int, number: int) -> Tensor:
    """Rows of pass `number` with as many cations as anions: all of the scarcer sign, a fresh draw of the other."""
    cations, anions = (sign > 0).nonzero()[:, 0], (sign < 0).nonzero()[:, 0]
    few, many = sorted((cations, anions), key=len)
    generator = torch.Generator().manual_seed(seed * 7_919 + number)
    drawn = many[torch.randperm(len(many), generator=generator)[: len(few)].to(many.device)]
    return torch.cat([few, drawn])


def train(
    out: Path,
    data: Path = ION_GRAPHS_DIR / "broad",
    il: Path | None = IL_GRAPHS_DIR,
    device: str = "cuda",
    limit: int | None = None,
    **settings,
) -> dict:
    """Train a backbone on single PubChem ions and leave its best checkpoint in `out`.

    `data` is a single-ion build (data/build/pubchem/<level>/), `il` the
    real IL graphs, used for the second validation set only. `limit` keeps
    the first so many training ions, for quick runs. `settings` override
    Config fields.
    """
    ions, vocab = load_ions(data, "train")
    held_out, _ = load_ions(data, "val")
    if limit is not None:
        ions = ions.take(torch.arange(min(limit, len(ions))))
    config = Config.for_vocab(vocab, **{**DEFAULTS, **settings})
    torch.manual_seed(config.seed)
    model = IonPairFlow(config).to(device)
    source = LoneIons(ions.to(device))
    validation = {"val": fixed_batches(LoneIons(held_out.to(device)), 2 * config.batch_size)}
    if il is not None and (il / "val.pt").exists():
        check_numbering(vocab, il)
        real = load_salts(il, "val").to(device).lone()
        validation["il_ions"] = fixed_batches(real, 2 * config.batch_size)

    def batches(number: int):
        rows = balanced(source.ions.sign, config.seed, number)
        for chunk in epoch(source.sizes[rows], config.batch_size, config.seed, number):
            yield source.batch(rows[chunk.to(rows.device)])

    identity = {"phase": "pre_lone_ions", "data": str(data), "limit": limit}
    return fit(model, batches, validation, out, identity, size_prior=SizePrior.from_ions(ions).joint)
