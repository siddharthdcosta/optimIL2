"""Phase 4: train the melting-point scorer on the salts that have a measured melting point.

Independent of the three generator phases: it reads data/process/IL/pairs.csv
and molecules, never a generator checkpoint.

Decisions:
- One label per salt: the median of its reported normal melting
  temperatures. A salt measured five times is one example, not five, and
  the median is not moved by one bad report.
- The held-out salts are those whose cation is a validation cation of the
  IL graph build, the same cations the generator never trains on. A random
  split would put most validation cations in training with another anion
  and report an error that no generated, unseen cation would get.
- Every member trains on its own bootstrap resample of the training salts,
  so the members differ by data as well as by initial weights.
- The error is reported beside two references computed on the same held-out
  salts: always predicting the training median, and the best single member.
  A scorer that cannot beat the median is not ranking anything.
"""

import csv
import json
from pathlib import Path

import torch
from torch import Tensor

from optimil2.data.build.il_graphs import IL_GRAPHS_DIR
from optimil2.data.build.il_molecules import read_table
from optimil2.data.molgraph import Rejected, read_ion
from optimil2.model.config import start_run
from optimil2.model.modules.property_predictor import MeltingPredictor, describe_salts
from optimil2.paths import IL_PAIRS

DEFAULTS = {"members": 8, "hidden": 256, "dropout": 0.2, "epochs": 300, "lr": 1e-3, "weight_decay": 1e-2, "seed": 0}


def melting_salts(pairs: Path = IL_PAIRS) -> list[tuple[str, str, float]]:
    """(cation SMILES, anion SMILES, kelvin) for every catalogue salt with a measured normal melting point.

    The SMILES are the canonical ones the rest of the project compares by
    (molgraph.read_ion: no stereo, no isotopes). Salts that differ only in
    stereo labels are merged, their reports pooled.
    """
    reports: dict[tuple[str, str], list[float]] = {}
    with pairs.open(newline="") as file:
        for row in csv.DictReader(file):
            values = json.loads(row["normal_melting_K"] or "[]")
            if not values:
                continue
            try:
                salt = (read_ion(row["cation"]).smiles, read_ion(row["anion"]).smiles)
            except Rejected:
                continue
            reports.setdefault(salt, []).extend(float(value) for value in values)
    return [(cation, anion, float(torch.tensor(values).median())) for (cation, anion), values in reports.items()]


def errors(predicted: Tensor, kelvin: Tensor) -> dict[str, float]:
    """Mean absolute error, root mean square error (both kelvin) and the share of variance explained."""
    gap = predicted - kelvin
    explained = 1 - gap.square().sum() / (kelvin - kelvin.mean()).square().sum()
    return {"mae": float(gap.abs().mean()), "rmse": float(gap.square().mean().sqrt()), "r2": float(explained)}


def fit_member(member: torch.nn.Module, inputs: Tensor, target: Tensor, settings: dict, seed: int) -> None:
    """Train one member on a bootstrap resample of (inputs, target), both already standardised."""
    generator = torch.Generator().manual_seed(seed)
    rows = torch.randint(len(inputs), (len(inputs),), generator=generator).to(inputs.device)
    inputs, target = inputs[rows], target[rows]
    optim = torch.optim.AdamW(member.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, settings["epochs"])
    member.train()
    for _ in range(settings["epochs"]):
        order = torch.randperm(len(inputs), generator=generator).to(inputs.device)
        for chunk in order.split(64):
            loss = torch.nn.functional.smooth_l1_loss(member(inputs[chunk])[:, 0], target[chunk])
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
        schedule.step()


def train(
    out: Path, pairs: Path = IL_PAIRS, il: Path = IL_GRAPHS_DIR, device: str = "cpu", **settings
) -> dict:
    """Train the scorer and leave model.pt and result.json in its run folder, `<out>_<key>`. Returns the held-out errors.

    `pairs` is the catalogue table with the melting reports; `il` is the IL
    graph build, read only for which cations are held out. `settings`
    override DEFAULTS.
    """
    settings = {**DEFAULTS, **settings}
    salts = melting_salts(pairs)
    held_cations = {row["cation"] for row in read_table(il) if row["split"] == "val"}
    is_val = torch.tensor([cation in held_cations for cation, _, _ in salts])
    features = describe_salts([(cation, anion) for cation, anion, _ in salts]).to(device)
    kelvin = torch.tensor([value for _, _, value in salts], device=device)
    train_x, train_y, val_x, val_y = features[~is_val], kelvin[~is_val], features[is_val], kelvin[is_val]

    torch.manual_seed(settings["seed"])
    model = MeltingPredictor(settings["members"], settings["hidden"], settings["dropout"]).to(device)
    model.standardise(train_x, train_y)
    inputs, target = model.scaled(train_x), (train_y - model.target_mean) / model.target_scale
    for index, member in enumerate(model.members):
        fit_member(member, inputs, target, settings, settings["seed"] * 1_000 + index)

    mean, spread = model.predict(val_x)
    each = model.eval()(val_x).detach()
    members = [errors(each[:, index], val_y)["mae"] for index in range(each.shape[1])]
    result = {
        "salts": {"train": int((~is_val).sum()), "val": int(is_val.sum())},
        "val": errors(mean, val_y),
        "val_training_median": errors(train_y.median().expand_as(val_y), val_y),
        "val_best_member_mae": min(members),
        "val_worst_member_mae": max(members),
        "train": errors(model.predict(train_x)[0], train_y),
        "spread_error_correlation": float(torch.corrcoef(torch.stack([spread, (mean - val_y).abs()]))[0, 1]),
        "settings": settings,
    }
    folder = start_run(out, settings, phase="predictor", pairs=str(pairs), il=str(il))
    result |= {"run": folder.name, "folder": str(folder)}
    torch.save({"weights": model.state_dict(), "settings": settings}, folder / "model.pt")
    (folder / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def load(folder: Path, device: str = "cpu") -> MeltingPredictor:
    """The trained scorer of a checkpoint folder."""
    payload = torch.load(folder / "model.pt", map_location=device)
    settings = payload["settings"]
    model = MeltingPredictor(settings["members"], settings["hidden"], settings["dropout"]).to(device)
    model.load_state_dict(payload["weights"])
    return model.eval()
