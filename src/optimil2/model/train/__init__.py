"""What every training phase shares: one optimisation loop and the scores it reports.

The phases (pre_lone_ions, pre_pairs, il_finetune) differ in their data, in
which parameters train and in their learning rate. Each builds a model and a
stream of batches and hands them to `fit`.

Decisions:
- Validation hides the same labels every time. Its masks are a function of
  (seed, ion, draw number) like the training masks, with its own seed, so a
  validation loss moves only because the model moved, and two models are
  scored on identical masks.
- The checkpoint kept is the one with the lowest validation loss, not the
  last. `Config.patience` stops a phase once that loss has stopped
  improving; 0 runs the full `Config.steps`.
- One optimiser group for the backbone at `Config.lr` and one for the ion
  heads at `head_lr_multiplier` times that: the heads start from nothing
  and the backbone from a pretrained state. A frozen backbone gets no group.
- Losses are logged per sign. Anions are the scarce side of the data (a few
  hundred against a few thousand cations), and a loss averaged over both
  signs hides how they do.
- The loss is also reported by time (`loss_by_time`). The average over
  times is dominated by early times, where nothing can be predicted; what
  decides whether samples are valid is the loss when little is left hidden.
- Whether the exchange carries anything is measured, not read off a gate:
  `partner_information` scores the same ion under the same masks with its
  true partner, with another salt's partner and with its partner hidden.
  `partner_recovery` asks the same of the sampler: given one ion of a salt,
  how often does it return the other.
"""

import json
import math
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path

import torch
from torch import Tensor

from optimil2.model.config import Config, save_checkpoint
from optimil2.model.data import Batch, LoneIons, Salts, State, read_out
from optimil2.model.flow import IonPairFlow, Terms, corrupt, draw_times, hide, objective, sample, score

VALIDATION_SEED = 20_261_208  # keeps validation masks apart from every training seed


def forward(model: IonPairFlow, batch: Batch, seed: int, draw: int) -> tuple[Tensor, Terms, State]:
    """Hide labels of `batch` as (seed, draw) dictate and score the model on them: (loss per ion, terms, state)."""
    config = model.config
    state = corrupt(batch, draw_times(batch, config, seed, draw), config, seed, draw)
    with torch.autocast(batch.atoms.device.type, dtype=torch.bfloat16, enabled=config.amp and batch.atoms.is_cuda):
        logits = model(state)
    terms = score(logits, batch, state, config)
    return objective(terms, batch, config), terms, state


class Tally:
    """Running sums of the loss terms of many batches, reported per sign."""

    NAMES = ("ions", "loss", "atom", "bond", "atom_nats", "bond_nats", "hidden_atoms", "hidden_bonds")

    def __init__(self) -> None:
        self.totals = torch.zeros(2, len(self.NAMES), dtype=torch.float64)  # cation row, anion row
        self.bonds = torch.zeros(4, dtype=torch.float64)

    def add(self, per_ion: Tensor, terms: Terms, batch: Batch) -> None:
        pairs = (batch.size * (batch.size - 1) // 2).clamp(min=1)
        values = torch.stack(
            [
                torch.ones_like(per_ion),
                per_ion,
                terms.atom / batch.size,
                terms.bond / pairs,
                terms.atom,
                terms.bond,
                terms.hidden_atoms,
                terms.hidden_bonds,
            ],
            1,
        ).double()
        signs = torch.stack([batch.sign > 0, batch.sign < 0]).double()
        self.totals += (signs @ values).cpu()  # one transfer per batch
        self.bonds += terms.bond_counts.sum(0).double().cpu()

    def report(self) -> dict[str, float]:
        """Means over ions of the normalised terms, nats per hidden label, and how well bonds are placed."""
        out: dict[str, float] = {}
        sums_by_sign = {
            sign: dict(zip(self.NAMES, row.tolist())) for sign, row in zip(("cation", "anion"), self.totals)
        }
        ions = sum(sums["ions"] for sums in sums_by_sign.values())
        out["loss"] = sum(sums["loss"] for sums in sums_by_sign.values()) / max(ions, 1)
        for sign, sums in sums_by_sign.items():
            count = max(sums["ions"], 1)
            out[f"{sign}_loss"] = sums["loss"] / count
            out[f"{sign}_atom"] = sums["atom"] / count
            out[f"{sign}_bond"] = sums["bond"] / count
            out[f"{sign}_atom_nats_per_label"] = sums["atom_nats"] / max(sums["hidden_atoms"], 1)
            out[f"{sign}_bond_nats_per_label"] = sums["bond_nats"] / max(sums["hidden_bonds"], 1)
        bonded, guessed, both, right = self.bonds.tolist()
        out["bond_precision"] = both / max(guessed, 1)
        out["bond_recall"] = both / max(bonded, 1)
        out["bond_order_accuracy"] = right / max(bonded, 1)
        return out


@torch.no_grad()
def validate(model: IonPairFlow, batches: list[Batch], draws: int = 2) -> dict[str, float]:
    """Score the model on fixed batches with fixed masks, `draws` different maskings of each."""
    was_training = model.training
    model.eval()
    tally = Tally()
    for draw in range(draws):
        for batch in batches:
            per_ion, terms, _ = forward(model, batch, VALIDATION_SEED, draw)
            tally.add(per_ion, terms, batch)
    model.train(was_training)
    return tally.report()


@torch.no_grad()
def loss_by_time(
    model: IonPairFlow, batches: list[Batch], times: tuple[float, ...] = (0.1, 0.3, 0.5, 0.7, 0.9, 0.97)
) -> dict[str, dict[str, float]]:
    """Cross-entropy per hidden label with every ion at the same time, for each of `times`.

    The training loss averages over all times, and most of it comes from
    early ones, where little is visible and no model can say much. Whether a
    sample ends as a valid ion is decided late, when a few labels are left
    and the visible ones nearly determine them. Two models can have the same
    validation loss and differ several-fold at time 0.9; this is the table
    that shows it. Masks are fixed, as in `validate`.
    """
    config = model.config
    was_training = model.training
    model.eval()
    out = {}
    for index, share in enumerate(times):
        tally = Tally()
        for batch in batches:
            time = torch.full((len(batch),), share, device=batch.atoms.device)
            state = corrupt(batch, time, config, VALIDATION_SEED, 1_000 + index)
            with torch.autocast(batch.atoms.device.type, dtype=torch.bfloat16, enabled=config.amp and batch.atoms.is_cuda):
                logits = model(state)
            terms = score(logits, batch, state, config)
            tally.add(objective(terms, batch, config), terms, batch)
        report = tally.report()
        out[f"{share:g}"] = {name: value for name, value in report.items() if "nats_per_label" in name or "bond_" in name}
    model.train(was_training)
    return out


def learning_rate(step: int, config: Config) -> float:
    """Share of the peak learning rate at `step`: linear warmup, then cosine decay to zero at the last step."""
    if step < config.warmup_steps:
        return (step + 1) / config.warmup_steps
    progress = (step - config.warmup_steps) / max(1, config.steps - config.warmup_steps)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


def optimiser(model: IonPairFlow) -> torch.optim.Optimizer:
    """AdamW over what this phase trains: the ion heads, and the backbone unless it is frozen."""
    config = model.config
    frozen = model.heads is not None and config.freeze_backbone
    model.backbone.requires_grad_(not frozen)
    groups = [] if frozen else [{"params": list(model.backbone.parameters()), "lr": config.lr}]
    if model.heads is not None:
        groups.append({"params": list(model.heads.parameters()), "lr": config.lr * config.head_lr_multiplier})
    for group in groups:
        group["peak"] = group["lr"]
    return torch.optim.AdamW(groups, weight_decay=config.weight_decay)


def fixed_batches(source: LoneIons | Salts, batch_size: int, limit: int | None = None) -> list[Batch]:
    """The first `limit` examples of a source as batches of similar size, the same batches every time."""
    order = source.sizes.cpu()[:limit].argsort(stable=True)
    return [source.batch(rows) for rows in order.split(batch_size)]


class Average:
    """A running average of the trained weights (`Config.ema`), for validating and saving in place of the live ones.

    The loss averaged over times barely notices the predictions made when
    little is left hidden, and those decide whether a sample is a valid
    molecule. Successive checkpoints of one run can therefore have the same
    validation loss and very different shares of valid samples; averaging
    the weights over the last ~1 / (1 - decay) steps removes the step-to-step
    noise that causes it. The decay ramps up from 0 so that the average does
    not start out dominated by the initial weights.
    """

    def __init__(self, model: IonPairFlow, decay: float):
        self.decay, self.updates = decay, 0
        self.weights = {name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def update(self, model: IonPairFlow) -> None:
        self.updates += 1
        decay = min(self.decay, (1 + self.updates) / (10 + self.updates))
        for name, parameter in model.named_parameters():
            if name in self.weights:
                self.weights[name].lerp_(parameter.detach(), 1 - decay)

    @contextmanager
    def applied(self, model: IonPairFlow) -> Iterator[None]:
        """Put the averaged weights into `model` for the duration of the block, then the live ones back."""
        live = {name: p.detach().clone() for name, p in model.named_parameters() if name in self.weights}
        self._load(model, self.weights)
        try:
            yield
        finally:
            self._load(model, live)

    @staticmethod
    @torch.no_grad()
    def _load(model: IonPairFlow, weights: dict[str, Tensor]) -> None:
        for name, parameter in model.named_parameters():
            if name in weights:
                parameter.copy_(weights[name])


def fit(
    model: IonPairFlow,
    batches: Callable[[int], Iterator[Batch]],
    validation: dict[str, list[Batch]],
    folder: Path,
    log: Callable[[str], None] = print,
    **recorded,
) -> dict:
    """Train `model` for one phase and leave its best checkpoint in `folder`.

    `batches(number)` yields the batches of pass `number` over the training
    data, already on the model's device. `validation` names one or more
    fixed validation sets; the first decides which checkpoint is kept and
    when to stop, the others are only logged. With `Config.ema` set, what is
    validated and saved is the running average of the weights. `recorded` is saved in the
    checkpoint beside the weights (a size prior, the data that was used).
    Returns the last line of log.jsonl with the best validation loss added.
    """
    config = model.config
    optim = optimiser(model)
    folder.mkdir(parents=True, exist_ok=True)
    log_path = folder / "log.jsonl"
    log_path.write_text("")
    trained = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"[fit] {folder.name}: {trained:,} of {sum(p.numel() for p in model.parameters()):,} parameters train")

    average = Average(model, config.ema) if config.ema else None
    best, stale, step, number = float("inf"), 0, 0, 0
    line: dict = {}
    tally, started = Tally(), time.time()
    model.train()
    while step < config.steps:
        for batch in batches(number):
            factor = learning_rate(step, config)
            for group in optim.param_groups:
                group["lr"] = group["peak"] * factor
            per_ion, terms, _ = forward(model, batch, config.seed, step)
            loss = per_ion.mean()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], config.grad_clip)
            optim.step()
            if average is not None:
                average.update(model)
            tally.add(per_ion.detach(), terms, batch)
            step += 1

            if step % config.eval_every == 0 or step == config.steps:
                with average.applied(model) if average is not None else nullcontext():
                    scores = {name: validate(model, held_out) for name, held_out in validation.items()}
                    weights = {name: value.clone() for name, value in model.state_dict().items()}
                    gates = model.heads.gates() if model.heads is not None else None
                val = next(iter(scores.values()))
                line = {
                    "step": step,
                    "pass": number,
                    "seconds": round(time.time() - started, 1),
                    "lr_factor": round(factor, 4),
                    "train": tally.report(),
                    **scores,
                }
                if gates is not None:
                    line["gates"] = gates
                with log_path.open("a") as file:
                    file.write(json.dumps(line) + "\n")
                log(
                    f"[fit] step {step:>7,}  train {line['train']['loss']:.4f}  val {val['loss']:.4f}  "
                    f"cation {val['cation_loss']:.4f}  anion {val['anion_loss']:.4f}  {line['seconds']:.0f} s"
                )
                tally = Tally()
                if val["loss"] < best:
                    best, stale = val["loss"], 0
                    save_checkpoint(folder, config, weights, step=step, val=val, **recorded)
                else:
                    stale += 1
                if config.patience and stale >= config.patience:
                    log(f"[fit] no better validation loss in {stale} evaluations; stopping at step {step:,}")
                    step = config.steps
            if step >= config.steps:
                break
        number += 1
    return {**line, "best_val_loss": best, "trained_parameters": trained}


@torch.no_grad()
def partner_information(model: IonPairFlow, salts: Salts, levels: int = 8, batch_size: int = 256) -> dict:
    """How much an ion's true partner helps predict it, in nats per ion, for each sign.

    One ion of each salt is the target. Its labels are hidden at `levels`
    evenly spaced times and it is scored three ways under identical masks:

        true       its partner fully revealed
        shuffled   another salt's ion of the partner's sign, fully revealed
        hidden     its partner fully hidden: size known, nothing else

    The number reported per condition is the bound on the ion's negative
    log-likelihood: hidden-label cross-entropy divided by (1 - time), which
    counts every label once, averaged over the levels and then over salts.
    `shuffled - true` is what the identity of the partner is worth, `hidden
    - true` what seeing any content of it is worth. Salts whose shuffled
    partner is the same ion as the true one are left out. The standard
    errors treat salts with the same target ion as one cluster, because the
    real ILs reuse a few anions in hundreds of salts.
    """
    config = model.config
    was_training = model.training
    model.eval()
    count = len(salts)
    device = salts.cation.device
    shift = torch.randperm(count, generator=torch.Generator().manual_seed(VALIDATION_SEED)).to(device)
    out: dict = {}
    for side, name in enumerate(("cation", "anion")):
        if side == 0:
            swapped = Salts(salts.ions, salts.cation, salts.anion[shift])
            usable, target = salts.anion != salts.anion[shift], salts.cation
        else:
            swapped = Salts(salts.ions, salts.cation[shift], salts.anion)
            usable, target = salts.cation != salts.cation[shift], salts.anion
        nats = torch.zeros(3, count, dtype=torch.float64, device=device)
        for rows in torch.arange(count, device=device).split(batch_size):
            true, other = salts.batch(rows), swapped.batch(rows)
            mine = (torch.arange(len(true), device=device) & 1) == side
            for level in range(levels):
                share = (level + 0.5) / levels
                time = torch.where(mine, share, 1.0)
                state = corrupt(true, time, config, VALIDATION_SEED, level)
                states = (state, corrupt(other, time, config, VALIDATION_SEED, level), hide(state, ~mine, config))
                for which, (batch, shown) in enumerate(zip((true, other, true), states)):
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=config.amp and device.type == "cuda"):
                        logits = model(shown)
                    terms = score(logits, batch, shown, config)
                    nats[which, rows] += ((terms.atom + terms.bond)[mine] / (1 - share) / levels).double()
        nats, target = nats[:, usable], target[usable]

        def mean_and_error(values: Tensor) -> tuple[float, float]:
            """Mean over salts and its standard error with salts clustered by target ion."""
            centred = values - values.mean()
            clusters = torch.zeros(len(salts.ions), dtype=torch.float64, device=device).index_add_(0, target, centred)
            return float(values.mean()), float(clusters.square().sum().sqrt() / max(len(values), 1))

        gain, gain_error = mean_and_error(nats[1] - nats[0])
        content, content_error = mean_and_error(nats[2] - nats[0])
        out[name] = {
            "salts": int(usable.sum()),
            "distinct_targets": int(torch.unique(target).numel()),
            "true": float(nats[0].mean()),
            "shuffled": float(nats[1].mean()),
            "hidden": float(nats[2].mean()),
            "shuffled_minus_true": gain,
            "shuffled_minus_true_se": gain_error,
            "hidden_minus_true": content,
            "hidden_minus_true_se": content_error,
        }
    model.train(was_training)
    return out


@torch.no_grad()
def partner_recovery(model: IonPairFlow, salts: Salts, repeats: int = 8, batch_size: int = 512, **sampler) -> dict:
    """How often the sampler returns the true partner of an ion it is given, for each sign.

    One ion of each salt is kept as it is and the other is generated
    `repeats` times, at the size of the true partner. Reported for
    "cation_given" and "anion_given": the share of draws that are exactly
    the true partner, the share that are valid ions, and the number of
    draws. `sampler` goes to `flow.sample`. With the `none` exchange the
    kept ion cannot matter, so that model's share is what the partner's
    size and its frequency in the training data give on their own.
    """
    was_training = model.training
    model.eval()
    vocab = model.config.vocab()
    device = salts.cation.device
    out: dict = {}
    for name, sign in (("cation_given", 1), ("anion_given", -1)):
        exact = valid = total = 0
        for rows in torch.arange(len(salts), device=device).split(batch_size):
            batch = salts.batch(rows)
            given = batch.sign == sign
            wanted = (~given).nonzero()[:, 0].tolist()
            truth = read_out(batch.atoms, batch.bonds, batch.sign, vocab)
            for repeat in range(repeats):
                generator = torch.Generator(device=device).manual_seed(repeat)
                atoms, bonds = sample(model, batch, fixed=given, generator=generator, **sampler)
                made = read_out(atoms, bonds, batch.sign, vocab)
                total += len(wanted)
                valid += sum(made[row][1] == "ok" for row in wanted)
                exact += sum(made[row][0] == truth[row][0] for row in wanted)
        out[name] = {"true_partner": exact / total, "valid": valid / total, "draws": total}
    model.train(was_training)
    return out
