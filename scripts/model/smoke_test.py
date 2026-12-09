"""Smoke-test the two-ion model: the nine checks of MODEL.plan.md, on real ILs.

Usage:
    python scripts/model/smoke_test.py                     # all checks on the CPU, a few minutes
    python scripts/model/smoke_test.py --device cuda
    python scripts/model/smoke_test.py --only equivariance padding
    python scripts/model/smoke_test.py --json docs/smoke.json

Needs data/build/IL/graphs/ (scripts/run/build_data.py). Trains nothing that
is kept: the overfit models live in a temporary folder.

The checks, by the numbering of MODEL.plan.md ("Smoke tests"):
    1  overfit         32 salts are memorised with every exchange width, and the exchange is used
    2  equivariance    permuting an ion's slots permutes its logits, with every head variant switched on
    3  no_op           fresh ion heads change nothing: output equals the backbone alone
    4  padding         an ion's loss is the same alone and in a batch padded to a larger ion
    5  bookkeeping     halides have no bond term; absent and hidden partners differ; losses are logged per sign
    6  reveal          the reveal probabilities, and many small steps give the same labels as one step
    7  round_trip      every IL in molecules.csv survives encode -> blocks -> decode
    8  charge          the charge constraint allows every real ion and never spends the budget twice
    9  sampler         sampling runs end to end at 32, 64 and 128 steps on the overfit model, in every mode;
                       every draw is a readable ion or a recorded failure
(Check 10 of the brief, "the old primitive's checks keep passing", is void: the primitive was removed.)
"""

import argparse
import json
import tempfile
import time
from pathlib import Path

import torch

from optimil2.data.build.il_graphs import IL_GRAPHS_DIR
from optimil2.data.build.il_molecules import read_table
from optimil2.data.molgraph import Vocab, decode_il, read_ion
from optimil2.evaluation.denoising import denoise, matched_swaps, pairs_of
from optimil2.evaluation.generation import score_salts
from optimil2.model.config import EXCHANGES, Config
from optimil2.model.data import Batch, SizePrior, State, blank, encode_salts, join, load_salts, read_out
from optimil2.model.flow import (
    IonPairFlow,
    corrupt,
    draw_atoms,
    draw_times,
    generate,
    hide,
    objective,
    reachable_charges,
    reveal_probability,
    sample,
    score,
)
from optimil2.model.train import Tally, fit, fixed_batches, forward

SMALL = {"layers": 2, "heads": 2, "width": 64, "pair_width": 16, "amp": False}  # fast on a CPU, every code path


def wake(model: IonPairFlow, seed: int = 0) -> IonPairFlow:
    """Give every ion-head parameter a value away from zero, so adapters and exchange act at full strength."""
    generator = torch.Generator().manual_seed(seed)
    for name, parameter in model.heads.named_parameters():
        scale = 1.0 if name.endswith("gate") else 0.3
        parameter.data = (torch.randn(parameter.shape, generator=generator) * scale).to(parameter.device)
    return model


def variants(config: Config) -> dict[str, Config]:
    """Every head variant that changes what the network computes."""
    out = {mode: config.replace(ion_heads=True, exchange=mode) for mode in EXCHANGES}
    out["vector, attention pool"] = config.replace(ion_heads=True, exchange="vector", exchange_pool="attention")
    out["vector, super node"] = config.replace(ion_heads=True, super_node=True, exchange_pool="super")
    out["vector, clock, pair pooling"] = config.replace(ion_heads=True, clock_inputs=True, pair_pooling=True)
    out["vector, no walk or tree features"] = config.replace(ion_heads=True, walk_steps=0, tree_feature=False)
    return out


def masked(batch: Batch, config: Config, draw: int = 0) -> State:
    return corrupt(batch, draw_times(batch, config, 1, draw), config, 1, draw)


class Fixed(torch.nn.Module):
    """A stand-in network that predicts the same distribution for every label, whatever the state."""

    def __init__(self, config: Config, atom_logits: torch.Tensor, bond_logits: torch.Tensor):
        super().__init__()
        self.config, self.heads = config, None
        self.atom_logits, self.bond_logits = atom_logits, bond_logits

    def forward(self, state: State):
        count, width = state.atoms.shape
        return (
            self.atom_logits.to(state.atoms.device).expand(count, width, -1),
            self.bond_logits.to(state.atoms.device).expand(count, width, width, -1),
        )


def check_overfit(context: dict) -> dict:
    """1. Train on 32 salts until they are memorised, once per exchange width."""
    salts, device, steps = context["few"], context["device"], context["overfit_steps"]
    held = {"val": fixed_batches(salts, 32)}
    swaps = matched_swaps(salts, size_tolerance=3)  # 32 salts are too few for partners of exactly equal size
    out, models = {}, {}
    for mode in EXCHANGES:
        settings = {**SMALL, "ion_heads": True, "exchange": mode, "freeze_backbone": False, "lr": 2e-3}
        settings |= {"head_lr_multiplier": 1.0, "steps": steps, "warmup_steps": 50, "eval_every": steps // 4}
        config = context["config"].replace(batch_size=32, **settings)
        torch.manual_seed(0)
        model = IonPairFlow(config).to(device)
        with tempfile.TemporaryDirectory() as folder:
            first = float(forward(model, held["val"][0], 0, 0)[0].mean().detach())
            batches = lambda number: iter([salts.batch(torch.arange(32))])
            run = fit(model, batches, held, Path(folder) / mode, {"phase": "smoke test"}, log=lambda text: None)
            model = IonPairFlow.from_checkpoint(Path(run["folder"]), device)  # also checks that a checkpoint reloads
        info = denoise(model, salts, swaps, hidden_shares=(0.9,), draws=8)
        partner = [info[sign]["0.9"]["partner"]["atom"] for sign in ("cation", "anion")]
        last = float(forward(model, held["val"][0], 0, 0)[0].mean().detach())
        out[mode] = {
            "loss_before": round(first, 4),
            "loss_after": round(last, 4),
            "true_partner_nats": round((partner[0]["true"] + partner[1]["true"]) / 2, 3),
            "swapped_minus_true_nats": round((partner[0]["swapped_minus_true"] + partner[1]["swapped_minus_true"]) / 2, 3),
        }
        models[mode] = model
        assert last < 0.25 * first, f"{mode}: loss only fell from {first:.3f} to {last:.3f}"
    context["overfit"] = models
    assert out["none"]["swapped_minus_true_nats"] == 0, "the `none` exchange must not see the partner"
    for mode in EXCHANGES[1:]:
        gain = out[mode]["swapped_minus_true_nats"]
        assert gain > 0.03, f"{mode}: a memorised ion should be worse with the wrong partner, got {gain} nats per hidden atom"
        assert out[mode]["loss_after"] < out["none"]["loss_after"], f"{mode} should fit better than no exchange"
    return out


def check_equivariance(context: dict) -> dict:
    """2. Atom logits follow a permutation P of each ion's slots as PX, bond logits as P E P^T."""
    device, salts = context["device"], context["salts"]
    batch = join(salts.batch(torch.arange(12)), salts.lone().batch(torch.arange(6)))
    generator = torch.Generator().manual_seed(0)
    width = batch.atoms.shape[1]
    order = torch.stack(
        [torch.cat([torch.randperm(int(n), generator=generator), torch.arange(int(n), width)]) for n in batch.size]
    ).to(device)
    rows = torch.arange(len(batch), device=device)[:, None]
    out = {}
    for name, config in variants(context["config"].replace(**SMALL)).items():
        torch.manual_seed(0)
        model = wake(IonPairFlow(config).to(device)).eval()
        state = masked(batch, config)
        moved = State(
            state.atoms[rows, order],
            state.bonds[rows[:, :, None], order[:, :, None], order[:, None, :]],
            state.size,
            state.sign,
            state.partner,
            state.time,
        )
        with torch.no_grad():
            (atoms, bonds), (atoms_moved, bonds_moved) = model(state), model(moved)
        real = batch.mask
        pairs = real[:, :, None] & real[:, None, :]
        atom_gap = (atoms_moved - atoms[rows, order])[..., 1:][real].abs().max()
        bond_gap = (bonds_moved - bonds[rows[:, :, None], order[:, :, None], order[:, None, :]])[pairs].abs().max()
        symmetric = (bonds - bonds.transpose(1, 2))[pairs].abs().max()
        out[name] = {"atom_gap": float(atom_gap), "bond_gap": float(bond_gap), "bond_asymmetry": float(symmetric)}
        assert max(out[name].values()) < 2e-3, f"{name}: not equivariant, gaps {out[name]}"
    return out


def check_no_op(context: dict) -> dict:
    """3. A backbone with freshly created ion heads computes exactly what the backbone alone computes."""
    device, salts = context["device"], context["salts"]
    config = context["config"].replace(**SMALL)
    torch.manual_seed(0)
    plain = IonPairFlow(config).to(device).eval()
    batch = join(salts.batch(torch.arange(16)), salts.lone().batch(torch.arange(8)))
    state = masked(batch, config)
    out = {}
    with torch.no_grad():
        atoms, bonds = plain(state)
        for mode in EXCHANGES:
            model = IonPairFlow(config.replace(ion_heads=True, exchange=mode)).to(device).eval()
            model.load(plain.state_dict())
            atoms_heads, bonds_heads = model(state)
            real = batch.mask
            gap = max(
                float((atoms_heads - atoms)[..., 1:][real].abs().max()),
                float((bonds_heads - bonds)[real[:, :, None] & real[:, None, :]].abs().max()),
            )
            out[mode] = {"largest_logit_difference": gap, "gates": sorted(set(model.heads.gates().values()))}
            assert gap == 0.0, f"{mode}: fresh heads changed the output by {gap}"
    return out


def check_padding(context: dict) -> dict:
    """4. Each ion's loss in a mixed-size batch equals its loss in a batch of its salt alone."""
    device, salts = context["device"], context["salts"]
    sizes = salts.sizes.cpu()
    rows = torch.cat([sizes.argsort()[:6], sizes.argsort(descending=True)[:6]])  # the smallest with the largest
    out = {}
    for name, config in variants(context["config"].replace(**SMALL)).items():
        torch.manual_seed(0)
        model = wake(IonPairFlow(config).to(device)).eval()
        with torch.no_grad():
            together, terms, _ = forward(model, salts.batch(rows), 0, 0)
            alone = torch.cat([forward(model, salts.batch(rows[i : i + 1]), 0, 0)[0] for i in range(len(rows))])
        gap = float((together - alone).abs().max())
        out[name] = {"largest_loss_difference": gap}
        assert gap < 2e-4, f"{name}: padding changed a loss by {gap}"
    batch = salts.batch(rows)
    out["widths"] = {"batch": int(batch.atoms.shape[1]), "smallest_ion": int(batch.size.min())}
    state = masked(batch, context["config"])
    hidden = (state.atoms == context["config"].num_atom_classes).sum(1)
    assert bool((hidden <= batch.size).all()) and not bool((state.atoms[~batch.mask] != 0).any()), "PAD was masked"
    return out


def check_bookkeeping(context: dict) -> dict:
    """5. Halides have no bond term; an absent partner and a hidden one differ; losses are split by sign."""
    device, salts, config = context["device"], context["salts"], context["config"].replace(**SMALL)
    single = (salts.ions.size[salts.anion] == 1).nonzero()[:, 0][:8]
    assert len(single) > 0, "no monatomic anion in the data"
    torch.manual_seed(0)
    model = wake(IonPairFlow(config.replace(ion_heads=True)).to(device)).eval()
    batch = salts.batch(single)
    with torch.no_grad():
        per_ion, terms, state = forward(model, batch, 0, 0)
    halide = batch.size == 1
    assert bool((terms.bond[halide] == 0).all()) and bool((terms.hidden_bonds[halide] == 0).all())
    assert bool(torch.isfinite(per_ion).all())

    # The cation of a salt whose anion is fully hidden, against the same cation with no anion at all.
    cations = torch.arange(len(batch), device=device) % 2 == 0
    clean = State(batch.atoms, batch.bonds, batch.size, batch.sign, batch.partner, torch.ones(len(batch), device=device))
    hidden_partner = hide(clean, ~cations, config)
    absent = State(clean.atoms, clean.bonds, clean.size, clean.sign, torch.full_like(clean.partner, -1), clean.time)
    with torch.no_grad():
        gap = (model(hidden_partner)[0] - model(absent)[0])[cations][..., 1:]
        gap = float(gap[batch.mask[cations]].abs().max())
    assert gap > 1e-3, "a hidden partner and no partner look the same to the network"

    tally = Tally()
    tally.add(per_ion, terms, batch)
    report = tally.report()
    by_hand = {"cation_loss": float(per_ion[batch.sign > 0].mean()), "anion_loss": float(per_ion[batch.sign < 0].mean())}
    for name, value in by_hand.items():
        assert abs(report[name] - value) < 1e-5, f"{name}: logged {report[name]}, by hand {value}"
    return {
        "monatomic_anions_checked": int(halide.sum()),
        "their_bond_term": float(terms.bond[halide].abs().max()),
        "hidden_vs_absent_partner_logit_gap": gap,
        "per_sign_losses": {name: round(report[name], 4) for name in by_hand},
    }


def check_reveal(context: dict) -> dict:
    """6. The reveal probabilities are right, and 64 small steps give the same labels as one step."""
    device, config = context["device"], context["config"]
    one_sixth = float(reveal_probability(0.40, 0.10))
    assert abs(one_sixth - 1 / 6) < 1e-12 and abs(one_sixth * 0.90 - 0.15) < 1e-12
    left = {}
    for steps in (32, 64, 128):
        hidden, stay = 1.0, []
        for step in range(steps):
            hidden *= 1 - float(reveal_probability(step / steps, 1 / steps))
            stay.append(hidden)
        gap = max(abs(value - (1 - (step + 1) / steps)) for step, value in enumerate(stay))
        assert gap < 1e-9, f"{steps} steps: the share still hidden is off the straight line by {gap}"
        left[steps] = gap

    generator = torch.Generator().manual_seed(0)
    atom_logits = torch.randn(config.num_atom_classes, generator=generator)
    bond_logits = torch.randn(config.num_bond_classes, generator=generator)
    model = Fixed(config, atom_logits, bond_logits)
    want_atoms, want_bonds = atom_logits[1:].softmax(0), bond_logits.softmax(0)
    count, size = 3000, 12
    start = blank(
        torch.full((count,), size, device=device),
        torch.ones(count, dtype=torch.long, device=device),
        torch.full((count,), -1, device=device),
    )
    gaps = {}
    for steps in (1, 64):
        atoms, bonds = sample(model, start, steps=steps, generator=torch.Generator(device=device).manual_seed(steps))
        assert not bool((atoms == config.num_atom_classes).any() | (bonds == config.num_bond_classes).any())
        assert bool((bonds == bonds.transpose(1, 2)).all()), "bonds are not mirrored"
        got_atoms = torch.bincount(atoms.flatten(), minlength=config.num_atom_classes)[1:].cpu() / atoms.numel()
        upper = torch.ones(size, size, dtype=torch.bool).triu(1)
        got_bonds = torch.bincount(bonds[:, upper].flatten(), minlength=config.num_bond_classes).cpu()
        got_bonds = got_bonds / got_bonds.sum()
        gaps[steps] = max(float((got_atoms - want_atoms).abs().max()), float((got_bonds - want_bonds).abs().max()))
        assert gaps[steps] < 0.01, f"{steps} steps: label frequencies are {gaps[steps]} from the prediction"
    return {
        "reveal_probability_0.40_to_0.50": one_sixth,
        "times_0.90_belief": one_sixth * 0.90,
        "largest_frequency_gap_one_step": gaps[1],
        "largest_frequency_gap_64_steps": gaps[64],
    }


def check_round_trip(context: dict) -> dict:
    """7. Every IL of molecules.csv comes back: whole graph, the two blocks it is cut into, and re-encoded ions."""
    vocab = Vocab.load(IL_GRAPHS_DIR / "vocab.json")
    checked = {"ils": 0, "ions": 0, "pairs_re_encoded": 0}
    for split in ("train", "val"):
        rows = [row for row in read_table(IL_GRAPHS_DIR) if row["split"] == split]
        tensors = torch.load(IL_GRAPHS_DIR / f"{split}.pt")
        for row, x, e in zip(rows, tensors["x"].numpy(), tensors["e"].numpy()):
            whole = decode_il(x, e, vocab)
            assert whole is not None and whole.smiles == row["smiles"], f"IL graph does not decode to {row['smiles']}"
        salts = load_salts(IL_GRAPHS_DIR, split)
        reads = read_out(salts.ions.atoms, salts.ions.bonds, salts.ions.sign, vocab)
        for (smiles, reason), expected in zip(reads, salts.ions.smiles):
            assert smiles == read_ion(expected).smiles, f"block of {expected} reads as {smiles} ({reason})"
        pairs = [(row["cation"], row["anion"]) for row in rows]
        again = encode_salts(pairs, vocab, processes=1)
        assert len(again) == len(pairs), "encode_salts dropped a real IL"
        back = read_out(again.ions.atoms, again.ions.bonds, again.ions.sign, vocab)
        for (smiles, _), expected in zip(back, again.ions.smiles):
            assert smiles == read_ion(expected).smiles, f"{expected} re-encodes to {smiles}"
        checked["ils"] += len(rows)
        checked["ions"] += len(salts.ions)
        checked["pairs_re_encoded"] += len(again)
    return checked


def check_charge(context: dict) -> dict:
    """8. The charge constraint allows every real ion, forbids nothing reachable, and never double-spends."""
    device, config, salts = context["device"], context["config"], context["salts"]
    table = reachable_charges(config)
    centre = (table.shape[1] - 1) // 2
    labels = config.vocab().atom_labels()
    assert table[1, centre + 1] and table[1, centre - 1] and table[2, centre], "single charges must be reachable"
    assert not table[1, centre + 2] or any(charge == 2 for charge in config.atom_charges)

    # Real ions, drawn slot by slot with the constraint on and a network that is sure of the truth.
    ions = salts.ions
    truth = torch.nn.functional.one_hot(ions.atoms.long(), config.num_atom_classes).float()
    partner = torch.full((len(ions),), -1, device=device)
    time = torch.zeros(len(ions), device=device)
    clean = State(ions.atoms.long(), ions.bonds.long(), ions.size, ions.sign.long(), partner, time)
    hidden = hide(clean, torch.ones(len(ions), dtype=torch.bool, device=device), config)
    drawn = draw_atoms(truth, hidden.mask, hidden, config, None, table)
    wrong = (drawn != ions.atoms.long()).any(1)
    assert not bool(wrong.any()), f"the constraint forbids real ions, e.g. {ions.smiles[int(wrong.nonzero()[0])]}"
    present = {
        name: int(sum(name in labels[i] for i in ions.atoms.unique().tolist()))
        for name in ("B-", "P-", "S", "Cl-", "Br-", "I-")
    }
    assert all(present.values()), f"the data should hold B-, P-, S and the halides, found {present}"
    single = int((ions.size == 1).sum())

    # A network with no opinion, every atom revealed in the same step: the worst case for spending twice.
    count = 4000
    generator = torch.Generator().manual_seed(0)
    sizes = torch.randint(1, 31, (count,), generator=generator).to(device)
    sign = (1 - 2 * torch.randint(0, 2, (count,), generator=generator)).to(device)
    start = blank(sizes, sign, torch.full((count,), -1, device=device))
    model = Fixed(config, torch.zeros(config.num_atom_classes), torch.zeros(config.num_bond_classes))
    charges = torch.tensor(config.atom_charges, device=device)
    right = {}
    for constrain in (True, False):
        for steps in (1, 16):
            seed = torch.Generator(device=device).manual_seed(steps)
            atoms, _ = sample(model, start, steps=steps, constrain=constrain, generator=seed)
            right[constrain, steps] = float((charges[atoms].sum(1) == sign).float().mean())
    assert right[True, 1] == 1.0 and right[True, 16] == 1.0, f"charge was wrong under the constraint: {right}"
    assert right[False, 1] < 0.5, "the unconstrained control should get most charges wrong"
    return {
        "real_ions_reproduced": len(ions),
        "monatomic_ions_among_them": single,
        "right_charge_constrained_1_step": right[True, 1],
        "right_charge_constrained_16_steps": right[True, 16],
        "right_charge_unconstrained_1_step": round(right[False, 1], 3),
    }


def check_sampler(context: dict) -> dict:
    """9. The sampler runs end to end on the overfit model at 32, 64 and 128 steps and in every mode."""
    if "overfit" not in context:
        check_overfit(context)
    device, salts, config = context["device"], context["few"], context["config"]
    model = context["overfit"]["vector"]
    prior = SizePrior.from_salts(salts, smoothing=0.0)
    known = {(read_ion(c).smiles, read_ion(a).smiles) for c, a in pairs_of(salts)}
    out = {}

    def draw(count: int, seed: int, **settings) -> dict:
        """Counts of valid draws. Every draw must be a readable ion or a recorded failure, for both signs."""
        scores = score_salts(generate(model, prior, count, seed=seed, **settings), known)
        for sign in ("cation", "anion"):
            accounted = scores["valid"][f"{sign}s"] + sum(scores["failures"][sign].values())
            assert accounted == count, f"{settings}: {count - accounted} of {count} {sign} draws unaccounted for"
        return {**scores["valid"], "training_pairs": scores["novelty"]["training_pair"], "failures": scores["failures"]}

    for steps in (32, 64, 128):
        out[f"{steps} steps"] = draw(256, steps, steps=steps)
    for name, settings in {
        "guidance 2": {"guidance": 2.0},
        "charge constraint": {"constrain": True},
        "connection constraint": {"connect": True},
        "both constraints, cation first": {"constrain": True, "connect": True, "order": "cation_first"},
        "valence constraint": {"valence": True},
        "all three constraints": {"constrain": True, "connect": True, "valence": True},
        "cation first": {"order": "cation_first"},
        "anion first": {"order": "anion_first"},
        "most certain first": {"reveal": "certain"},
        "temperature 0.7": {"temperature": 0.7},
    }.items():
        out[name] = draw(128, 1, **settings)
    assert not out["charge constraint"]["failures"]["cation"].get("charge"), "charge failure under the constraint"
    for name in ("connection constraint", "both constraints, cation first"):
        pieces = [out[name]["failures"][sign].get("pieces", 0) for sign in ("cation", "anion")]
        assert not any(pieces), f"{name}: ions in pieces under the connection constraint: {pieces}"
    for name in ("valence constraint", "all three constraints"):  # with all three an ion can still end in pieces
        over = [out[name]["failures"][sign].get("valence", 0) for sign in ("cation", "anion")]
        assert not any(over), f"{name}: atoms over their valence under the valence constraint: {over}"
    assert not out["all three constraints"]["failures"]["cation"].get("charge"), "charge failure under all three"

    # One ion given, the other generated: the given ion must come back untouched.
    batch = salts.batch(torch.arange(len(salts), device=device))
    vocab = config.vocab()
    truth = read_out(batch.atoms, batch.bonds, batch.sign, vocab)
    for name, given in (("cation", batch.sign > 0), ("anion", batch.sign < 0)):
        hits = 0
        repeats = 4
        for seed in range(repeats):
            generator = torch.Generator(device=device).manual_seed(seed)
            atoms, bonds = sample(model, batch, fixed=given, generator=generator)
            assert bool((atoms[given] == batch.atoms[given]).all() & (bonds[given] == batch.bonds[given]).all())
            made = read_out(atoms, bonds, batch.sign, vocab)
            hits += sum(made[i][0] == truth[i][0] for i in (~given).nonzero()[:, 0].tolist())
        out[f"{name} given"] = {"true_partner_recovered": round(hits / (repeats * len(salts)), 3)}
    return out


CHECKS = {
    "overfit": check_overfit,
    "equivariance": check_equivariance,
    "no_op": check_no_op,
    "padding": check_padding,
    "bookkeeping": check_bookkeeping,
    "reveal": check_reveal,
    "round_trip": check_round_trip,
    "charge": check_charge,
    "sampler": check_sampler,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cpu", help="cpu is the bar every check must pass on; cuda also works")
    parser.add_argument("--only", nargs="+", choices=list(CHECKS), help="run these checks only")
    parser.add_argument("--overfit-steps", type=int, default=1200, help="training steps per exchange width in check 1")
    parser.add_argument("--json", type=Path, help="also write the measured numbers to this file")
    args = parser.parse_args()

    vocab = Vocab.load(IL_GRAPHS_DIR / "vocab.json")
    salts = load_salts(IL_GRAPHS_DIR, "train").to(args.device)
    generator = torch.Generator().manual_seed(0)
    few = salts.take(torch.randperm(len(salts), generator=generator)[:32])
    context = {
        "device": args.device,
        "config": Config.for_vocab(vocab),
        "salts": salts,
        "few": few,
        "overfit_steps": args.overfit_steps,
    }
    results, failed = {}, []
    for number, (name, check) in enumerate(CHECKS.items(), start=1):
        if args.only and name not in args.only:
            continue
        started = time.time()
        try:
            results[name] = {"passed": True, "measured": check(context)}
        except AssertionError as error:
            results[name] = {"passed": False, "error": str(error)}
            failed.append(name)
        results[name]["seconds"] = round(time.time() - started, 1)
        print(f"[{'PASS' if results[name]['passed'] else 'FAIL'}] {number} {name}  ({results[name]['seconds']} s)")
        print("       " + json.dumps(results[name].get("measured", results[name].get("error")), default=str))
    if args.json:
        args.json.write_text(json.dumps({"device": args.device, "checks": results}, indent=2, default=str) + "\n")
    if failed:
        raise SystemExit(f"FAILED: {', '.join(failed)}")
    print(f"All {len(results)} checks passed on {args.device}.")


if __name__ == "__main__":
    main()
