"""The model-result figures: denoising curves, partner benefit, validity, similarity.

Reads the evaluation reports of the article runs (variants A-D, three seeds
each) from the data volume and draws from a cached numbers file, so the plots
can be redrawn with --plot-only without the run folders.

    python figures/results.py                 # read the runs, cache, draw
    python figures/results.py --plot-only     # draw from the cache

The runs live in $OPTIMIL2_DATA/runs (the article data root on this machine).
Style follows figures/STYLE.md through figures/theme.py.
"""

import argparse
import json
import os
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from theme import GRAY, GRAY_DARK, GRAY_LIGHT, INK, ORANGE, ORANGE_SOFT, TEAL, apply_theme, desaturate, panel_letter, save

HERE = Path(__file__).parent
NUMBERS = HERE / "data" / "results_numbers.json"
OUT = HERE / "out"
SHARES = ("0.25", "0.5", "0.75")
VARIANTS = ("A", "B", "C", "D")
COLORS = {"A": "#5C6B73", "B": TEAL, "C": desaturate("#2E5E8E", 0.15), "D": desaturate("#6B4E8E", 0.25)}
LABELS = {"A": "A · no exchange", "B": "B · super node (ours)", "C": "C · atom attention", "D": "D · ours − tree feature"}


def _run_folder(root: Path, name: str) -> Path:
    found = sorted(p for p in root.glob(f"{name}_*") if p.is_dir())
    if not found:
        raise SystemExit(f"no run called {name} under {root}")
    return found[-1]


def collect(root: Path) -> dict:
    """Every number the four figures need, averaged over the three seeds."""
    numbers: dict = {"denoising": {}, "partner": {}, "validity": {}, "similarity": {}, "delta": {}}
    per_seed_atom: dict = {v: {"cation": {}, "anion": {}} for v in VARIANTS}
    for variant in VARIANTS:
        curves = {"cation": {}, "anion": {}}
        worth = {"cation": {}, "anion": {}}
        valid_rules, valid_free = [], []
        raw = {"cation": {}, "anion": {}}
        for share in SHARES:
            for sign in ("cation", "anion"):
                curves[sign][share] = {"atom": [], "f1": [], "f1_se": []}
                worth[sign][share] = {"swapped": [], "swapped_se": [], "hidden": [], "hidden_se": []}
        for seed in (0, 1, 2):
            folder = _run_folder(root, f"il_{variant}_s{seed}")
            report = json.loads((folder / "eval" / "denoising.json").read_text())["denoising"]
            for share in SHARES:
                for sign in ("cation", "anion"):
                    cell = report[sign][share]
                    curves[sign][share]["atom"].append(cell["atom_nats_per_label"])
                    per_seed_atom[variant][sign].setdefault(share, []).append(cell["atom_nats_per_label"])
                    curves[sign][share]["f1"].append(cell["bond_f1"])
                    part = cell["partner"]["atom"]
                    worth[sign][share]["swapped"].append(part["swapped_minus_true"])
                    worth[sign][share]["swapped_se"].append(part["swapped_minus_true_se"])
                    worth[sign][share]["hidden"].append(part["hidden_minus_true"])
                    worth[sign][share]["hidden_se"].append(part["hidden_minus_true_se"])
            generation = json.loads((folder / "eval" / "generation.json").read_text())["counts"]
            valid_free.append(100 * generation["valid"]["pairs"] / generation["draws"])
            rules_path = folder / "eval" / "generation_rules.json"
            if rules_path.exists():
                rules = json.loads(rules_path.read_text())["counts"]
                valid_rules.append(100 * rules["valid"]["pairs"] / rules["draws"])
        numbers["denoising"][variant] = {
            sign: {share: {
                "atom": mean(vals["atom"]), "atom_sd": stdev(vals["atom"]) if len(vals["atom"]) > 1 else 0.0,
                "f1": mean(vals["f1"]), "f1_sd": stdev(vals["f1"]) if len(vals["f1"]) > 1 else 0.0,
            } for share, vals in sign_shares.items()}
            for sign, sign_shares in curves.items()
        }
        numbers["partner"][variant] = {
            sign: {share: {
                "swapped": mean(vals["swapped"]), "swapped_sd": stdev(vals["swapped"]) if len(vals["swapped"]) > 1 else 0.0,
                "hidden": mean(vals["hidden"]), "hidden_sd": stdev(vals["hidden"]) if len(vals["hidden"]) > 1 else 0.0,
                "se": mean(vals["swapped_se"]),
            } for share, vals in sign_shares.items()}
            for sign, sign_shares in worth.items()
        }
        numbers["validity"][variant] = {
            "no_rules": mean(valid_free), "no_rules_sd": stdev(valid_free) if len(valid_free) > 1 else 0.0,
            "rules": mean(valid_rules) if valid_rules else None,
            "rules_sd": stdev(valid_rules) if len(valid_rules) > 1 else 0.0,
        }
        # Similarity is the same split reference for every variant; take seed 0.
        generation = json.loads((_run_folder(root, f"il_{variant}_s0") / "eval" / "generation.json").read_text())
        numbers["similarity"][variant] = generation["similarity"]

    # The paired difference B - A, seed by seed: the exchange's own effect.
    numbers["delta"] = {}
    for sign in ("cation", "anion"):
        numbers["delta"][sign] = {}
        for share in SHARES:
            paired = [
                b - a
                for b, a in zip(per_seed_atom["B"][sign][share], per_seed_atom["A"][sign][share])
            ]
            numbers["delta"][sign][share] = {
                "mean": mean(paired),
                "sd": stdev(paired) if len(paired) > 1 else 0.0,
                "all_negative": all(x < 0 for x in paired),
                "seeds": paired,
            }
    return numbers


# ---------------------------------------------------------------- figures

def denoising(numbers: dict, fmt: str) -> None:
    """fig9: how well an ion is filled in, against how much of it was hidden.

    Panels a and b are the absolute curves; panel c pairs B with A seed by
    seed, because the exchange's gain is smaller than the spread across
    seeds and only a paired difference can show it.
    """
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.2), gridspec_kw={"width_ratios": [1, 1, 0.85]})
    apply_theme()
    for ax, sign, letter in zip(axes[:2], ("cation", "anion"), ("a", "b")):
        for variant in ("A", "C", "D", "B"):  # ours last, on top
            cells = numbers["denoising"][variant][sign]
            xs = [float(s) for s in SHARES]
            ys = [cells[s]["atom"] for s in SHARES]
            ys_upper = [cells[s]["atom"] + cells[s]["atom_sd"] for s in SHARES]
            ys_lower = [cells[s]["atom"] - cells[s]["atom_sd"] for s in SHARES]
            ours = variant == "B"
            ax.plot(xs, ys, color=COLORS[variant], linewidth=1.0 if ours else 0.6,
                    marker="o", markersize=2.2, markeredgecolor="white", markeredgewidth=0.4,
                    label=LABELS[variant] if letter == "a" else None, zorder=5 if ours else 3)
            ax.fill_between(xs, ys_lower, ys_upper, color=COLORS[variant], alpha=0.10, linewidth=0)
        ax.set_xlabel("share of the ion's labels hidden")
        ax.set_ylabel("atom cross-entropy (nats / hidden label)")
        ax.set_xticks([0.25, 0.5, 0.75])
        ax.set_title(f"{sign}s", color=INK)
        panel_letter(ax, letter)
    axes[0].legend(loc="upper left", handlelength=1.4, borderpad=0.2)

    ax = axes[2]
    width = 0.26
    for index, share in enumerate(SHARES):
        xs = index
        for offset, sign, color in ((-width / 2 - 0.01, "cation", TEAL), (width / 2 + 0.01, "anion", ORANGE_SOFT)):
            cell = numbers["delta"][sign][share]
            ax.scatter([xs + offset], [cell["mean"]], s=16, color=color, zorder=4)
            for seed_value in cell["seeds"]:  # every seed, not just the mean
                ax.scatter([xs + offset], [seed_value], s=6, color=color, alpha=0.45, zorder=3)
            ax.vlines(xs + offset, cell["mean"] - cell["sd"], cell["mean"] + cell["sd"], color=color, linewidth=0.6, zorder=2)
    ax.axhline(0, color=GRAY, linewidth=0.5, zorder=1)
    ax.set_xticks(range(len(SHARES)))
    ax.set_xticklabels(["25%", "50%", "75%"])
    ax.set_xlabel("share hidden")
    ax.set_ylabel("B − A (nats / hidden label)")
    ax.set_title("the exchange's own gain", color=INK)
    panel_letter(ax, "c", x=-0.34)
    ax.text(0.02, 0.06, "teal cation · orange anion\ndots: the three seeds", transform=ax.transAxes,
            fontsize=5.5, color=GRAY, va="bottom")
    save(fig, OUT / f"fig9_denoising.{fmt}")
    plt.close(fig)


def partner(numbers: dict, fmt: str) -> None:
    """fig10: what the partner is worth — a wrong one versus none at all."""
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.2))
    apply_theme()
    for ax, sign, letter in zip(axes, ("cation", "anion"), ("a", "b")):
        for variant in VARIANTS:
            if variant == "A":
                continue  # scores exactly 0 in every cell, by construction
            cells = numbers["partner"][variant][sign]
            xs = [float(s) for s in SHARES]
            for key, style, alpha in (("swapped", "-", 1.0), ("hidden", "--", 0.75)):
                ys = [cells[s][key] for s in SHARES]
                sd = [cells[s][f"{key}_sd"] for s in SHARES]
                ax.plot(xs, ys, style, color=COLORS[variant], linewidth=0.9 if variant == "B" else 0.6,
                        marker="o", markersize=2.0, markeredgecolor="white", markeredgewidth=0.4, alpha=alpha,
                        label=(f"{LABELS[variant]}, wrong partner" if key == "swapped" else None) if letter == "b" else None)
                if key == "swapped":
                    ax.fill_between(xs, [y - s for y, s in zip(ys, sd)], [y + s for y, s in zip(ys, sd)],
                                    color=COLORS[variant], alpha=0.10, linewidth=0)
        ax.axhline(0, color=GRAY, linewidth=0.5, zorder=1)
        ax.set_xticks([0.25, 0.5, 0.75])
        ax.set_xlabel("share of the target ion's labels hidden")
        ax.set_ylabel("extra atom CE over the true partner")
        ax.set_title(f"{sign}s", color=INK)
        panel_letter(ax, letter)
    axes[1].legend(loc="upper left", handlelength=1.6, borderpad=0.2, fontsize=5)
    fig.text(0.5, -0.02, "solid: a substitute of the same sign, size and frequency · dashed: the partner hidden · A is exactly 0 by construction",
             fontsize=5.5, color=GRAY, ha="center")
    save(fig, OUT / f"fig10_partner.{fmt}")
    plt.close(fig)


def validity(numbers: dict, fmt: str) -> None:
    """fig11: valid pairs, with and without the three sampler rules."""
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    apply_theme()
    width = 0.36
    xs = range(len(VARIANTS))
    for offset, key, color, label in (
        (-width / 2, "no_rules", GRAY_LIGHT, "no rules"),
        (width / 2, "rules", TEAL, "charge + connection + valence"),
    ):
        values = [numbers["validity"][v][key] for v in VARIANTS]
        errors = [numbers["validity"][v][f"{key}_sd"] for v in VARIANTS]
        bars = ax.bar([x + offset for x in xs], values, width * 0.92, color=color, alpha=1.0 if key == "rules" else 0.9,
                      linewidth=0, label=label, zorder=3)
        for bar, value in zip(bars, values):
            if value is None:
                continue
            ax.text(bar.get_x() + bar.get_width() / 2, value + 1.2, f"{value:.1f}", fontsize=6, color=INK,
                    ha="center", va="bottom")
        ax.errorbar([x + offset for x in xs], values, yerr=errors, fmt="none", ecolor=INK, elinewidth=0.5, capsize=1.5, zorder=4)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([f"{v}" for v in VARIANTS])
    ax.set_xlabel("variant")
    ax.set_ylabel("valid pairs (% of draws)")
    ax.set_ylim(0, 112)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.42), ncol=2, handlelength=1.0, borderpad=0.1)
    save(fig, OUT / f"fig11_validity.{fmt}")
    plt.close(fig)


def similarity(numbers: dict, fmt: str) -> None:
    """fig12: how close generated ions sit to the training set, against real unseen ions."""
    fig, ax = plt.subplots(figsize=(3.0, 2.2))
    apply_theme()
    groups = [("generated cations", "cations", "generated", "B"), ("held-out cations", "cations", "held_out", None),
              ("generated anions", "anions", "generated", "B"), ("held-out anions", "anions", "held_out", None)]
    positions = [0, 1, 2.6, 3.6]
    for x, (label, sign, which, variant) in zip(positions, groups):
        stats = numbers["similarity"]["B" if variant is None else variant][which][sign]
        real = variant is None
        left, right = stats["q25"], stats["q75"]
        ax.plot([x, x], [left, right], color=GRAY_DARK if real else TEAL, linewidth=1.0, zorder=2)
        ax.scatter([x], [stats["median"]], s=22, color=GRAY_DARK if real else TEAL, zorder=3)
        ax.text(x, stats["median"] - 0.085, f"{stats['median']:.2f}", fontsize=5.5, color=INK, ha="center", va="top")
    ax.set_xticks(positions)
    ax.set_xticklabels(["gen.\ncations", "real unseen\ncations", "gen.\nanions", "real unseen\nanions"])
    ax.set_ylabel("Tanimoto to nearest training ion")
    ax.set_ylim(0, 1.02)
    save(fig, OUT / f"fig12_similarity.{fmt}")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plot-only", action="store_true", help="draw from the cached numbers file")
    parser.add_argument("--format", default="pdf", choices=("pdf", "png"))
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    (HERE / "data").mkdir(exist_ok=True)
    if args.plot_only:
        numbers = json.loads(NUMBERS.read_text())
    else:
        root = Path(os.environ.get("OPTIMIL2_DATA", HERE.parent / "data")) / "runs"
        numbers = collect(root)
        NUMBERS.write_text(json.dumps(numbers, indent=1) + "\n")
        print(f"numbers -> {NUMBERS}")
    for draw in (denoising, partner, validity, similarity):
        draw(numbers, args.format)
        print(f"drew {draw.__name__}")


if __name__ == "__main__":
    main()