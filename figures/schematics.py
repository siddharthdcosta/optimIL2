"""Schematic figures for the blog post: the representation, the exchange, the training stages.

    6  representation   a salt as the model sees it: two blocks of atoms, labels inside each block only
    7  exchange         what crosses between the two ions in variants A, B and C
    8  training stages  the three stages, what each trains, and the sampler they lead to

These draw structure, not measurements, so no numbers file sits behind them.
The counts in figure 8 are the constants below, each with its source. Every
schematic is laid out in inches on a canvas of its own size, so a font size in
points and a distance on the page can be compared directly. Style follows
figures/STYLE.md through figures/theme.py.

    python figures/schematics.py                  # all three, as PDF and PNG
    python figures/schematics.py --only exchange  # one of them
"""
import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import theme
from theme import GRAY, GRAY_DARK, GRAY_LIGHT, INK, ORANGE_SOFT, TEAL

OUT = Path(__file__).resolve().parent / "out"

# Counts of the article runs (docs/experiment_results.md), read from the run folders.
SINGLE_IONS = 1_215_692  # training ions of the PubChem build the backbone was pretrained on (its stats.json)
PUBCHEM_SALTS = 200_000  # PubChem salts given to the pair stage ("pairs" in its run.json), of 200,737 that pass the filter
IL_SALTS = 6_041  # ILGen training salts; 798 more are held out
MEASURED_SALTS = 860  # salts with a usable melting point, which the scorer is trained and tested on (docs/model_results.md)

NOTE = theme.TICK  # 6 pt: the running text of a schematic
ATOM = 0.15  # diameter of an atom, inches
DASH = (0, (2.5, 2))


def canvas(width: float, height: float):
    """A figure covered by one axes whose units are inches, (0, 0) at the bottom left."""
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")
    return fig, ax


def area(across: float) -> float:
    """The scatter size of a marker `across` inches wide."""
    return (across * 72) ** 2


def frame(ax, left, bottom, right, top, face="none", edge=GRAY_LIGHT, radius=0.06, dashed=False) -> None:
    ax.add_patch(FancyBboxPatch(
        (left, bottom), right - left, top - bottom, boxstyle=f"round,pad=0,rounding_size={radius}",
        facecolor=face, edgecolor=edge, linewidth=0.7, linestyle=DASH if dashed else "solid", zorder=1,
    ))


def arrow(ax, start, end, color=INK, width=0.6, head=True, gaps=(0.0, 0.0), dashed=False, alpha=1.0) -> None:
    """A straight arrow; `gaps` are the inches left free at its start and its end."""
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>" if head else "-", mutation_scale=5, color=color, linewidth=width, alpha=alpha,
        shrinkA=gaps[0] * 72, shrinkB=gaps[1] * 72, linestyle=DASH if dashed else "solid", zorder=2,
    ))


def atom(ax, x, y, color, label="") -> None:
    ax.scatter([x], [y], s=area(ATOM), color=color, linewidths=0, zorder=3)
    if label:
        ax.text(x, y, label, color="white", fontsize=NOTE, fontweight="bold", ha="center", va="center_baseline", zorder=4)


def note(ax, x, y, text, color=GRAY_DARK, size=NOTE, **keywords) -> None:
    ax.text(x, y, text, fontsize=size, color=color, **{"va": "center", "linespacing": 1.35, **keywords})


# ---------- 6: the representation ----------

def representation():
    from rdkit import Chem
    from rdkit.Chem import rdDepictor

    fig, ax = canvas(5.2, 2.56)
    top, bottom = 2.48, 0.88
    blocks = (("cation block", "CCn1cc[n+](C)c1", TEAL, 0.08, 2.38), ("anion block", "N#C[N-]C#N", ORANGE_SOFT, 2.82, 5.12))
    low, high = bottom + 0.18, top - 0.50  # between these the atom centres sit, under the two header lines

    def span(points, axis):
        values = [point[axis] for point in points]
        return max(values) - min(values)

    drawings = []
    for _, smiles, *_ in blocks:
        mol = Chem.MolFromSmiles(smiles)
        Chem.Kekulize(mol, clearAromaticFlags=True)  # the repo's convention: explicit single and double bonds
        rdDepictor.Compute2DCoords(mol)
        place = mol.GetConformer()
        points = [(place.GetAtomPosition(i).x, place.GetAtomPosition(i).y) for i in range(mol.GetNumAtoms())]
        if span(points, 1) > span(points, 0):
            points = [(y, -x) for x, y in points]  # lay a tall drawing on its side
        drawings.append((mol, points))
    # One scale for both ions, so that a bond is the same length in both blocks.
    scale = min(0.21, *(min((right - left - 0.5) / span(points, 0), (high - low) / max(span(points, 1), 1e-6))
                        for (_, points), (*_, left, right) in zip(drawings, blocks)))

    orders = {Chem.BondType.SINGLE: 1, Chem.BondType.DOUBLE: 2, Chem.BondType.TRIPLE: 3}
    for (mol, points), (name, _, color, left, right) in zip(drawings, blocks):
        frame(ax, left, bottom, right, top)
        middle = (left + right) / 2
        note(ax, middle, top - 0.15, name, color=INK, size=theme.LABEL, ha="center")
        note(ax, middle, top - 0.31, f"{mol.GetNumAtoms()} heavy atoms: the size is drawn first", color=GRAY, ha="center")
        shift_x = middle - scale * (max(x for x, _ in points) + min(x for x, _ in points)) / 2
        shift_y = (low + high) / 2 - scale * (max(y for _, y in points) + min(y for _, y in points)) / 2
        placed = [(shift_x + scale * x, shift_y + scale * y) for x, y in points]
        for bond in mol.GetBonds():
            (x1, y1), (x2, y2) = placed[bond.GetBeginAtomIdx()], placed[bond.GetEndAtomIdx()]
            length = math.hypot(x2 - x1, y2 - y1)
            across_x, across_y = -(y2 - y1) / length, (x2 - x1) / length
            lines = orders[bond.GetBondType()]
            for line in range(lines):  # one line per bond order, side by side
                offset = (line - (lines - 1) / 2) * 0.04
                ax.plot([x1 + across_x * offset, x2 + across_x * offset], [y1 + across_y * offset, y2 + across_y * offset],
                        color=INK, linewidth=0.9, solid_capstyle="butt", zorder=2)
        for (x, y), member in zip(placed, mol.GetAtoms()):
            atom(ax, x, y, color, member.GetSymbol() + {1: "⁺", -1: "⁻"}.get(member.GetFormalCharge(), ""))

    gap = (blocks[0][4] + blocks[1][3]) / 2
    ax.plot([gap, gap], [bottom + 0.08, top - 0.08], color=GRAY, linewidth=0.7, linestyle=DASH, zorder=2)

    rows = (0.64, 0.41, 0.18)  # the key
    atom(ax, 0.26, rows[0], TEAL, "N⁺")
    note(ax, 0.46, rows[0], "atom label: one class per atom, its element together with its formal charge", color=INK)
    for offset in (-0.02, 0.02):
        ax.plot([0.14, 0.38], [rows[1] + offset] * 2, color=INK, linewidth=0.9, solid_capstyle="butt")
    note(ax, 0.46, rows[1], "bond label: one class per pair of atoms of the same ion: none, single, double or triple", color=INK)
    ax.plot([0.14, 0.38], [rows[2]] * 2, color=GRAY, linewidth=0.7, linestyle=DASH)
    note(ax, 0.46, rows[2], "no label joins an atom of the cation to an atom of the anion", color=INK)
    return fig


# ---------- 7: the exchange ----------

def exchange():
    panel, foot = 1.34, 0.44
    fig, ax = canvas(5.2, 3 * panel + foot - 0.12)  # the top panel needs no room above its capsule
    cation_atoms, cation_node = [2.92 + 0.22 * i for i in range(6)], 4.28
    anion_node, anion_atoms = 3.72, [3.98 + 0.22 * i for i in range(5)]
    reach = ATOM / 2 + 0.012  # where an arrow stops short of an atom
    panels = (
        ("a", "A · no exchange",
         "each atom receives a learned constant\nwhere the partner's message would be.\nthe control: same shapes, no partner."),
        ("b", "B · super-node exchange (ours)",
         "the partner's super node goes through\none linear map and a gate, and is added\nto every atom of the other ion."),
        ("c", "C · atom-level attention", "every atom of one ion attends over\nevery atom of the other."),
    )
    for index, (letter, title, text) in enumerate(panels):
        base = foot + (2 - index) * panel
        upper, lower, middle = base + 1.00, base + 0.30, base + 0.65
        ax.text(0.06, upper, letter, fontsize=theme.LETTER, fontweight="bold", va="center")
        note(ax, 0.28, upper, title, color=INK, size=theme.LABEL)
        note(ax, 0.28, upper - 0.16, text, va="top")

        # The two ions. A capsule holds what attends to each other: an ion's atoms and its super node.
        frame(ax, 2.78, upper - 0.14, 4.42, upper + 0.14, radius=0.14)
        frame(ax, 3.58, lower - 0.14, 5.00, lower + 0.14, radius=0.14)
        for x in cation_atoms:
            atom(ax, x, upper, TEAL)
        for x in anion_atoms:
            atom(ax, x, lower, ORANGE_SOFT)
        for x, y, color in ((cation_node, upper, TEAL), (anion_node, lower, ORANGE_SOFT)):
            ax.scatter([x], [y], s=area(0.10), marker="D", facecolor="white", edgecolor=color, linewidth=1.0, zorder=3)
        note(ax, 2.70, upper, "cation", ha="right")
        note(ax, 3.50, lower, "anion", ha="right")
        note(ax, 4.50, upper, "super node", color=GRAY)

        if letter == "a":  # a constant for each sign; nothing leaves either ion
            for x, targets, y in ((anion_node, cation_atoms, upper), (cation_node, anion_atoms, lower)):
                ax.scatter([x], [middle], s=area(0.085), marker="s", color=GRAY, linewidths=0, zorder=3)
                for target in targets:
                    arrow(ax, (x, middle), (target, y), color=GRAY, width=0.5, gaps=(0.06, reach))
            note(ax, 4.40, middle + 0.075, "learned constant", color=GRAY)
        elif letter == "b":  # each super node goes to every atom of the other ion, in the sender's colour
            for target in anion_atoms:
                arrow(ax, (cation_node, upper), (target, lower), color=TEAL, width=0.8, gaps=(0.085, reach))
            for target in cation_atoms:
                arrow(ax, (anion_node, lower), (target, upper), color=ORANGE_SOFT, width=0.8, gaps=(0.085, reach))
        else:  # every atom with every atom of the other ion
            for start in cation_atoms:
                for end in anion_atoms:
                    arrow(ax, (start, upper), (end, lower), color=GRAY_DARK, width=0.35, head=False, gaps=(reach, reach), alpha=0.6)

    note(ax, 2.6, 0.21, "inside a capsule the atoms and the ion's super node attend to each other, in every layer.\n"
                        "what crosses between the two ions does so in the last two layers only.", color=GRAY, ha="center")
    return fig


# ---------- 8: the training stages ----------

def pipeline():
    fig, ax = canvas(6.0, 1.92)
    box, gap, left = 1.30, 0.24, 0.05
    top, bottom = 1.86, 0.92
    looks = {  # how a part of the network is drawn in a stage
        "trained": dict(face=TEAL, edge=TEAL, dashed=False, text="white"),
        "frozen": dict(face=GRAY_LIGHT, edge=GRAY_LIGHT, dashed=False, text=INK),
        "absent": dict(face="none", edge=GRAY, dashed=True, text=GRAY),
    }

    def part(x, y, name, state, wide=0.55, high=0.20):
        look = looks[state]
        frame(ax, x, y - high / 2, x + wide, y + high / 2, face=look["face"], edge=look["edge"], radius=high / 2, dashed=look["dashed"])
        if name:
            note(ax, x + wide / 2, y, name, color=look["text"], size=5.5, ha="center", va="center_baseline", zorder=4)

    stages = (
        ("single ions", f"{SINGLE_IONS:,} pubchem ions", ("trained", "absent")),
        ("ion pairs", f"{PUBCHEM_SALTS:,} pubchem salts", ("trained", "trained")),
        ("ionic liquids", f"{IL_SALTS:,} ilgen salts", ("frozen", "trained")),
    )
    for index, (title, data, (backbone, heads)) in enumerate(stages):
        x = left + index * (box + gap)
        frame(ax, x, bottom, x + box, top, face="#F4F4F4", edge=GRAY_LIGHT)
        ax.scatter([x + 0.16], [top - 0.19], s=area(0.16), color=TEAL, linewidths=0, zorder=3)
        ax.text(x + 0.16, top - 0.19, str(index + 1), color="white", fontsize=theme.VALUE, fontweight="bold",
                ha="center", va="center_baseline", zorder=4)
        note(ax, x + 0.30, top - 0.19, title, color=INK, size=theme.LABEL)
        note(ax, x + 0.08, top - 0.43, data)
        part(x + 0.08, bottom + 0.20, "backbone", backbone)
        part(x + 0.67, bottom + 0.20, "ion heads", heads)
        arrow(ax, (x + box, (top + bottom) / 2), (x + box + gap, (top + bottom) / 2), width=0.7, gaps=(0.03, 0.03))

    x = left + 3 * (box + gap)  # what the three stages lead to
    frame(ax, x, bottom, x + box, top, edge=GRAY)
    note(ax, x + 0.08, top - 0.19, "sampling", color=INK, size=theme.LABEL)
    note(ax, x + 0.08, top - 0.43, "two sizes in, a salt out")
    note(ax, x + 0.08, bottom + 0.21, "optional rules: charge,\nconnection, valence")

    part(0.05, 0.70, "", "trained", wide=0.26, high=0.11)  # the key
    note(ax, 0.37, 0.70, "trained in this stage")
    part(1.52, 0.70, "", "frozen", wide=0.26, high=0.11)
    note(ax, 1.84, 0.70, "frozen")
    part(2.36, 0.70, "", "absent", wide=0.26, high=0.11)
    note(ax, 2.68, 0.70, "not added yet")
    note(ax, 0.05, 0.42, "backbone: a graph transformer over the atoms and atom pairs of one ion", color=GRAY)
    note(ax, 0.05, 0.24, "ion heads: adapters for each sign, and the exchange between the two ions", color=GRAY)

    frame(ax, 3.74, 0.08, x + box, 0.56, edge=GRAY_LIGHT)  # the scorer, a model of its own
    note(ax, 3.84, 0.41, "melting-point scorer", color=INK, size=theme.LABEL)
    note(ax, 3.84, 0.22, f"trained apart, on {MEASURED_SALTS} measured salts")
    arrow(ax, (5.36, 0.56), (5.36, bottom), color=GRAY, gaps=(0.02, 0.03), dashed=True)
    note(ax, 5.28, 0.74, "scores the samples", color=GRAY, ha="right")
    return fig


FIGURES = {"representation": ("fig6_representation", representation), "exchange": ("fig7_exchange", exchange),
           "pipeline": ("fig8_pipeline", pipeline)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", choices=sorted(FIGURES), help="draw a single schematic")
    args = parser.parse_args()
    theme.apply_theme()
    OUT.mkdir(exist_ok=True)
    for name, (file, make) in FIGURES.items():
        if args.only in (None, name):
            fig = make()
            for suffix in ("pdf", "png"):
                print(f"[figures] saved {theme.save(fig, OUT / f'{file}.{suffix}')}")
            plt.close(fig)


if __name__ == "__main__":
    main()
