"""Schematic figures for the blog post: the representation, the exchange, the training stages, generation.

    6   representation   a salt as the model sees it: two blocks of atoms, labels inside each block only
    7   exchange         what crosses between the two ions in variants A, B and C
    8   training stages  the three stages, what each trains, and the sampler they lead to
    13  generation       a salt at four moments of sampling, from every label hidden to none (an illustration)
    15  architecture     variant B from input to output: layers 1 to 6, then layers 7 and 8 with the exchange

These draw structure, not measurements, so no numbers file sits behind them.
The counts in figure 8 are the constants below, each with its source. Every
schematic is laid out in inches on a canvas of its own size, so a font size in
points and a distance on the page can be compared directly. Style follows
figures/STYLE.md through figures/theme.py.

    python figures/schematics.py                  # all five, as PDF and PNG
    python figures/schematics.py --only exchange  # one of them
"""
import argparse
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import theme
from theme import GRAY, GRAY_DARK, GRAY_LIGHT, INK, ORANGE_SOFT, TEAL

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "data"))
from make_figures import short  # noqa: E402  counts as the data figures write them: 1.2M, 190k, 6.0k

OUT = HERE / "out"

# What each stage of the article runs trains on, after its hold-out (docs/experiment_results.md).
SINGLE_IONS = 1_215_692  # training split of the PubChem ion build the backbone was pretrained on (its stats.json)
# Mean of the three seeds (189,921 to 190,295). A pair run is given 200,000 of the 200,737 filtered
# salts ("pairs" in its run.json); 416 or 417 cannot be encoded and the salts of 5% of the cations are held out.
PUBCHEM_SALTS = 190_167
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


def atom(ax, x, y, color, label="", across=ATOM, size=NOTE) -> None:
    ax.scatter([x], [y], s=area(across), color=color, linewidths=0, zorder=3)
    if label:
        ax.text(x, y, label, color="white", fontsize=size, fontweight="bold", ha="center", va="center_baseline", zorder=4)


def note(ax, x, y, text, color=GRAY_DARK, size=NOTE, **keywords) -> None:
    ax.text(x, y, text, fontsize=size, color=color, **{"va": "center", "linespacing": 1.35, **keywords})


# ---------- the example salt of figures 6 and 13 ----------

# 1-ethyl-3-methylimidazolium dicyanamide, a textbook ionic liquid.
SALT = (("cation block", "CCn1cc[n+](C)c1", TEAL), ("anion block", "N#C[N-]C#N", ORANGE_SOFT))


def span(points, axis: int) -> float:
    values = [point[axis] for point in points]
    return max(values) - min(values)


def ion_drawing(smiles: str):
    """(atom labels, bonds as (atom, atom, order), 2D points) of one ion, drawn wider than tall."""
    from rdkit import Chem
    from rdkit.Chem import rdDepictor

    mol = Chem.MolFromSmiles(smiles)
    Chem.Kekulize(mol, clearAromaticFlags=True)  # the repo's convention: explicit single and double bonds
    rdDepictor.Compute2DCoords(mol)
    place = mol.GetConformer()
    points = [(place.GetAtomPosition(i).x, place.GetAtomPosition(i).y) for i in range(mol.GetNumAtoms())]
    if span(points, 1) > span(points, 0):
        points = [(y, -x) for x, y in points]  # lay a tall drawing on its side
    labels = [member.GetSymbol() + {1: "⁺", -1: "⁻"}.get(member.GetFormalCharge(), "") for member in mol.GetAtoms()]
    orders = {Chem.BondType.SINGLE: 1, Chem.BondType.DOUBLE: 2, Chem.BondType.TRIPLE: 3}
    bonds = [(link.GetBeginAtomIdx(), link.GetEndAtomIdx(), orders[link.GetBondType()]) for link in mol.GetBonds()]
    return labels, bonds, points


def centred(points, scale: float, x: float, y: float):
    """The points at `scale` inches per unit, with their bounding box centred on (x, y)."""
    shift_x = x - scale * (max(px for px, _ in points) + min(px for px, _ in points)) / 2
    shift_y = y - scale * (max(py for _, py in points) + min(py for _, py in points)) / 2
    return [(shift_x + scale * px, shift_y + scale * py) for px, py in points]


def bond(ax, start, end, order: int, apart=0.04, width=0.9) -> None:
    """A bond as one line per bond order, side by side."""
    (x1, y1), (x2, y2) = start, end
    length = math.hypot(x2 - x1, y2 - y1)
    across_x, across_y = -(y2 - y1) / length, (x2 - x1) / length
    for line in range(order):
        offset = (line - (order - 1) / 2) * apart
        ax.plot([x1 + across_x * offset, x2 + across_x * offset], [y1 + across_y * offset, y2 + across_y * offset],
                color=INK, linewidth=width, solid_capstyle="butt", zorder=2)


# ---------- 6: the representation ----------

def representation():
    fig, ax = canvas(5.2, 1.72)
    top, bottom = 1.64, 0.08
    edges = ((0.08, 2.38), (2.82, 5.12))  # left and right of the two blocks
    low, high = bottom + 0.20, top - 0.52  # between these the atom centres sit, under the two header lines
    drawings = [ion_drawing(smiles) for _, smiles, _ in SALT]
    # One scale for both ions, so that a bond is the same length in both blocks.
    scale = min(0.21, *(min((right - left - 0.5) / span(points, 0), (high - low) / max(span(points, 1), 1e-6))
                        for (*_, points), (left, right) in zip(drawings, edges)))
    for (labels, bonds, points), (name, _, color), (left, right) in zip(drawings, SALT, edges):
        frame(ax, left, bottom, right, top)
        middle = (left + right) / 2
        note(ax, middle, top - 0.15, name, color=INK, size=theme.LABEL, ha="center")
        note(ax, middle, top - 0.31, f"{len(labels)} heavy atoms", color=GRAY, ha="center")
        placed = centred(points, scale, middle, (low + high) / 2)
        for first, second, order in bonds:
            bond(ax, placed[first], placed[second], order)
        for (x, y), label in zip(placed, labels):
            atom(ax, x, y, color, label)

    gap = (edges[0][1] + edges[1][0]) / 2
    ax.plot([gap, gap], [bottom + 0.08, top - 0.08], color=GRAY, linewidth=0.7, linestyle=DASH, zorder=2)  # no label crosses
    return fig


# ---------- 7: the exchange ----------

def exchange():
    pitch = 1.30  # from one panel to the next
    fig, ax = canvas(4.9, 2 * pitch + 1.14)
    cation_atoms, cation_node = [2.62 + 0.22 * i for i in range(6)], 3.98
    anion_node, anion_atoms = 3.42, [3.68 + 0.22 * i for i in range(5)]
    reach = ATOM / 2 + 0.012  # where an arrow stops short of an atom
    panels = (("a", "A · no exchange"), ("b", "B · super-node exchange (ours)"), ("c", "C · atom-level attention"))
    for index, (letter, title) in enumerate(panels):
        base = (2 - index) * pitch - 0.08
        upper, lower, middle = base + 1.00, base + 0.30, base + 0.65
        ax.text(0.06, middle, letter, fontsize=theme.LETTER, fontweight="bold", va="center")
        note(ax, 0.28, middle, title, color=INK, size=theme.LABEL)

        # The two ions. A capsule holds what attends to each other: an ion's atoms and its super node.
        frame(ax, 2.48, upper - 0.14, 4.12, upper + 0.14, radius=0.14)
        frame(ax, 3.28, lower - 0.14, 4.70, lower + 0.14, radius=0.14)
        for x in cation_atoms:
            atom(ax, x, upper, TEAL)
        for x in anion_atoms:
            atom(ax, x, lower, ORANGE_SOFT)
        for x, y, color in ((cation_node, upper, TEAL), (anion_node, lower, ORANGE_SOFT)):
            ax.scatter([x], [y], s=area(0.10), marker="D", facecolor="white", edgecolor=color, linewidth=1.0, zorder=3)
        note(ax, 2.40, upper, "cation", ha="right")
        note(ax, 3.20, lower, "anion", ha="right")
        note(ax, 4.20, upper, "super node", color=GRAY)

        if letter == "a":  # a constant for each sign; nothing leaves either ion
            for x, targets, y in ((anion_node, cation_atoms, upper), (cation_node, anion_atoms, lower)):
                ax.scatter([x], [middle], s=area(0.085), marker="s", color=GRAY, linewidths=0, zorder=3)
                for target in targets:
                    arrow(ax, (x, middle), (target, y), color=GRAY, width=0.5, gaps=(0.06, reach))
            note(ax, 4.10, middle + 0.075, "learned constant", color=GRAY)
        elif letter == "b":  # each super node goes to every atom of the other ion, in the sender's colour
            for target in anion_atoms:
                arrow(ax, (cation_node, upper), (target, lower), color=TEAL, width=0.8, gaps=(0.085, reach))
            for target in cation_atoms:
                arrow(ax, (anion_node, lower), (target, upper), color=ORANGE_SOFT, width=0.8, gaps=(0.085, reach))
        else:  # every atom with every atom of the other ion
            for start in cation_atoms:
                for end in anion_atoms:
                    arrow(ax, (start, upper), (end, lower), color=GRAY_DARK, width=0.35, head=False, gaps=(reach, reach), alpha=0.6)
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
        ("single ions", f"{short(SINGLE_IONS)} pubchem ions", ("trained", "absent")),
        ("ion pairs", f"{short(PUBCHEM_SALTS)} pubchem salts", ("trained", "trained")),
        ("ionic liquids", f"{short(IL_SALTS)} ilgen salts", ("frozen", "trained")),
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

    key = 0.32  # the key to the colours, level with the scorer
    part(0.05, key, "", "trained", wide=0.26, high=0.11)
    note(ax, 0.37, key, "trained in this stage")
    part(1.52, key, "", "frozen", wide=0.26, high=0.11)
    note(ax, 1.84, key, "frozen")
    part(2.36, key, "", "absent", wide=0.26, high=0.11)
    note(ax, 2.68, key, "not added yet")

    frame(ax, 3.74, 0.08, x + box, 0.56, edge=GRAY_LIGHT)  # the scorer, a model of its own
    note(ax, 3.84, 0.41, "melting-point scorer", color=INK, size=theme.LABEL)
    note(ax, 3.84, 0.22, f"trained apart, on {MEASURED_SALTS} measured salts")
    arrow(ax, (5.36, 0.56), (5.36, bottom), color=GRAY, gaps=(0.02, 0.03), dashed=True)
    note(ax, 5.28, 0.74, "scores the samples", color=GRAY, ha="right")
    return fig


# ---------- 13: generation ----------

def generation():
    """The example salt at four moments of sampling, from every label hidden to none.

    An illustration, not a run of the model: the labels that appear are those
    of the example salt, where the sampler would draw each from the network's
    prediction. What is as in the sampler: both sizes are known from the
    start, every atom and every pair of atoms of an ion has one label, each
    label is revealed at a moment of its own, uniform in time and independent
    of the others, and once revealed it stays. A pair revealed as "no bond"
    simply disappears.
    """
    import random

    moments = (0.0, 0.35, 0.7, 1.0)
    wide, high, gap, left, top = 1.12, 1.30, 0.34, 0.06, 1.84
    fig, ax = canvas(2 * left + len(moments) * wide + (len(moments) - 1) * gap, 1.90)
    small = dict(across=0.135, size=5.5)
    dots = (0, (1, 1.8))
    draw = random.Random(7)
    ions = []
    for (_, smiles, color), centre in zip(SALT, (top - 0.42, top - 1.02)):
        labels, bonds, points = ion_drawing(smiles)
        pairs = [(first, second) for first in range(len(labels)) for second in range(first + 1, len(labels))]
        ions.append(dict(
            labels=labels, points=points, color=color, centre=centre,
            orders={(min(first, second), max(first, second)): order for first, second, order in bonds},
            atom_moment=[draw.random() for _ in labels], pair_moment={pair: draw.random() for pair in pairs},
        ))

    for index, moment in enumerate(moments):
        x = left + index * (wide + gap)
        frame(ax, x, top - high, x + wide, top)
        revealed = labels_in_all = 0
        for ion in ions:
            placed = centred(ion["points"], 0.135, x + wide / 2, ion["centre"])
            for (first, second), when in ion["pair_moment"].items():
                labels_in_all += 1
                if when > moment:  # still hidden: any bond, or none
                    ax.plot(*zip(placed[first], placed[second]), color=GRAY, linewidth=0.45, linestyle=dots, zorder=1.5)
                    continue
                revealed += 1
                if (first, second) in ion["orders"]:
                    bond(ax, placed[first], placed[second], ion["orders"][first, second], apart=0.032, width=0.8)
            for (px, py), label, when in zip(placed, ion["labels"], ion["atom_moment"]):
                labels_in_all += 1
                if when > moment:
                    ax.scatter([px], [py], s=area(small["across"]), facecolor="white", edgecolor=GRAY, linewidth=0.6, zorder=3)
                else:
                    revealed += 1
                    atom(ax, px, py, ion["color"], label, **small)
        note(ax, x + wide / 2, top - high - 0.13, f"{revealed / labels_in_all:.0%} of labels revealed", ha="center")
        if index < len(moments) - 1:
            arrow(ax, (x + wide, top - high / 2), (x + wide + gap, top - high / 2), width=0.7, gaps=(0.05, 0.05))

    key = 0.15
    ax.scatter([left + 0.08], [key], s=area(small["across"]), facecolor="white", edgecolor=GRAY, linewidth=0.6, zorder=3)
    note(ax, left + 0.20, key, "atom label still hidden")
    ax.plot([left + 1.62, left + 1.90], [key, key], color=GRAY, linewidth=0.45, linestyle=dots)
    note(ax, left + 1.98, key, "bond label still hidden")
    return fig


# ---------- 15: the architecture of variant B ----------

def architecture():
    """Variant B from input to output: six layers in which the ions do not meet, then two in which they exchange.

    Both ions pass through the same network (grey). What differs by sign is
    drawn in the ion's colour: the adapter of every layer, and the exchange of
    the last two, where the partner's super node goes through one linear map
    and a gate and is added to every atom before the layer's pair update.
    """
    fig, ax = canvas(5.78, 2.54)
    half, pad, shared = 0.18, 0.06, "#EFEFEF"

    def step(left, right, y, text, face=shared, ink=INK):
        frame(ax, left, y - half, right, y + half, face=face, edge=face, radius=0.04)
        note(ax, (left + right) / 2, y, text, color=ink, size=5.5, ha="center", linespacing=1.2, zorder=4)

    def layers(x, y, color, exchange):
        """One group of layers from `x` on; returns (its right edge, the middle of its attention step, where the exchange adds)."""
        start, adds = x, None
        x += pad
        attention = x + 0.26
        step(x, x + 0.52, y, "attention\nin the ion")
        x += 0.52 + pad
        step(x, x + 0.44, y, "adapter", face=color, ink="white")
        x += 0.44 + pad
        if exchange:
            adds = x + 0.08
            ax.scatter([adds], [y], s=area(0.15), facecolor="white", edgecolor=INK, linewidth=0.7, zorder=3)
            ax.text(adds, y, "+", fontsize=theme.LABEL, ha="center", va="center_baseline", zorder=4)
            x += 0.16 + pad
        step(x, x + 0.42, y, "pair\nupdate")
        x += 0.42 + pad
        frame(ax, start, y - half - 0.08, x, y + half + 0.08)
        return x, attention, adds

    lanes = ((2.00, TEAL, "cation", -1), (0.70, ORANGE_SOFT, "anion", 1))  # the last: which way the other ion lies
    for y, color, name, _ in lanes:
        note(ax, 0.05, y, f"{name},\npartly hidden", color=INK)
        arrow(ax, (0.62, y), (0.74, y), gaps=(0.01, 0.01))
        step(0.74, 1.16, y, "embed")
        arrow(ax, (1.16, y), (1.30, y), gaps=(0.01, 0.01))
        first, _, _ = layers(1.30, y, color, exchange=False)
        arrow(ax, (first, y), (first + 0.16, y), gaps=(0.01, 0.01))
        last, attention, adds = layers(first + 0.16, y, color, exchange=True)
        for offset, text in ((0.13, "atom labels"), (-0.13, "bond labels")):
            arrow(ax, (last, y), (last + 0.14, y + offset), gaps=(0.01, 0.01))
            frame(ax, last + 0.14, y + offset - 0.09, last + 0.80, y + offset + 0.09, face=shared, edge=shared, radius=0.04)
            note(ax, last + 0.47, y + offset, text, color=INK, size=5.5, ha="center", zorder=4)
    note(ax, (1.30 + first) / 2, 2.40, "layers 1 to 6", color=INK, size=theme.LABEL, ha="center")
    note(ax, (first + 0.16 + last) / 2, 2.40, "layers 7 and 8", color=INK, size=theme.LABEL, ha="center")

    # The exchange: each ion's super node leaves its attention step and is added to the atoms of the other ion.
    middle = (lanes[0][0] + lanes[1][0]) / 2
    for (y, color, _, way), (other, *_) in zip(lanes, lanes[::-1]):
        edge = y + way * (half + 0.08)  # the side of the group that faces the other ion
        node = edge + way * 0.14
        ax.plot([attention, attention], [y + way * half, node], color=color, linewidth=0.8, zorder=2)
        ax.scatter([attention], [node], s=area(0.10), marker="D", facecolor="white", edgecolor=color, linewidth=1.0, zorder=3)
        note(ax, attention - 0.09, node, "super node", color=GRAY, ha="right")
        turn = middle + way * 0.13  # past the middle, so that the two messages cross once and then run apart
        ax.plot([attention, adds], [node, turn], color=color, linewidth=0.8, solid_capstyle="round", zorder=2)
        arrow(ax, (adds, turn), (adds, other), color=color, width=0.8, gaps=(0.0, 0.085))
    note(ax, adds + 0.10, middle, "one linear map,\nthen a gate", color=GRAY, size=5.5)

    key = 0.17
    frame(ax, 0.05, key - 0.06, 0.31, key + 0.06, face=shared, edge=shared, radius=0.04)
    note(ax, 0.39, key, "the same weights for both ions")
    for left, color in ((2.10, TEAL), (2.26, ORANGE_SOFT)):
        frame(ax, left, key - 0.06, left + 0.13, key + 0.06, face=color, edge=color, radius=0.04)
    note(ax, 2.47, key, "its own weights for each sign")
    return fig


FIGURES = {"representation": ("fig6_representation", representation), "exchange": ("fig7_exchange", exchange),
           "pipeline": ("fig8_pipeline", pipeline), "generation": ("fig13_generation", generation),
           "architecture": ("fig15_architecture", architecture)}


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
