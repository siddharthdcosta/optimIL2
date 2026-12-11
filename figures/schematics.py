"""Schematic figures for the blog post: the representation, the exchange, the training pipeline.

Unlike the data figures (figures/data/make_figures.py) these draw diagrams,
not measured numbers, so there is no numbers file behind them. Style follows
figures/STYLE.md through figures/theme.py; each figure is saved as PDF (the
house format) and PNG (for the blog).

Usage:
    python figures/schematics.py                  # all three
    python figures/schematics.py --only exchange  # one of them
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from theme import GRAY, GRAY_DARK, GRAY_LIGHT, INK, ORANGE_SOFT, TEAL, apply_theme, save

HERE = Path(__file__).parent
OUT = HERE / "out"

ELEMENT_TEXT = 6.5


def rounded_box(ax, x, y, w, h, face="none", edge=GRAY, lw=0.6, radius=0.05):
    """A rounded rectangle in data coordinates."""
    box = FancyBboxPatch(
        (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
        facecolor=face, edgecolor=edge, linewidth=lw, zorder=1,
    )
    ax.add_patch(box)
    return box


def arrow(ax, start, end, color=INK, lw=0.6, style="-|>", curve=0.0, shrink=2, alpha=1.0, dashed=False):
    a = FancyArrowPatch(
        start, end, arrowstyle=style, mutation_scale=5, color=color, linewidth=lw,
        connectionstyle=f"arc3,rad={curve}", shrinkA=shrink, shrinkB=shrink,
        linestyle=(0, (2, 1.6)) if dashed else "solid", alpha=alpha, zorder=4,
    )
    ax.add_patch(a)
    return a


def note(ax, text, xy, xytext, color=INK, ha="left"):
    """Small annotation text with a thin leader arrow."""
    ax.annotate(
        text, xy=xy, xytext=xytext, fontsize=6, color=color, ha=ha, va="center",
        arrowprops=dict(arrowstyle="-", color=GRAY, linewidth=0.45, shrinkA=1, shrinkB=3),
        zorder=5,
    )


def chip(ax, x, y, label, color=TEAL):
    """A small filled circle with white text — phase numbers, gates."""
    ax.scatter([x], [y], s=140, color=color, zorder=6)
    ax.text(x, y, label, color="white", fontsize=6.5, fontweight="bold", ha="center", va="center", zorder=7)


# ---------------------------------------------------------------- representation

def representation() -> None:
    """fig6: a salt as the model sees it — two atom blocks, one class per atom, bonds within blocks only."""
    from rdkit import Chem
    from rdkit.Chem import rdDepictor

    cation_smiles, anion_smiles = "CCn1cc[n+](C)c1", "N#C[N-]C#N"
    mols = [Chem.MolFromSmiles(s) for s in (cation_smiles, anion_smiles)]
    for m in mols:
        Chem.Kekulize(m, clearAromaticFlags=True)
        rdDepictor.Compute2DCoords(m)

    order = {"SINGLE": 1, "DOUBLE": 2, "TRIPLE": 3}
    fig, ax = plt.subplots(figsize=(5.2, 2.35))
    apply_theme()
    ax.set_xlim(0, 10.4)
    ax.set_ylim(0, 4.7)
    ax.axis("off")

    def draw_block(mol, x0, y0, scale, face_color, block_label, size_label, frame_w, frame_h):
        """Atoms as circles coloured per ion, bonds as lines whose weight is the order."""
        conf = mol.GetConformer()
        pts = [(x0 + conf.GetAtomPosition(i).x * scale, y0 + conf.GetAtomPosition(i).y * scale)
               for i in range(mol.GetNumAtoms())]
        rounded_box(ax, x0 - 0.55, y0 - 0.75, frame_w, frame_h, edge=GRAY_LIGHT, lw=0.7, radius=0.09)
        ax.text(x0 + frame_w / 2 - 0.55, y0 + frame_h - 0.62, block_label, fontsize=7, color=INK, ha="center")
        ax.text(x0 + frame_w / 2 - 0.55, y0 + frame_h - 0.92, size_label, fontsize=6, color=GRAY, ha="center")
        for bond in mol.GetBonds():
            i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            (x1, y1), (x2, y2) = pts[i], pts[j]
            n = order.get(str(bond.GetBondType()), 1)
            dx, dy = x2 - x1, y2 - y1
            length = max((dx * dx + dy * dy) ** 0.5, 1e-6)
            off_x, off_y = -dy / length * 0.022, dx / length * 0.022
            for k in range(n):  # one line per order; the middle line centred
                shift = (k - (n - 1) / 2)
                ax.plot([x1 + off_x * 2 * shift + dx / length * 0.032, x2 + off_x * 2 * shift - dx / length * 0.032],
                        [y1 + off_y * 2 * shift + dy / length * 0.032, y2 + off_y * 2 * shift - dy / length * 0.032],
                        color=INK, linewidth=0.9, solid_capstyle="round", zorder=2)
        charged = []
        for i, atom in enumerate(mol.GetAtoms()):
            x, y = pts[i]
            ax.scatter([x], [y], s=90, color=face_color, zorder=3)
            symbol = atom.GetSymbol()
            ax.text(x, y, symbol, color="white", fontsize=ELEMENT_TEXT, fontweight="bold",
                    ha="center", va="center", zorder=4)
            if atom.GetFormalCharge():
                sign = "+" if atom.GetFormalCharge() > 0 else "−"
                ax.text(x + 0.11, y + 0.11, sign, fontsize=5.5, color=INK, ha="center", va="center", zorder=5)
                charged.append((x, y, sign))
        return pts, charged

    cat_pts, cat_charged = draw_block(mols[0], 1.15, 1.55, 0.42, TEAL, "cation block", "8 heavy atoms", 2.9, 3.1)
    ani_pts, ani_charged = draw_block(mols[1], 6.55, 1.55, 0.42, ORANGE_SOFT, "anion block", "5 heavy atoms", 2.9, 3.1)

    arrow(ax, (4.62, 2.6), (6.0, 2.6), color=GRAY, lw=0.6, style="<|-|>", dashed=True)
    ax.text(5.31, 2.86, "no bond labels\ncross the gap", fontsize=6, color=GRAY, ha="center", va="center")

    n_plus = next((x, y, s) for x, y, s in cat_charged if s == "+")
    note(ax, "one class per atom:\nelement + formal charge", (n_plus[0] + 0.05, n_plus[1] + 0.16), (2.1, 4.42))
    note(ax, "one bond class per pair:\nno bond / single / double / triple", cat_pts[2], (0.35, 0.28), ha="left")
    ax.text(5.2, 0.22, "both sizes are drawn from the training histogram before any label is predicted",
            fontsize=6, color=GRAY, ha="center")

    save(fig, OUT / "fig6_representation.pdf")
    save(fig, OUT / "fig6_representation.png")


# ---------------------------------------------------------------- exchange

def _ion_row(ax, x0, y, n, color, r=0.095, gap=0.34):
    pts = [(x0 + i * gap, y) for i in range(n)]
    for x, yy in pts:
        ax.scatter([x], [yy], s=64, color=color, zorder=3)
    return pts


def _supernode(ax, x, y, color):
    ax.scatter([x], [y], s=95, marker="D", facecolor="white", edgecolor=color, linewidth=1.0, zorder=4)


def _within_arrows(ax, pts, super_pt):
    for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
        arrow(ax, (x1, y1), (x2, y2), color=GRAY_LIGHT, lw=0.5, style="<|-|>", curve=0.25, alpha=0.9)
    for x, y in pts[::2]:
        arrow(ax, (x, y), super_pt, color=GRAY_LIGHT, lw=0.5, style="<|-|>", curve=0.2, alpha=0.9)


def exchange() -> None:
    """fig7: what crosses between the ions — none / the super node / atom-level attention."""
    fig, axes = plt.subplots(3, 1, figsize=(5.0, 4.6))
    apply_theme()
    labels = {
        "a": ("none — a learned constant", "the control: right shapes, no partner content"),
        "b": ("the super node of the partner (ours)", "one vector, one linear map, added to every atom"),
        "c": ("every atom attends over the partner", "atom-level cross-attention, one head"),
    }
    for ax, (letter, (title, sub)) in zip(axes, labels.items()):
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 3.2)
        ax.axis("off")
        ax.text(0.08, 3.02, letter, fontsize=8, fontweight="bold", color=INK, va="top")
        ax.text(0.55, 3.02, title, fontsize=7, color=INK, va="top")
        ax.text(0.55, 2.78, sub, fontsize=6, color=GRAY, va="top")

        cat = _ion_row(ax, 1.3, 2.05, 6, TEAL)
        ani = _ion_row(ax, 2.15, 0.75, 5, ORANGE_SOFT)
        cat_super, ani_super = (3.0, 2.72), (3.85, 0.16)
        if letter != "a":
            _supernode(ax, *cat_super, TEAL)
            _supernode(ax, *ani_super, ORANGE_SOFT)
            ax.text(cat_super[0] + 0.28, cat_super[1], "super node", fontsize=6, color=INK, va="center")
            _within_arrows(ax, cat, cat_super)
            _within_arrows(ax, ani, ani_super)
        else:
            for (x1, y1), (x2, y2) in zip(cat, cat[1:]):
                arrow(ax, (x1, y1), (x2, y2), color=GRAY_LIGHT, lw=0.5, style="<|-|>", curve=0.25, alpha=0.9)
            for (x1, y1), (x2, y2) in zip(ani, ani[1:]):
                arrow(ax, (x1, y1), (x2, y2), color=GRAY_LIGHT, lw=0.5, style="<|-|>", curve=0.25, alpha=0.9)

        mid = 1.4
        if letter == "a":
            box_x, box_y = 4.1, mid - 0.16
            rounded_box(ax, box_x, box_y, 1.8, 0.34, edge=GRAY, lw=0.6)
            ax.text(box_x + 0.9, mid, "learned constant", fontsize=6, color=INK, ha="center", va="center")
            for x, y in ani:
                arrow(ax, (box_x + 1.8, mid), (x + 0.04, y + 0.1), color=GRAY, lw=0.55, curve=0.12)
            for x, y in cat:
                arrow(ax, (box_x + 1.8, mid), (x - 0.04, y - 0.1), color=GRAY, lw=0.55, curve=-0.12)
        elif letter == "b":
            for x, y in cat:
                arrow(ax, ani_super, (x, y + 0.11), color=TEAL, lw=1.0, curve=0.1)
            for x, y in ani:
                arrow(ax, cat_super, (x, y - 0.11), color=ORANGE_SOFT, lw=0.7, curve=0.1, alpha=0.75)
            ax.text(7.6, 1.62, "gate\ntanh(g)\nper direction,\nper layer", fontsize=5.5, color=GRAY, ha="left", va="center")
            ax.annotate("partner's super node → one\nlinear map → added to every\natom of the other ion",
                        xy=(cat[4][0], cat[4][1] + 0.14), xytext=(7.4, 2.5), fontsize=6, color=INK,
                        arrowprops=dict(arrowstyle="-", color=GRAY, linewidth=0.45), va="center")
        else:
            for x1, y1 in cat:
                for x2, y2 in ani:
                    arrow(ax, (x1, y1), (x2, y2), color=TEAL, lw=0.4, style="-", alpha=0.4)
            ax.annotate("every atom of one ion reads\nevery atom of the other:\n30 arrows per direction here",
                        xy=(cat[5][0], cat[5][1]), xytext=(7.4, 1.9), fontsize=6, color=INK,
                        arrowprops=dict(arrowstyle="-", color=GRAY, linewidth=0.45), va="center")

    fig.text(0.5, 0.008, "faint: within-ion attention, every layer · solid: what crosses the ions, in the last two layers only",
             fontsize=6, color=GRAY, ha="center")
    fig.subplots_adjust(hspace=0.34, top=0.99, bottom=0.035, left=0.01, right=0.99)
    save(fig, OUT / "fig7_exchange.pdf")
    save(fig, OUT / "fig7_exchange.png")


# ---------------------------------------------------------------- pipeline

def pipeline() -> None:
    """fig8: the three training phases and the melting-point scorer beside them."""
    fig, ax = plt.subplots(figsize=(5.4, 2.0))
    apply_theme()
    ax.set_xlim(0, 10.8)
    ax.set_ylim(0, 3.9)
    ax.axis("off")

    boxes = [
        (0.15, "pubchem\nlone ions", "1,183,690", 1.95),
        (3.05, "pubchem\nsalts", "200,737", 1.75),
        (5.95, "ilgen salts", "6,041 train\n798 held out", 1.9),
        (8.85, "salt\nsampler", "+ the three\nrules", 1.75),
    ]
    top, height = 2.6, 1.0
    for x, title, size_text, w in boxes:
        rounded_box(ax, x, top - height / 2 - 0.28, w, height, face="#F2F2F2", edge=GRAY, lw=0.6, radius=0.08)
        ax.text(x + w / 2, top + 0.08, title, fontsize=6.8, color=INK, ha="center", va="center", linespacing=1.25)
        ax.text(x + w / 2, top - 0.42, size_text, fontsize=5.8, color=GRAY, ha="center", va="center", linespacing=1.2)

    phases = [
        (2.13, "1", "backbone trains", 1e-3),
        (5.03, "2", "backbone + ion\nheads train", None),
        (7.93, "3", "ion heads only\nbackbone frozen", None),
    ]
    for x, number, label, _lr in phases:
        arrow(ax, (x - 0.22, top - 0.05), (x + 0.62, top - 0.05), color=INK, lw=0.7)
        chip(ax, x + 0.2, top + 0.42, number)
        ax.text(x + 0.2, top - 0.78, label, fontsize=5.8, color=INK, ha="center", va="center", linespacing=1.2)

    rounded_box(ax, 2.0, 0.16, 2.5, 0.62, face="none", edge=GRAY_LIGHT, lw=0.7, radius=0.07)
    ax.text(3.25, 0.62, "melting-point scorer", fontsize=6.2, color=INK, ha="center", va="center")
    ax.text(3.25, 0.36, "independent ensemble · 860 measured salts", fontsize=5.4, color=GRAY, ha="center", va="center")
    arrow(ax, (4.55, 0.5), (8.8, 1.55), color=GRAY, lw=0.55, curve=-0.18, dashed=True)
    ax.text(7.15, 0.62, "ranks its samples —\na lead, not a prediction", fontsize=5.6, color=GRAY, ha="center", va="center", linespacing=1.2)

    save(fig, OUT / "fig8_pipeline.pdf")
    save(fig, OUT / "fig8_pipeline.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", choices=("representation", "exchange", "pipeline"), help="draw a single schematic")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    all_three = {"representation": representation, "exchange": exchange, "pipeline": pipeline}
    for name, draw in all_three.items():
        if args.only in (None, name):
            draw()
            print(f"drew {name} -> {OUT}/")


if __name__ == "__main__":
    main()