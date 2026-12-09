"""Figure 5: how much data there is and how close it is to real ILs, in one figure.

    a  Cations, anions and pairs at each stage, on a log axis: every singly
       charged ion in PubChem, the ions the filter keeps, the PubChem salts
       whose two ions both pass, and the training split of the real ILs.
    b  Cations: similarity of each pool to its nearest real IL cation.
    c  Anions: the same.

Panel a is figure 1a with the unfiltered ions added; panels b and c are
figure 3. Nothing is computed here: it draws from the numbers those two
figures saved, so run them first.

    python figures/fig1_data_overview.py
    python figures/fig3_similarity_distributions.py --sample 50000
    python figures/fig5_data_and_similarity.py

It writes figures/out/fig5_data_and_similarity.pdf.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # theme.py and the other figure scripts sit next to this file

from fig1_data_overview import short  # noqa: E402
from fig3_similarity_distributions import draw_curves  # noqa: E402


def stage_counts(overview: dict, distributions: dict) -> dict[str, dict[str, int]]:
    """Counts per stage, in pipeline order. The unfiltered counts are the pool sizes figure 3 recorded."""
    unfiltered = {sign: distributions["similarity"]["ions"][sign]["all pubchem"]["pool"] for sign in ("cations", "anions")}
    counts = overview["counts"]
    return {
        "all pubchem\nions": unfiltered,
        "filtered\nions": counts["pubchem ions"],
        "filtered\nsalts": counts["pubchem salts"],
        "ionic\nliquids": counts["ionic liquids"],
    }


def draw(overview: dict, distributions: dict, out: Path, smooth: float, transparent: bool = False) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import theme

    for name in ("il_source", "strictness"):
        if overview[name] != distributions[name]:
            raise SystemExit(f"the two number files disagree on {name}: {overview[name]} and {distributions[name]}")
    theme.apply_theme()
    fig = plt.figure(figsize=(3 * theme.PANEL[0] + 0.4, theme.PANEL[1]))
    grid = fig.add_gridspec(1, 3, width_ratios=(1.15, 1, 1), wspace=0.32)
    left = fig.add_subplot(grid[0])
    middle = fig.add_subplot(grid[1])
    right = fig.add_subplot(grid[2], sharey=middle)

    # ---- a: counts per stage ----
    series = {"cations": theme.TEAL, "anions": theme.ORANGE_SOFT, "pairs": theme.GRAY_DARK}
    stages = stage_counts(overview, distributions)
    width = 0.29
    labelled = set()
    for stage_index, counts in enumerate(stages.values()):
        present = [name for name in series if name in counts]
        for slot, name in enumerate(present):
            x = stage_index + (slot - (len(present) - 1) / 2) * width
            left.bar(x, counts[name], width * 0.92, color=series[name], alpha=theme.FILL_ALPHA, linewidth=0,
                     label=None if name in labelled else name)
            labelled.add(name)
            left.text(x, counts[name] * 1.15, short(counts[name]), ha="center", va="bottom", fontsize=theme.VALUE - 1.5)
    left.set_yscale("log")
    left.set_ylim(100, max(max(counts.values()) for counts in stages.values()) * 8)
    left.set_xticks(range(len(stages)), list(stages))
    left.tick_params(axis="x", length=0)
    left.set_ylabel("count")
    left.legend(loc="upper right", ncols=3, handlelength=1, columnspacing=1, borderaxespad=0)
    theme.panel_letter(left, "a")

    # ---- b, c: similarity distributions ----
    draw_curves(middle, distributions, "cations", smooth)
    draw_curves(right, distributions, "anions", smooth)
    middle.set_ylabel("density")
    right.tick_params(axis="y", labelleft=False)
    theme.panel_letter(middle, "b")
    theme.panel_letter(right, "c", x=-0.08)
    return theme.save(fig, out, transparent)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--smooth", type=float, default=0.025, help="width of the Gaussian that smooths each curve, in similarity units")
    parser.add_argument("--overview", type=Path, default=HERE / "data" / "fig1_data_overview.json", help="numbers saved by figure 1")
    parser.add_argument("--distributions", type=Path, default=HERE / "data" / "fig3_similarity_distributions.json", help="numbers saved by figure 3")
    parser.add_argument("--out", type=Path, default=HERE / "out" / "fig5_data_and_similarity.pdf", help="figure file; a .png suffix gives a PNG")
    parser.add_argument("--transparent", action="store_true", help="clear background instead of white")
    args = parser.parse_args()
    overview, distributions = (json.loads(path.read_text()) for path in (args.overview, args.distributions))
    print(f"[fig5] figure saved to {draw(overview, distributions, args.out, args.smooth, args.transparent)}")


if __name__ == "__main__":
    main()
