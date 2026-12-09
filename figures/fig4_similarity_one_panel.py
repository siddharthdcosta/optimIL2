"""Figure 4: figure 3 on one panel, cations above the axis and anions mirrored below it.

The four pools of figure 3 (any PubChem compound, all PubChem ions, filtered
ions, filtered ions that occur in a salt), each drawn twice in the same
colour: its similarity to the nearest real IL cation upwards and to the
nearest real IL anion downwards. The curves are smoothed histograms with the
same area, as in figure 3.

    python figures/fig4_similarity_one_panel.py              # compute, save the numbers, draw
    python figures/fig4_similarity_one_panel.py --plot-only  # redraw from figures/data/

It shares its numbers with figure 3 (figures/data/fig3_similarity_distributions.json)
and writes figures/out/fig4_similarity_one_panel.pdf.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # theme.py and the other figure scripts sit next to this file

from fig3_similarity_distributions import CURVES, compute, density  # noqa: E402


def draw(data: dict, out: Path, smooth: float) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import theme

    theme.apply_theme()
    fig, axis = plt.subplots(figsize=(theme.PANEL[0] + 0.5, theme.PANEL[1] + 0.5))
    looks = {
        "any compound": {"color": theme.GRAY_DARK, "linewidth": 0.6, "fill": 0.0, "zorder": 0, "linestyle": (0, (3, 2))},
        "all pubchem": {"color": theme.GRAY, "linewidth": 0.6, "fill": 0.12, "zorder": 1},
        "in a salt": {"color": theme.ORANGE_SOFT, "linewidth": 0.6, "fill": 0.0, "zorder": 2},
        "filtered": {"color": theme.TEAL, "linewidth": 1.0, "fill": 0.12, "zorder": 3},
    }
    peak = 0.0
    for sign, direction in (("cations", 1), ("anions", -1)):
        pools = {"any compound": data["baseline"][sign]}
        pools.update({name: data["similarity"][kind][sign][stage] for name, (kind, stage) in CURVES.items()})
        for name, pool in pools.items():
            x, y = density(pool["histogram"], smooth)
            look = looks[name]
            peak = max(peak, y.max())
            axis.plot(x, direction * y, color=look["color"], linewidth=look["linewidth"], zorder=look["zorder"],
                      linestyle=look.get("linestyle", "-"), label=name if direction == 1 else None)
            if look["fill"]:
                axis.fill_between(x, direction * y, color=look["color"], alpha=look["fill"], linewidth=0, zorder=look["zorder"])
    limit = peak * 1.08
    axis.axhline(0, color=theme.INK, linewidth=0.5, zorder=4)
    axis.set_xlim(0, 1)
    axis.set_ylim(-limit, limit)
    ticks = [tick for tick in axis.get_yticks() if abs(tick) <= limit]
    axis.set_yticks(ticks, [f"{abs(tick):g}" for tick in ticks])  # density is positive in both directions
    axis.set_xlabel("similarity to nearest ionic liquid ion")
    axis.set_ylabel("density")
    axis.text(0.985, 0.60, "cations", transform=axis.transAxes, ha="right", va="center")
    axis.text(0.985, 0.40, "anions", transform=axis.transAxes, ha="right", va="center")
    axis.legend(loc="upper right", handlelength=1.4, borderaxespad=0.2)
    return theme.save(fig, out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", default="ilgen", choices=("il", "ilgen"), help="the real ILs: must be the collection PubChem was filtered against")
    parser.add_argument("--strictness", default="0", help="PubChem filter level to show (default 0, broad)")
    parser.add_argument("--sample", type=int, default=5000, help="ions sampled per pool")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smooth", type=float, default=0.025, help="width of the Gaussian that smooths each curve, in similarity units")
    parser.add_argument("--plot-only", action="store_true", help="redraw from the saved numbers without reading the data volume")
    parser.add_argument("--data", type=Path, default=HERE / "data" / "fig3_similarity_distributions.json", help="where the numbers are saved")
    parser.add_argument("--out", type=Path, default=HERE / "out" / "fig4_similarity_one_panel.pdf", help="figure file; a .png suffix gives a PNG")
    args = parser.parse_args()

    if not args.plot_only:
        args.data.write_text(json.dumps(compute(args.source, args.strictness, args.sample, args.seed), indent=2) + "\n")
        print(f"[fig4] numbers saved to {args.data}")
    print(f"[fig4] figure saved to {draw(json.loads(args.data.read_text()), args.out, args.smooth)}")


if __name__ == "__main__":
    main()
