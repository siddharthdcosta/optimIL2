"""Figure 3: the distribution of similarity to real IL ions, before and after the PubChem filter.

The same measurement as figure 2, drawn as overlaid curves instead of bars.
For each ion, the similarity to its nearest real IL ion of the same sign:

    any compound     a random sample of all PubChem compounds, charged or not
                     (the largest fragment of each): the baseline
    all pubchem      every singly charged ion PubChem has, before any rule
    filtered         what the filter keeps: the pretraining pool
    in a salt        the filtered ions that also occur in a PubChem salt whose
                     two ions both pass: the pair-training pool

    a  Cations.
    b  Anions.

Each curve is a histogram of --sample ions on 100 bins, smoothed with a
Gaussian of width --smooth, so the area under every curve is the same.
Ions that are themselves real IL ions have similarity 1 and give the small
rise at the right edge.

    python figures/fig3_similarity_distributions.py              # compute, save the numbers, draw
    python figures/fig3_similarity_distributions.py --plot-only  # redraw from figures/data/

The numbers go to figures/data/fig3_similarity_distributions.json and the
figure to figures/out/fig3_similarity_distributions.pdf. The baseline reads
all of PubChem once, which takes a few minutes.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # theme.py and the other figure scripts sit next to this file

import fig2_filter_effect  # noqa: E402
from fig1_data_overview import fingerprints, load_reference, nearest_similarity  # noqa: E402

# curve -> (kind, stage) in the numbers of figure 2; "any compound" is the baseline computed here
CURVES = {"all pubchem": ("ions", "all pubchem"), "filtered": ("ions", "filtered"), "in a salt": ("salts", "filtered")}


def random_compounds(count: int, seed: int) -> list[str]:
    """The largest fragment of `count` PubChem compounds drawn uniformly at random, as SMILES.

    One pass over CID-SMILES.gz with reservoir sampling, so no line count is
    needed. Compounds RDKit cannot read are dropped.
    """
    import gzip
    import random

    from rdkit import Chem

    from optimil2.data.process.pubchem import CID_SMILES

    generator = random.Random(seed)
    kept: list[bytes] = []
    with gzip.open(CID_SMILES, "rb") as file:
        for number, line in enumerate(file):
            if number < count:
                kept.append(line)
            elif (slot := generator.randrange(number + 1)) < count:
                kept[slot] = line
    fragments = []
    for line in kept:
        mol = Chem.MolFromSmiles(line.split(b"\t")[1].strip().decode())
        if mol is not None and mol.GetNumAtoms():
            largest = max(Chem.GetMolFrags(mol, asMols=True), key=lambda part: part.GetNumHeavyAtoms())
            fragments.append(Chem.MolToSmiles(largest))
    return fragments


def compute(source: str, level: str, sample: int, seed: int) -> dict:
    data = fig2_filter_effect.compute(source, level, sample, seed)
    reference, *_ = load_reference(source, level)
    known = fingerprints(reference)
    compounds = random_compounds(sample, seed)
    data["baseline"] = {sign: nearest_similarity(compounds, known[sign], len(compounds), seed) for sign in known}
    for sign, result in data["baseline"].items():
        print(f"[fig3] any compound against IL {sign}: {result['sampled']:,} compounds, median nearest similarity {result['median']}")
    return data


def density(histogram: list[int], smooth: float):
    """Bin centres and a smoothed density with unit area, from equal bins on 0 to 1."""
    import numpy as np

    counts = np.asarray(histogram, dtype=float)
    width = 1 / len(counts)
    centres = (np.arange(len(counts)) + 0.5) * width
    # Reflect at 0 and 1 so that smoothing does not leak mass out of the range.
    padded = np.concatenate([counts[::-1], counts, counts[::-1]])
    offsets = np.arange(-len(counts), len(counts) + 1) * width
    kernel = np.exp(-0.5 * (offsets / smooth) ** 2)
    smoothed = np.convolve(padded, kernel / kernel.sum(), mode="same")[len(counts) : 2 * len(counts)]
    return centres, smoothed / (smoothed.sum() * width)


def draw_curves(axis, data: dict, sign: str, smooth: float) -> None:
    """Draw the pools' curves for one sign on `axis`, with a legend that gives each median."""
    import theme

    # "filtered" is the result, so it is the solid teal line and is drawn last.
    looks = {
        "any compound": {"color": theme.GRAY_DARK, "linewidth": 0.6, "fill": 0.0, "zorder": 0, "linestyle": (0, (3, 2))},
        "all pubchem": {"color": theme.GRAY, "linewidth": 0.6, "fill": 0.12, "zorder": 1},
        "in a salt": {"color": theme.ORANGE_SOFT, "linewidth": 0.6, "fill": 0.0, "zorder": 2},
        "filtered": {"color": theme.TEAL, "linewidth": 1.0, "fill": 0.12, "zorder": 3},
    }
    pools = {"any compound": data["baseline"][sign]} if "baseline" in data else {}
    pools.update({name: data["similarity"][kind][sign][stage] for name, (kind, stage) in CURVES.items()})
    peak = 0.0
    for name, pool in pools.items():
        x, y = density(pool["histogram"], smooth)
        look = looks[name]
        peak = max(peak, float(y.max()))
        axis.plot(x, y, color=look["color"], linewidth=look["linewidth"], zorder=look["zorder"], linestyle=look.get("linestyle", "-"),
                  label=f"{name} (median {pool['median']:.2f})")
        if look["fill"]:
            axis.fill_between(x, y, color=look["color"], alpha=look["fill"], linewidth=0, zorder=look["zorder"])
    axis.set_xlim(0, 1)
    axis.set_ylim(0, max(axis.get_ylim()[1], peak * 1.4))  # headroom, so that the legend sits above every curve
    axis.set_xlabel("similarity to nearest ionic liquid ion")
    axis.set_title(sign, loc="left", pad=3)
    axis.legend(loc="upper right", handlelength=1.4, borderaxespad=0.2)


def draw(data: dict, out: Path, smooth: float) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import theme

    theme.apply_theme()
    fig, axes = plt.subplots(1, 2, figsize=(2 * theme.PANEL[0], theme.PANEL[1]), sharey=True, gridspec_kw={"wspace": 0.12})
    for axis, sign in zip(axes, ("cations", "anions")):
        draw_curves(axis, data, sign, smooth)
    axes[0].set_ylabel("density")
    theme.panel_letter(axes[0], "a")
    theme.panel_letter(axes[1], "b", x=-0.06)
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
    parser.add_argument("--out", type=Path, default=HERE / "out" / "fig3_similarity_distributions.pdf", help="figure file; a .png suffix gives a PNG")
    args = parser.parse_args()

    if not args.plot_only:
        args.data.write_text(json.dumps(compute(args.source, args.strictness, args.sample, args.seed), indent=2) + "\n")
        print(f"[fig3] numbers saved to {args.data}")
    print(f"[fig3] figure saved to {draw(json.loads(args.data.read_text()), args.out, args.smooth)}")


if __name__ == "__main__":
    main()
