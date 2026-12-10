"""The data figures: how much data each training stage has and how close it is to real ILs.

    1  data overview            a: counts per stage. b: similarity classes of the filtered pools.
    2  filter effect            Similarity classes before and after the PubChem filter.
                                a: single ions. b: ions that occur in a salt.
    3  similarity distributions The same as overlaid curves, with random PubChem compounds
                                as the baseline. a: cations. b: anions.
    4  similarity, one panel    Figure 3 with cations above the axis and anions mirrored below.
    5  data and similarity      a: counts per stage, unfiltered ions included.
                                b, c: the curves of figure 3.

The pools:

    any compound   a random sample of all PubChem compounds, charged or not
                   (the largest fragment of each): the baseline
    all pubchem    every singly charged ion PubChem has, before any rule
    filtered       what the PubChem filter keeps: the pretraining pool
    in a salt      ions of the PubChem salts whose two ions both pass the filter:
                   the pair-training pool

Similarity is the project's one definition (optimil2.data.similarity: Tanimoto
on Morgan fingerprints). The value for an ion is its highest similarity to any
ion of the same sign in the training split of the real ILs. Each pool is a
random sample of --sample distinct ions, or the whole pool if it is smaller.
Counts are exact.

    python figures/data/make_figures.py                 # compute, save the numbers, draw all five
    python figures/data/make_figures.py --plot-only     # redraw from the saved numbers
    python figures/data/make_figures.py --plot-only --figures 5 --format png --transparent

All five figures are drawn from one file of numbers, figures/data/numbers.json,
and written to figures/out/. Computing reads all of PubChem once for the
baseline and takes about six minutes at the default sample, so on Sherlock run
it in a job or an sh_dev session, not on a login node. Run the data build
first (scripts/run/build_data.py).
"""
import argparse
import csv
import gzip
import json
import random
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIGURES = HERE.parent
sys.path.insert(0, str(FIGURES))  # theme.py sits in figures/

NUMBERS = HERE / "numbers.json"
OUT = FIGURES / "out"

BINS = (0.3, 0.5, 0.7)  # edges of the similarity classes
BIN_LABELS = ("below 0.3", "0.3 to 0.5", "0.5 to 0.7", "0.7 or above")
HISTOGRAM_BINS = 100  # equal bins on 0 to 1, saved so that the curves can be redrawn without the data
SIGNS = ("cations", "anions")
# curve of figures 3 to 5 -> (kind, stage) in the numbers; "any compound" is the baseline
CURVES = {"all pubchem": ("ions", "all pubchem"), "filtered": ("ions", "filtered"), "in a salt": ("salts", "filtered")}


# ---------- the numbers ----------

def column(path: Path, name: str) -> list[str]:
    """One column of a gzipped CSV."""
    with gzip.open(path, "rt", newline="") as file:
        return [row[name] for row in csv.DictReader(file)]


def nearest_similarity(ions: list[str], known: list, sample: int, seed: int) -> dict:
    """Sample `ions` and summarise each one's highest similarity to the `known` fingerprints.

    A sampled ion that RDKit cannot read is left out and counted under "unreadable".
    """
    from optimil2.data.similarity import nearest

    chosen = random.Random(seed).sample(ions, min(sample, len(ions)))
    values = [value for value in nearest(chosen, known) if value is not None]
    classes = [0] * (len(BINS) + 1)
    histogram = [0] * HISTOGRAM_BINS
    for value in values:
        classes[sum(value >= edge for edge in BINS)] += 1
        histogram[min(int(value * HISTOGRAM_BINS), HISTOGRAM_BINS - 1)] += 1
    return {
        "pool": len(ions), "sampled": len(values), "unreadable": len(chosen) - len(values),
        "median": round(statistics.median(values), 4),
        "shares": [round(count / len(values), 4) for count in classes],
        "histogram": histogram,
    }


def random_compounds(count: int, seed: int) -> list[str]:
    """The largest fragment of `count` PubChem compounds drawn uniformly at random, as SMILES.

    One pass over CID-SMILES.gz with reservoir sampling, so no line count is
    needed. Compounds RDKit cannot read are dropped.
    """
    from rdkit import Chem

    from optimil2.data.raw.pubchem import CID_SMILES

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
    """Everything the five figures show, read from the data volume."""
    from rdkit import RDLogger

    from optimil2.data import similarity
    from optimil2.data.build.il_molecules import IL_SOURCES, read_table
    from optimil2.data.process.filtration import PUBCHEM_IONS_DIR, strictness
    from optimil2.data.process.pubchem import INVENTORY
    from optimil2.paths import display

    RDLogger.DisableLog("rdApp.*")
    filtered = PUBCHEM_IONS_DIR / strictness(level).name
    summary = json.loads((filtered / "summary.json").read_text())
    if Path(summary["real_ils"]["source"]).parts[-2:] != IL_SOURCES[source][0].parts[-2:]:
        raise SystemExit(f"{display(filtered)} was filtered against {summary['real_ils']['source']}, not the {source} "
                         "collection. Rerun the filter with the same --source, or pass the matching one here.")
    train = [row for row in read_table(IL_SOURCES[source][1] / "graphs") if row["split"] == "train"]
    reference = {"cations": sorted({row["cation"] for row in train}), "anions": sorted({row["anion"] for row in train})}
    known = {sign: similarity.fingerprints(ions) for sign, ions in reference.items()}

    measured: dict = {}
    pool_sizes: dict = {}
    for stage, folder in (("all pubchem", INVENTORY), ("filtered", filtered)):
        pools = {
            ("ions", "cations"): column(folder / "cations.csv.gz", "smiles"),
            ("ions", "anions"): column(folder / "anions.csv.gz", "smiles"),
            ("salts", "cations"): sorted(set(column(folder / "pairs.csv.gz", "cation"))),
            ("salts", "anions"): sorted(set(column(folder / "pairs.csv.gz", "anion"))),
        }
        for (kind, sign), ions in pools.items():
            result = nearest_similarity(ions, known[sign], sample, seed)
            measured.setdefault(kind, {}).setdefault(sign, {})[stage] = result
            pool_sizes[stage, kind, sign] = len(ions)
            print(f"[figures] {stage}, {kind}, {sign}: {len(ions):,} ions, {result['sampled']:,} sampled, "
                  f"median {result['median']}, {100 * (1 - result['shares'][0]):.0f}% at {BINS[0]} or above")

    compounds = random_compounds(sample, seed)
    baseline = {sign: nearest_similarity(compounds, known[sign], len(compounds), seed) for sign in SIGNS}
    for sign, result in baseline.items():
        print(f"[figures] any compound against IL {sign}: {result['sampled']:,} compounds, median {result['median']}")

    return {
        "il_source": source,
        "strictness": summary["strictness"]["name"],
        "fingerprint": {"kind": "Morgan", **similarity.FINGERPRINT, "metric": "Tanimoto"},
        "sample": sample, "seed": seed,
        "bin_edges": list(BINS),
        "counts": {
            "all pubchem ions": {sign: pool_sizes["all pubchem", "ions", sign] for sign in SIGNS},
            "filtered ions": {"cations": summary["cations"]["count"], "anions": summary["anions"]["count"]},
            "filtered salts": {"cations": summary["pairs"]["distinct_cations"], "anions": summary["pairs"]["distinct_anions"],
                               "pairs": summary["pairs"]["both_ions_pass"]},
            "ionic liquids": {"cations": len(reference["cations"]), "anions": len(reference["anions"]), "pairs": len(train)},
        },
        "similarity": measured,
        "baseline": baseline,
    }


# ---------- shared drawing ----------

def short(count: int) -> str:
    """760123 -> "760k", 6041 -> "6.0k", 384 -> "384"."""
    if count >= 1e6:
        return f"{count / 1e6:.2g}M"
    if count >= 1e4:
        return f"{count / 1e3:.0f}k"
    if count >= 1e3:
        return f"{count / 1e3:.1f}k"
    return str(count)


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


def curve_looks() -> dict:
    """How each pool's curve is drawn. "filtered" is the result: the solid teal line, drawn last."""
    import theme

    return {
        "any compound": {"color": theme.GRAY_DARK, "linewidth": 0.6, "fill": 0.0, "zorder": 0, "linestyle": (0, (3, 2))},
        "all pubchem": {"color": theme.GRAY, "linewidth": 0.6, "fill": 0.12, "zorder": 1, "linestyle": "-"},
        "in a salt": {"color": theme.ORANGE_SOFT, "linewidth": 0.6, "fill": 0.0, "zorder": 2, "linestyle": "-"},
        "filtered": {"color": theme.TEAL, "linewidth": 1.0, "fill": 0.12, "zorder": 3, "linestyle": "-"},
    }


def curve_pools(data: dict, sign: str) -> dict:
    """The pools of one sign, by curve name, in drawing order."""
    pools = {"any compound": data["baseline"][sign]}
    pools.update({name: data["similarity"][kind][sign][stage] for name, (kind, stage) in CURVES.items()})
    return pools


def draw_curves(axis, data: dict, sign: str, smooth: float, direction: int = 1, medians: bool = True) -> float:
    """Draw the pools' curves for one sign, upwards or (direction -1) downwards. Returns the highest density."""
    looks = curve_looks()
    peak = 0.0
    for name, pool in curve_pools(data, sign).items():
        x, y = density(pool["histogram"], smooth)
        look = looks[name]
        peak = max(peak, float(y.max()))
        label = f"{name} (median {pool['median']:.2f})" if medians else name
        axis.plot(x, direction * y, color=look["color"], linewidth=look["linewidth"], zorder=look["zorder"],
                  linestyle=look["linestyle"], label=label if direction == 1 else None)
        if look["fill"]:
            axis.fill_between(x, direction * y, color=look["color"], alpha=look["fill"], linewidth=0, zorder=look["zorder"])
    return peak


def curve_panel(axis, data: dict, sign: str, smooth: float) -> None:
    """One panel of figures 3 and 5: the curves of one sign, with headroom so that the legend sits above them."""
    peak = draw_curves(axis, data, sign, smooth)
    axis.set_xlim(0, 1)
    axis.set_ylim(0, peak * 1.4)
    axis.set_xlabel("similarity to nearest ionic liquid ion")
    axis.set_title(sign, loc="left", pad=3)
    axis.legend(loc="upper right", handlelength=1.4, borderaxespad=0.2)


def count_panel(axis, stages: dict[str, dict[str, int]], headroom: float, value_size: float) -> None:
    """Grouped bars on a log axis: cations, anions and pairs for each stage."""
    import theme

    series = {"cations": theme.TEAL, "anions": theme.ORANGE_SOFT, "pairs": theme.GRAY_DARK}
    width = 0.29
    labelled: set[str] = set()
    for stage_index, counts in enumerate(stages.values()):
        present = [name for name in series if name in counts]
        for slot, name in enumerate(present):
            x = stage_index + (slot - (len(present) - 1) / 2) * width
            axis.bar(x, counts[name], width * 0.92, color=series[name], alpha=theme.FILL_ALPHA, linewidth=0,
                     label=None if name in labelled else name)
            labelled.add(name)
            axis.text(x, counts[name] * 1.15, short(counts[name]), ha="center", va="bottom", fontsize=value_size)
    axis.set_yscale("log")
    axis.set_ylim(100, max(max(counts.values()) for counts in stages.values()) * headroom)
    axis.set_xticks(range(len(stages)), [stage.replace(" ", "\n", 1) if stage != "all pubchem ions" else "all pubchem\nions"
                                         for stage in stages])
    axis.tick_params(axis="x", length=0)
    axis.set_ylabel("count")
    handles, labels = axis.get_legend_handles_labels()
    order = [labels.index(name) for name in series if name in labels]
    axis.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper right", ncols=3, handlelength=1,
                columnspacing=1, borderaxespad=0)


def class_bar(axis, y: float, pool: dict, height: float, label: bool) -> None:
    """One stacked bar of the four similarity classes, as percentages."""
    import theme

    ramp = [theme.blend(theme.TEAL, share) for share in (0.14, 0.42, 0.72, 1.0)]
    start = 0.0
    for name, color, share in zip(BIN_LABELS, ramp, pool["shares"]):
        percent = 100 * share
        axis.barh(y, percent, height, left=start, color=color, edgecolor="white", linewidth=0.6, label=name if label else None)
        if percent >= 9:
            axis.text(start + percent / 2, y, f"{percent:.0f}", ha="center", va="center", fontsize=theme.VALUE - 1)
        start += percent


CLASS_LEGEND = dict(title="similarity to nearest ionic liquid ion", ncols=4, handlelength=1, columnspacing=0.8,
                    handletextpad=0.4, borderaxespad=0)


# ---------- the figures ----------

def figure_1(data: dict, plt, smooth: float):
    import theme

    fig, (left, right) = plt.subplots(1, 2, figsize=(2 * theme.PANEL[0] + 0.5, theme.PANEL[1]), gridspec_kw={"wspace": 0.62})
    stages = {name: counts for name, counts in data["counts"].items() if name != "all pubchem ions"}
    count_panel(left, stages, headroom=6, value_size=theme.VALUE - 1)
    theme.panel_letter(left, "a")

    rows = [(f"filtered {kind}: {sign}", data["similarity"][kind][sign]["filtered"]) for kind in ("ions", "salts") for sign in SIGNS][::-1]
    for y, (_, pool) in enumerate(rows):
        class_bar(right, y, pool, 0.62, label=y == 0)
    right.set_xlim(0, 100)
    right.set_ylim(-0.6, len(rows) - 0.4)
    right.set_yticks(range(len(rows)), [name for name, _ in rows])
    right.tick_params(axis="y", length=0)
    right.set_xlabel("ions (%)")
    theme.full_box(right)
    right.legend(title_fontsize=theme.LEGEND, loc="lower right", bbox_to_anchor=(1, 1.01), **CLASS_LEGEND)
    theme.panel_letter(right, "b", x=-0.62)
    return fig


def figure_2(data: dict, plt, smooth: float):
    import theme

    fig, axes = plt.subplots(1, 2, figsize=(2 * theme.PANEL[0] + 0.3, theme.PANEL[1]), sharey=True, gridspec_kw={"wspace": 0.22})
    # Top to bottom: cations before and after, a gap, anions before and after.
    rows = [(sign, stage, y) for sign, base in zip(SIGNS, (2.5, 0.0)) for stage, y in zip(("all pubchem", "filtered"), (base + 1, base))]
    for axis, (title, kind) in zip(axes, (("single ions", "ions"), ("salt ions", "salts"))):
        for sign, stage, y in rows:
            pool = data["similarity"][kind][sign][stage]
            class_bar(axis, y, pool, 0.74, label=(kind, y) == ("ions", 0.0))
            axis.text(102, y, short(pool["pool"]), ha="left", va="center", fontsize=theme.VALUE - 1, color=theme.GRAY)
        axis.set_xlim(0, 100)
        axis.set_ylim(-0.7, 4.2)
        axis.set_xlabel("ions (%)")
        axis.set_title(title, loc="left", pad=3)
        axis.tick_params(axis="y", length=0)
        theme.full_box(axis)
    axes[0].set_yticks([y for *_, y in rows], [f"{sign}: {stage}" for sign, stage, _ in rows])
    theme.panel_letter(axes[0], "a", x=-0.62)
    theme.panel_letter(axes[1], "b", x=-0.06)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, title_fontsize=theme.LEGEND, loc="lower center", bbox_to_anchor=(0.5, 1.0), **CLASS_LEGEND)
    return fig


def figure_3(data: dict, plt, smooth: float):
    import theme

    fig, axes = plt.subplots(1, 2, figsize=(2 * theme.PANEL[0], theme.PANEL[1]), sharey=True, gridspec_kw={"wspace": 0.12})
    for axis, sign in zip(axes, SIGNS):
        curve_panel(axis, data, sign, smooth)
    axes[0].set_ylabel("density")
    theme.panel_letter(axes[0], "a")
    theme.panel_letter(axes[1], "b", x=-0.06)
    return fig


def figure_4(data: dict, plt, smooth: float):
    import theme

    fig, axis = plt.subplots(figsize=(theme.PANEL[0] + 0.5, theme.PANEL[1] + 0.5))
    limit = 1.08 * max(draw_curves(axis, data, sign, smooth, direction, medians=False) for sign, direction in zip(SIGNS, (1, -1)))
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
    return fig


def figure_5(data: dict, plt, smooth: float):
    import theme

    fig = plt.figure(figsize=(3 * theme.PANEL[0] + 0.4, theme.PANEL[1]))
    grid = fig.add_gridspec(1, 3, width_ratios=(1.15, 1, 1), wspace=0.32)
    left = fig.add_subplot(grid[0])
    middle = fig.add_subplot(grid[1])
    right = fig.add_subplot(grid[2], sharey=middle)
    count_panel(left, data["counts"], headroom=8, value_size=theme.VALUE - 1.5)
    theme.panel_letter(left, "a")
    curve_panel(middle, data, "cations", smooth)
    curve_panel(right, data, "anions", smooth)
    middle.set_ylabel("density")
    right.tick_params(axis="y", labelleft=False)
    theme.panel_letter(middle, "b")
    theme.panel_letter(right, "c", x=-0.08)
    return fig


FIGURE_FILES = {
    1: ("fig1_data_overview", figure_1),
    2: ("fig2_filter_effect", figure_2),
    3: ("fig3_similarity_distributions", figure_3),
    4: ("fig4_similarity_one_panel", figure_4),
    5: ("fig5_data_and_similarity", figure_5),
}


def draw(data: dict, numbers: list[int], out: Path, suffix: str, transparent: bool, smooth: float) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import theme

    theme.apply_theme()
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for number in numbers:
        name, make = FIGURE_FILES[number]
        fig = make(data, plt, smooth)
        paths.append(theme.save(fig, out / f"{name}{'_clear' if transparent else ''}.{suffix}", transparent))
        plt.close(fig)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--figures", type=int, nargs="+", choices=sorted(FIGURE_FILES), default=sorted(FIGURE_FILES), help="which figures to draw (default: all)")
    parser.add_argument("--plot-only", action="store_true", help="redraw from the saved numbers without reading the data volume")
    parser.add_argument("--source", default="ilgen", choices=("il", "ilgen"), help="the real ILs: must be the collection PubChem was filtered against")
    parser.add_argument("--strictness", default="0", help="PubChem filter level to show (default 0, broad)")
    parser.add_argument("--sample", type=int, default=50_000, help="ions sampled per pool")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smooth", type=float, default=0.025, help="width of the Gaussian that smooths each curve, in similarity units")
    parser.add_argument("--format", default="pdf", choices=("pdf", "png"), help="file type of the figures")
    parser.add_argument("--transparent", action="store_true", help="clear background instead of white; the file name gains _clear")
    parser.add_argument("--numbers", type=Path, default=NUMBERS, help="where the numbers are saved")
    parser.add_argument("--out", type=Path, default=OUT, help="folder the figures are written to")
    args = parser.parse_args()

    if not args.plot_only:
        args.numbers.write_text(json.dumps(compute(args.source, args.strictness, args.sample, args.seed), indent=2) + "\n")
        print(f"[figures] numbers saved to {args.numbers}")
    for path in draw(json.loads(args.numbers.read_text()), args.figures, args.out, args.format, args.transparent, args.smooth):
        print(f"[figures] saved {path}")


if __name__ == "__main__":
    main()
