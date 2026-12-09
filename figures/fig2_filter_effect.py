"""Figure 2: what the PubChem filter does to how close the ions are to real IL ions.

Each bar is one pool of ions, split by how similar each ion is to its nearest
real IL ion of the same sign. "all pubchem" is every singly charged ion
PubChem has, before any rule; "filtered" is what the filter keeps.

    a  Single ions, the pretraining pool.
    b  Ions that occur in a PubChem salt, the pair-training pool.

The number at the end of a bar is the size of its pool. Similarity is measured
as in figure 1 (Tanimoto on Morgan fingerprints, against the training split of
the real ILs, on a random sample of --sample distinct ions per pool).

    python figures/fig2_filter_effect.py              # compute, save the numbers, draw
    python figures/fig2_filter_effect.py --plot-only  # redraw from figures/data/

The numbers go to figures/data/fig2_filter_effect.json and the figure to
figures/out/fig2_filter_effect.pdf. On Sherlock, compute in a job or an
sh_dev session, not on a login node.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # theme.py and fig1_data_overview.py sit next to this file

from fig1_data_overview import BIN_LABELS, BINS, column, fingerprints, load_reference, nearest_similarity, short  # noqa: E402

PANELS = {"single ions": "ions", "salt ions": "salts"}
SIGNS = ("cations", "anions")
STAGES = ("all pubchem", "filtered")


def compute(source: str, level: str, sample: int, seed: int) -> dict:
    from optimil2.data.similarity import FINGERPRINT
    from optimil2.data.process.pubchem import INVENTORY

    reference, _, filtered, summary = load_reference(source, level)
    known = fingerprints(reference)
    folders = {"all pubchem": INVENTORY, "filtered": filtered}

    similarity: dict = {}
    for stage, folder in folders.items():
        pools = {
            ("ions", "cations"): column(folder / "cations.csv.gz", "smiles"),
            ("ions", "anions"): column(folder / "anions.csv.gz", "smiles"),
            ("salts", "cations"): sorted(set(column(folder / "pairs.csv.gz", "cation"))),
            ("salts", "anions"): sorted(set(column(folder / "pairs.csv.gz", "anion"))),
        }
        for (kind, sign), ions in pools.items():
            result = nearest_similarity(ions, known[sign], sample, seed)
            similarity.setdefault(kind, {}).setdefault(sign, {})[stage] = result
            print(f"[fig2] {stage}, {kind}, {sign}: {len(ions):,} ions, median nearest similarity {result['median']}, "
                  f"{100 * (1 - result['shares'][0]):.0f}% at {BINS[0]} or above")

    return {
        "il_source": source,
        "strictness": summary["strictness"]["name"],
        "fingerprint": {"kind": "Morgan", **FINGERPRINT, "metric": "Tanimoto"},
        "sample": sample, "seed": seed,
        "bin_edges": list(BINS),
        "similarity": similarity,
    }


def draw(data: dict, out: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import theme

    theme.apply_theme()
    fig, axes = plt.subplots(1, 2, figsize=(2 * theme.PANEL[0] + 0.3, theme.PANEL[1]), sharey=True, gridspec_kw={"wspace": 0.22})
    ramp = [theme.blend(theme.TEAL, share) for share in (0.14, 0.42, 0.72, 1.0)]
    # Top to bottom: cations before and after, a gap, anions before and after.
    rows = [(sign, stage, position) for sign, base in zip(SIGNS, (2.5, 0.0)) for stage, position in zip(STAGES, (base + 1, base))]

    for axis, letter, (title, kind) in zip(axes, "ab", PANELS.items()):
        for sign, stage, y in rows:
            pool = data["similarity"][kind][sign][stage]
            start = 0.0
            for label, color, share in zip(BIN_LABELS, ramp, pool["shares"]):
                percent = 100 * share
                axis.barh(y, percent, 0.74, left=start, color=color, edgecolor="white", linewidth=0.6,
                          label=label if (letter, y) == ("a", 0.0) else None)
                if percent >= 9:
                    axis.text(start + percent / 2, y, f"{percent:.0f}", ha="center", va="center", fontsize=theme.VALUE - 1)
                start += percent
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
    fig.legend(handles, labels, title="similarity to nearest ionic liquid ion", title_fontsize=theme.LEGEND, loc="lower center",
               bbox_to_anchor=(0.5, 1.0), ncols=4, handlelength=1, columnspacing=0.8, handletextpad=0.4, borderaxespad=0)
    return theme.save(fig, out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", default="ilgen", choices=("il", "ilgen"), help="the real ILs: must be the collection PubChem was filtered against")
    parser.add_argument("--strictness", default="0", help="PubChem filter level to show (default 0, broad)")
    parser.add_argument("--sample", type=int, default=5000, help="ions sampled per pool")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--plot-only", action="store_true", help="redraw from the saved numbers without reading the data volume")
    parser.add_argument("--data", type=Path, default=HERE / "data" / "fig2_filter_effect.json", help="where the numbers are saved")
    parser.add_argument("--out", type=Path, default=HERE / "out" / "fig2_filter_effect.pdf", help="figure file; a .png suffix gives a PNG")
    args = parser.parse_args()

    if not args.plot_only:
        args.data.write_text(json.dumps(compute(args.source, args.strictness, args.sample, args.seed), indent=2) + "\n")
        print(f"[fig2] numbers saved to {args.data}")
    print(f"[fig2] figure saved to {draw(json.loads(args.data.read_text()), args.out)}")


if __name__ == "__main__":
    main()
