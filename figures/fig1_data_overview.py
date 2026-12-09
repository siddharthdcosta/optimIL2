"""Figure 1: how much data each training stage has, and how close the pretraining data is to real ILs.

    a  Cations, anions and pairs available at each stage, on a log axis:
       PubChem single ions (pretraining), PubChem salts (pair training) and
       the real ionic liquids' training split (fine-tuning).
    b  For the pretraining ions and for the ions of the PubChem salts, how
       similar each is to its nearest real IL ion of the same sign.

Similarity is Tanimoto on Morgan fingerprints (radius 2, 2,048 bits), as in
the PubChem filter. The value for an ion is its highest similarity to any ion
of the same sign in the training split of the real ILs. Each pool is a random
sample of --sample distinct ions.

Run it after the data build (scripts/run/build_data.py):

    python figures/fig1_data_overview.py              # compute, save the numbers, draw
    python figures/fig1_data_overview.py --plot-only  # redraw from figures/data/

The numbers go to figures/data/fig1_data_overview.json and the figure to
figures/out/fig1_data_overview.pdf. Computing takes a minute or two of RDKit, so
on Sherlock run it in a job or an sh_dev session, not on a login node.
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
sys.path.insert(0, str(HERE))  # theme.py sits next to this file

BINS = (0.3, 0.5, 0.7)  # edges of the similarity classes
BIN_LABELS = ("below 0.3", "0.3 to 0.5", "0.5 to 0.7", "0.7 or above")
HISTOGRAM_BINS = 100  # equal bins on 0 to 1, saved so that distributions can be redrawn without the data
POOLS = ("ion cations", "ion anions", "salt cations", "salt anions")


def fingerprints(reference: dict[str, list[str]]) -> dict[str, list]:
    """Fingerprints of the reference ions, per sign."""
    from optimil2.data import similarity

    return {sign: similarity.fingerprints(ions) for sign, ions in reference.items()}


def nearest_similarity(ions: list[str], known: list, sample: int, seed: int) -> dict:
    """Sample `ions` and summarise each one's highest similarity to the `known` fingerprints.

    A sampled ion that RDKit cannot read is left out and counted under "unreadable".
    """
    from optimil2.data.similarity import nearest

    chosen = random.Random(seed).sample(ions, min(sample, len(ions)))
    values = [value for value in nearest(chosen, known) if value is not None]
    counts = [0] * (len(BINS) + 1)
    for value in values:
        counts[sum(value >= edge for edge in BINS)] += 1
    histogram = [0] * HISTOGRAM_BINS
    for value in values:
        histogram[min(int(value * HISTOGRAM_BINS), HISTOGRAM_BINS - 1)] += 1
    return {
        "pool": len(ions), "sampled": len(values), "unreadable": len(chosen) - len(values), "median": round(statistics.median(values), 4),
        "shares": [round(count / len(values), 4) for count in counts],
        "histogram": histogram,
    }


def column(path: Path, name: str) -> list[str]:
    """One column of a gzipped CSV."""
    with gzip.open(path, "rt", newline="") as file:
        return [row[name] for row in csv.DictReader(file)]


def load_reference(source: str, level: str) -> tuple[dict[str, list[str]], int, Path, dict]:
    """The training IL ions per sign, the number of training ILs, and the filtered PubChem folder with its summary.

    Stops if that folder was filtered against another IL collection than `source`.
    """
    from rdkit import RDLogger

    from optimil2.data.build.il_molecules import IL_SOURCES, read_table
    from optimil2.data.process.filtration import PUBCHEM_IONS_DIR, strictness
    from optimil2.paths import display

    RDLogger.DisableLog("rdApp.*")
    ions_dir = PUBCHEM_IONS_DIR / strictness(level).name
    summary = json.loads((ions_dir / "summary.json").read_text())
    if Path(summary["real_ils"]["source"]).parts[-2:] != IL_SOURCES[source][0].parts[-2:]:
        raise SystemExit(f"{display(ions_dir)} was filtered against {summary['real_ils']['source']}, not the {source} "
                         "collection. Rerun the filter with the same --source, or pass the matching one here.")
    train = [row for row in read_table(IL_SOURCES[source][1] / "graphs") if row["split"] == "train"]
    reference = {"cations": sorted({row["cation"] for row in train}), "anions": sorted({row["anion"] for row in train})}
    return reference, len(train), ions_dir, summary


def compute(source: str, level: str, sample: int, seed: int) -> dict:
    from optimil2.data.similarity import FINGERPRINT

    reference, pairs, ions_dir, summary = load_reference(source, level)

    pools = {
        "ion cations": ("cations", column(ions_dir / "cations.csv.gz", "smiles")),
        "ion anions": ("anions", column(ions_dir / "anions.csv.gz", "smiles")),
        "salt cations": ("cations", sorted(set(column(ions_dir / "pairs.csv.gz", "cation")))),
        "salt anions": ("anions", sorted(set(column(ions_dir / "pairs.csv.gz", "anion")))),
    }
    known = fingerprints(reference)
    similarity = {}
    for name, (sign, ions) in pools.items():
        similarity[name] = nearest_similarity(ions, known[sign], sample, seed)
        print(f"[fig1] {name}: {len(ions):,} ions, {similarity[name]['sampled']:,} sampled, "
              f"median nearest similarity {similarity[name]['median']}")

    return {
        "il_source": source,
        "strictness": summary["strictness"]["name"],
        "fingerprint": {"kind": "Morgan", **FINGERPRINT, "metric": "Tanimoto"},
        "sample": sample, "seed": seed,
        "bin_edges": list(BINS),
        "counts": {
            "pubchem ions": {"cations": summary["cations"]["count"], "anions": summary["anions"]["count"]},
            "pubchem salts": {"cations": summary["pairs"]["distinct_cations"], "anions": summary["pairs"]["distinct_anions"],
                              "pairs": summary["pairs"]["both_ions_pass"]},
            "ionic liquids": {"cations": len(reference["cations"]), "anions": len(reference["anions"]), "pairs": pairs},
        },
        "similarity": similarity,
    }


def short(count: int) -> str:
    """760123 -> "760k", 6041 -> "6.0k", 384 -> "384"."""
    if count >= 1e6:
        return f"{count / 1e6:.2g}M"
    if count >= 1e4:
        return f"{count / 1e3:.0f}k"
    if count >= 1e3:
        return f"{count / 1e3:.1f}k"
    return str(count)


def draw(data: dict, out: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import theme

    theme.apply_theme()
    fig, (left, right) = plt.subplots(1, 2, figsize=(2 * theme.PANEL[0] + 0.5, theme.PANEL[1]), gridspec_kw={"wspace": 0.62})

    # ---- a: counts per stage ----
    series = {"cations": theme.TEAL, "anions": theme.ORANGE_SOFT, "pairs": theme.GRAY_DARK}
    width = 0.29
    for stage_index, (stage, counts) in enumerate(data["counts"].items()):
        present = [name for name in series if name in counts]
        for slot, name in enumerate(present):
            x = stage_index + (slot - (len(present) - 1) / 2) * width
            left.bar(x, counts[name], width * 0.92, color=series[name], alpha=theme.FILL_ALPHA, linewidth=0,
                     label=name if stage_index == 1 else None)
            left.text(x, counts[name] * 1.15, short(counts[name]), ha="center", va="bottom", fontsize=theme.VALUE - 1)
    left.set_yscale("log")
    top = max(max(counts.values()) for counts in data["counts"].values())
    left.set_ylim(100, top * 6)
    left.set_xticks(range(len(data["counts"])), [stage.replace(" ", "\n") for stage in data["counts"]])
    left.tick_params(axis="x", length=0)
    left.set_ylabel("count")
    left.legend(loc="upper right", ncols=3, handlelength=1, columnspacing=1, borderaxespad=0)
    theme.panel_letter(left, "a")

    # ---- b: nearest-neighbour similarity per pool ----
    ramp = [theme.blend(theme.TEAL, share) for share in (0.14, 0.42, 0.72, 1.0)]
    rows = [name for name in POOLS if name in data["similarity"]][::-1]
    for row, name in enumerate(rows):
        start = 0.0
        for label, color, share in zip(BIN_LABELS, ramp, data["similarity"][name]["shares"]):
            percent = 100 * share
            right.barh(row, percent, 0.62, left=start, color=color, edgecolor="white", linewidth=0.6,
                       label=label if row == 0 else None)
            if percent >= 9:
                right.text(start + percent / 2, row, f"{percent:.0f}", ha="center", va="center", fontsize=theme.VALUE - 1)
            start += percent
    right.set_xlim(0, 100)
    right.set_ylim(-0.6, len(rows) - 0.4)
    right.set_yticks(range(len(rows)), [name.replace("ion ", "pubchem ions: ").replace("salt ", "pubchem salts: ") for name in rows])
    right.tick_params(axis="y", length=0)
    right.set_xlabel("ions (%)")
    theme.full_box(right)
    right.legend(title="similarity to nearest ionic liquid ion", title_fontsize=theme.LEGEND, loc="lower right",
                 bbox_to_anchor=(1, 1.01), ncols=4, handlelength=1, columnspacing=0.8, handletextpad=0.4, borderaxespad=0)
    theme.panel_letter(right, "b", x=-0.62)

    return theme.save(fig, out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", default="ilgen", choices=("il", "ilgen"), help="the real ILs: must be the collection PubChem was filtered against")
    parser.add_argument("--strictness", default="0", help="PubChem filter level to show (default 0, broad)")
    parser.add_argument("--sample", type=int, default=5000, help="ions sampled per pool for the similarity panel")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--plot-only", action="store_true", help="redraw from the saved numbers without reading the data volume")
    parser.add_argument("--data", type=Path, default=HERE / "data" / "fig1_data_overview.json", help="where the numbers are saved")
    parser.add_argument("--out", type=Path, default=HERE / "out" / "fig1_data_overview.pdf", help="figure file; a .png suffix gives a PNG")
    args = parser.parse_args()

    if not args.plot_only:
        args.data.write_text(json.dumps(compute(args.source, args.strictness, args.sample, args.seed), indent=2) + "\n")
        print(f"[fig1] numbers saved to {args.data}")
    print(f"[fig1] figure saved to {draw(json.loads(args.data.read_text()), args.out)}")


if __name__ == "__main__":
    main()
