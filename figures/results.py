"""The model-result figures: how the four variants fill in an ion, use the partner, and generate.

    9   denoising         a, b: atom cross-entropy against the share of an ion that is hidden, per variant.
                          c: variant B minus variant A, seed by seed: what the exchange itself changes.
    10  partner benefit   what a wrong partner and no partner cost over the true one. a: cations. b: anions.
    11  validity          valid pairs per variant, without and with the three sampler rules.
    12  similarity        new generated ions beside real unseen ions: similarity to the nearest training ion.
    14  pilot backbones   valid salts per 1,000 draws of three single-ion backbones of the pilot, as the
                          connectivity inputs and then depth and pair pooling were added.

Figures 9 to 12 are the article runs. The variants (docs/experiments.md), three seeds each:

    A   nothing crosses between the ions
    B   the partner's super node crosses
    C   every atom attends over the partner's atoms
    D   as B, without the spanning-tree feature

The numbers come from the evaluation reports of the IL-stage runs,
$OPTIMIL2_DATA/runs/il_<variant>_s<seed>_<key>/eval/{denoising,generation,generation_rules}.json.
They are saved, seed by seed, to figures/data/results_numbers.json and the
figures are drawn from that file, so they can be redrawn without the runs.

    python figures/results.py                          # read the runs, save the numbers, draw as PDF
    python figures/results.py --plot-only --format png # redraw from the saved numbers

Validity without rules is out of 5,000 draws and with rules out of 1,000, so
figure 11 shows shares. Figure 12 is variant B, seed 0.

Figure 14 is the pilot (docs/model_results.md: NIST and CEMP ILs, not ILGen), read
from eval_steps256.json of three runs under --pilot-runs: 1,000 draws at 256
sampler steps, no sampler rules. Each backbone was trained once and sampled
once, so its error bars are one standard error of a count out of 1,000 draws
and say nothing of the spread between training runs.
"""
import argparse
import json
import math
import os
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import theme
from theme import GRAY, GRAY_DARK, INK, ORANGE_SOFT, TEAL

HERE = Path(__file__).resolve().parent
NUMBERS = HERE / "data" / "results_numbers.json"
OUT = HERE / "out"

VARIANTS = ("A", "B", "C", "D")
SEEDS = (0, 1, 2)
SHARES = ("0.25", "0.5", "0.75")
SIGNS = ("cation", "anion")
# Ours is solid teal and drawn last; the others take muted, darker hues.
LOOK = {"A": "#34476B", "C": "#857A3C", "D": "#9A5B52", "B": TEAL}
NAMES = {"A": "A · no exchange", "C": "C · atom attention", "D": "D · B without tree feature", "B": "B · super node (ours)"}


# ---------- the numbers ----------

def collect(runs: Path) -> dict:
    """What the four figures show, one value per seed, read from the run folders."""
    def report(variant: str, seed: int, kind: str) -> dict:
        found = sorted(path for path in runs.glob(f"il_{variant}_s{seed}_*") if (path / "eval" / f"{kind}.json").is_file())
        if len(found) != 1:
            raise SystemExit(f"expected one run il_{variant}_s{seed} with eval/{kind}.json under {runs}, found {len(found)}")
        return json.loads((found[0] / "eval" / f"{kind}.json").read_text())

    numbers: dict = {"atom": {}, "partner": {}, "valid": {}, "draws": {}}
    for variant in VARIANTS:
        denoising = [report(variant, seed, "denoising")["denoising"] for seed in SEEDS]
        numbers["atom"][variant] = {
            sign: {share: [one[sign][share]["atom_nats_per_label"] for one in denoising] for share in SHARES} for sign in SIGNS
        }
        numbers["partner"][variant] = {
            sign: {share: {kind: [one[sign][share]["partner"]["atom"][f"{kind}_minus_true"] for one in denoising]
                           for kind in ("swapped", "hidden")} for share in SHARES} for sign in SIGNS
        }
        numbers["valid"][variant] = {}
        for name, kind in (("no_rules", "generation"), ("rules", "generation_rules")):
            counts = [report(variant, seed, kind)["counts"] for seed in SEEDS]
            numbers["valid"][variant][name] = [100 * one["valid"]["pairs"] / one["draws"] for one in counts]
            numbers["draws"][name] = counts[0]["draws"]
    numbers["similarity"] = {"variant": "B", "seed": 0, **report("B", 0, "generation")["similarity"]}
    return numbers


PILOT_RUNS = ("lone_base", "lone_walk_tree", "lone_wt_pool_8x8")  # each adds to the one before


def collect_pilot(runs: Path) -> dict | None:
    """Valid salts of the three pilot backbones at 256 sampler steps, or None if their reports are not there."""
    reports = [runs / name / "eval_steps256.json" for name in PILOT_RUNS]
    if not all(path.is_file() for path in reports):
        return None
    read = [json.loads(path.read_text()) for path in reports]
    return {"sampler_steps": read[0]["sampler"]["steps"],
            "backbones": [{"run": name, "valid": one["generated"]["valid_salts"], "draws": one["generated"]["draws"]}
                          for name, one in zip(PILOT_RUNS, read)]}


# ---------- shared drawing ----------

def share_axis(axis, label: str) -> list[float]:
    """The x axis of figures 9 and 10: the share of the ion's labels that is hidden."""
    places = [float(share) for share in SHARES]
    axis.set_xticks(places, [f"{100 * place:.0f}%" for place in places])
    axis.set_xlim(0.19, 0.81)
    axis.set_xlabel(label)
    return places


def spread(values: list[float]) -> float:
    return stdev(values) if len(values) > 1 else 0.0


# ---------- the figures ----------

def figure_9(numbers: dict):
    fig, (cations, anions, gain) = plt.subplots(1, 3, figsize=(3 * theme.PANEL[0] - 1.0, theme.PANEL[1]), layout="constrained",
                                               gridspec_kw={"width_ratios": (1, 1, 0.92)})
    for axis, sign in ((cations, "cation"), (anions, "anion")):
        places = share_axis(axis, "labels of the ion hidden")
        for variant in LOOK:
            values = numbers["atom"][variant][sign]
            centre = [mean(values[share]) for share in SHARES]
            wide = [spread(values[share]) for share in SHARES]
            ours = variant == "B"
            axis.plot(places, centre, color=LOOK[variant], linewidth=1.0 if ours else 0.6, marker="o", markersize=2.6,
                      markeredgecolor="white", markeredgewidth=0.4, label=NAMES[variant], zorder=3 if ours else 2)
            axis.fill_between(places, [c - w for c, w in zip(centre, wide)], [c + w for c, w in zip(centre, wide)],
                              color=LOOK[variant], alpha=0.1, linewidth=0)
        axis.set_title(f"{sign}s", loc="left", pad=3)
    cations.set_ylabel("atom cross-entropy\n(nats per hidden label)")
    cations.legend(loc="upper left", handlelength=1.4, borderaxespad=0.2)

    # B and A differ by less than the curves above can show, so the third panel takes their difference.
    places = share_axis(gain, "labels of the ion hidden")
    gain.axhline(0, color=GRAY, linewidth=0.5, zorder=1)
    for sign, color, shift in (("cation", TEAL, -0.035), ("anion", ORANGE_SOFT, 0.035)):
        pairs = [[b - a for a, b in zip(numbers["atom"]["A"][sign][share], numbers["atom"]["B"][sign][share])] for share in SHARES]
        x = [place + shift for place in places]
        for place, values in zip(x, pairs):  # the three seeds
            gain.scatter([place] * len(values), values, s=5, color=color, alpha=0.35, linewidths=0, zorder=2)
        gain.errorbar(x, [mean(values) for values in pairs], yerr=[spread(values) for values in pairs], fmt="o", color=color,
                      markersize=3.2, markeredgecolor="white", markeredgewidth=0.4, ecolor=INK, elinewidth=0.5, capsize=1.5,
                      label=f"{sign}s", zorder=3)
    gain.set_ylabel("B minus A\n(nats per hidden label)")
    gain.set_title("change from the exchange", loc="left", pad=3)
    gain.legend(loc="lower left", handlelength=1, borderaxespad=0.2)
    theme.panel_letter(cations, "a", x=-0.3)
    theme.panel_letter(anions, "b", x=-0.16)
    theme.panel_letter(gain, "c", x=-0.42)
    return fig


def figure_10(numbers: dict):
    fig, axes = plt.subplots(1, 2, figsize=(2 * theme.PANEL[0] + 0.9, theme.PANEL[1]), sharey=True, layout="constrained")
    dashes = {"swapped": "-", "hidden": (0, (3, 2))}
    for axis, sign in zip(axes, SIGNS):
        places = share_axis(axis, "labels of the target ion hidden")
        axis.axhline(0, color=LOOK["A"], linewidth=0.6, zorder=1)  # variant A: nothing crosses, so nothing changes
        for variant in ("C", "D", "B"):
            for kind, dash in dashes.items():
                values = numbers["partner"][variant][sign]
                centre = [mean(values[share][kind]) for share in SHARES]
                wide = [spread(values[share][kind]) for share in SHARES]
                ours = variant == "B"
                axis.plot(places, centre, color=LOOK[variant], linestyle=dash, linewidth=1.0 if ours else 0.6, marker="o",
                          markersize=2.6, markeredgecolor="white", markeredgewidth=0.4, zorder=3 if ours else 2)
                axis.fill_between(places, [c - w for c, w in zip(centre, wide)], [c + w for c, w in zip(centre, wide)],
                                  color=LOOK[variant], alpha=0.1, linewidth=0)
        axis.set_title(f"{sign}s", loc="left", pad=3)
    axes[0].set_ylabel("extra atom cross-entropy\nover the true partner (nats)")
    key = [Line2D([], [], color=GRAY_DARK, linewidth=0.8, linestyle=dashes["swapped"], label="a wrong partner in view"),
           Line2D([], [], color=GRAY_DARK, linewidth=0.8, linestyle=dashes["hidden"], label="the partner hidden"),
           Line2D([], [], linewidth=0, label=" ")]
    key += [Line2D([], [], color=LOOK[variant], linewidth=1.0 if variant == "B" else 0.6, label=NAMES[variant]) for variant in ("C", "D", "B")]
    key += [Line2D([], [], color=LOOK["A"], linewidth=0.6, label="A · no exchange:\nzero by construction")]
    fig.legend(handles=key, loc="outside right center", handlelength=1.8)
    theme.panel_letter(axes[0], "a", x=-0.3)
    theme.panel_letter(axes[1], "b", x=-0.06)
    return fig


def figure_11(numbers: dict):
    fig, axis = plt.subplots(figsize=(theme.PANEL[0] + 0.3, theme.PANEL[1]), layout="constrained")
    width = 0.36
    series = (("no_rules", GRAY_DARK, theme.FILL_ALPHA, "no rules"), ("rules", TEAL, 1.0, "charge, connection and valence rules"))
    for slot, (key, color, alpha, name) in enumerate(series):
        values = [numbers["valid"][variant][key] for variant in VARIANTS]
        x = [index + (slot - 0.5) * width for index in range(len(VARIANTS))]
        centre, wide = [mean(v) for v in values], [spread(v) for v in values]
        axis.bar(x, centre, width * 0.92, color=color, alpha=alpha, linewidth=0, label=name)
        axis.errorbar(x, centre, yerr=wide, fmt="none", ecolor=INK, elinewidth=0.5, capsize=1.5)
        for place, value, bar in zip(x, centre, wide):
            axis.text(place, value + bar + 1.5, f"{value:.1f}", ha="center", va="bottom", fontsize=theme.VALUE - 1)
    axis.set_xticks(range(len(VARIANTS)), ["A\nno exchange", "B\nsuper node", "C\natoms", "D\nB, no tree"])
    axis.tick_params(axis="x", length=0)
    axis.set_ylim(0, 110)
    axis.set_yticks(range(0, 101, 25))
    axis.set_ylabel("valid pairs (% of draws)")
    axis.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=2, handlelength=1, columnspacing=1, borderaxespad=0)
    return fig


def figure_12(numbers: dict):
    fig, axis = plt.subplots(figsize=theme.PANEL, layout="constrained")
    similarity = numbers["similarity"]
    places = {("generated", "cations"): 0.0, ("held_out", "cations"): 1.0, ("generated", "anions"): 2.5, ("held_out", "anions"): 3.5}
    for (which, sign), x in places.items():
        ions = similarity[which][sign]
        color = TEAL if which == "generated" else GRAY_DARK
        # The middle half of the ions as a soft bar, the median as a line across it.
        axis.bar(x, ions["q75"] - ions["q25"], 0.5, bottom=ions["q25"], color=color, alpha=theme.FILL_ALPHA, linewidth=0)
        axis.plot([x - 0.25, x + 0.25], [ions["median"]] * 2, color=color, linewidth=1.0, solid_capstyle="butt")
        axis.text(x + 0.31, ions["median"], f"{ions['median']:.2f}", ha="left", va="center", fontsize=theme.VALUE - 1)
    axis.set_xticks(list(places.values()), ["generated\ncations", "unseen\ncations", "generated\nanions", "unseen\nanions"])
    axis.tick_params(axis="x", length=0)
    axis.set_xlim(-0.5, 4.2)
    axis.set_ylim(0, 1)
    axis.set_ylabel("similarity to nearest training ion")
    return fig


def figure_14(numbers: dict):
    fig, axis = plt.subplots(figsize=theme.PANEL, layout="constrained")
    for index, backbone in enumerate(numbers["pilot"]["backbones"]):
        share = backbone["valid"] / backbone["draws"]
        error = 1000 * math.sqrt(share * (1 - share) / backbone["draws"])  # one standard error of the count
        axis.bar(index, 1000 * share, 0.6, color=theme.TEAL_SOFT, alpha=theme.FILL_ALPHA, linewidth=0)
        axis.errorbar(index, 1000 * share, yerr=error, fmt="none", ecolor=INK, elinewidth=0.5, capsize=1.5)
        axis.text(index, 1000 * share + error + 14, f"{1000 * share:.0f}", ha="center", va="bottom", fontsize=theme.VALUE - 1)
    axis.set_xticks(range(len(PILOT_RUNS)), ["base", "+ walk and tree\nfeatures", "+ depth and\npair pooling"])
    axis.tick_params(axis="x", length=0)
    axis.set_ylim(0, 1000)
    axis.set_ylabel("valid salts per 1,000 draws")
    return fig


FIGURE_FILES = {9: ("fig9_denoising", figure_9), 10: ("fig10_partner", figure_10), 11: ("fig11_validity", figure_11),
                12: ("fig12_similarity", figure_12), 14: ("fig14_pilot_backbones", figure_14)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--figures", type=int, nargs="+", choices=sorted(FIGURE_FILES), default=sorted(FIGURE_FILES), help="which figures to draw (default: all)")
    parser.add_argument("--plot-only", action="store_true", help="redraw from the saved numbers without reading the runs")
    parser.add_argument("--format", default="pdf", choices=("pdf", "png"), help="file type of the figures")
    parser.add_argument("--pilot-runs", type=Path, default=HERE.parent / "data" / "runs", help="run folders of the pilot, for figure 14")
    args = parser.parse_args()

    if not args.plot_only:
        runs = Path(os.environ.get("OPTIMIL2_DATA", HERE.parent / "data")) / "runs"
        saved = json.loads(NUMBERS.read_text()) if NUMBERS.is_file() else {}
        numbers = collect(runs)
        numbers["pilot"] = collect_pilot(args.pilot_runs) or saved.get("pilot")  # keep the saved ones where the pilot is absent
        NUMBERS.write_text(json.dumps(numbers, indent=1) + "\n")
        print(f"[figures] numbers saved to {NUMBERS}")
    numbers = json.loads(NUMBERS.read_text())
    theme.apply_theme()
    OUT.mkdir(exist_ok=True)
    for number in args.figures:
        if number == 14 and not numbers.get("pilot"):
            print(f"[figures] figure 14 skipped: no pilot reports under {args.pilot_runs} and none saved")
            continue
        name, make = FIGURE_FILES[number]
        fig = make(numbers)
        print(f"[figures] saved {theme.save(fig, OUT / f'{name}.{args.format}')}")
        plt.close(fig)


if __name__ == "__main__":
    main()
