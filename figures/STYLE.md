# Figure style

Every figure in `figures/` follows this style. `theme.py` implements it: call
`apply_theme()` before plotting and `save()` to write the file.

## Size and output

- Small, clean, vector figures. A single panel is about 2.8 × 2.2 in.
- Saved as PDF: 300 dpi, `bbox_inches="tight"`, `pad_inches=0.05`, `pdf.fonttype=42`.
- White background.

## Text

- Font: Helvetica, falling back to Arial. Sherlock has neither installed, so
  figures made there fall back to DejaVu Sans; make final versions on a machine
  that has Helvetica or Arial.
- Axis labels and titles 7 pt, tick labels 6 pt, value labels 6.5 pt.
- Legend 5.5 pt with no frame.
- Panel letters 8 pt bold lowercase at the top left.
- Lowercase text for axis and category labels.

## Axes

- Text and axes are near-black `#2B2B2B`.
- No top or right spines. Heatmaps, stacked bars and precision-recall plots get a full box.
- No grid. Axes 0.5 pt, ticks outward and 3 pt long.
- Rotate crowded x labels 45° (right-aligned). Keep grouped-bar labels horizontal with no tick marks.

## Colour

- Main colour, used for "ours": teal `#3CAFB9`.
- Comparison colour: orange `#F5870F`, desaturated about 40% when it sits beside teal.
- Grays: `#4A4A4A`, `#999999`, `#E0E0E0`.
- Single-series category plots use one teal desaturated 40% for every category, not a rainbow.
- In model comparisons "ours" is solid teal and goes last; competitors take muted, darker batlow-like hues.
- Sequential heatmaps run white to teal. Diverging ones run orange to white to teal. Thin white cell gridlines.

## Marks

- Bar, box, violin and histogram fills: alpha 0.27, no outlines, slightly rounded top corners. The "ours" bar is solid.
- Error bars: thin (0.5 pt) black with small caps.
- Lines: ours at 1.0 pt, others at 0.6 pt, small round white-edged markers, faint CI bands (alpha 0.08–0.12).
- Scatter points: small, alpha 0.3–0.4, no edge.

## Layout of this folder

- `theme.py`: the style as code.
- `data/make_figures.py`: the one script for the data figures. It computes their numbers from the data volume, saves them to `data/numbers.json`, and draws from that file, so every figure can be redrawn with `--plot-only` without the data volume. `--figures` picks which to draw, `--format png` and `--transparent` change the file type and background.
- `data/`: that script and the JSON file of numbers behind its figures.
- `schematics.py`: the method diagrams (fig6 representation, fig7 exchange, fig8 training stages, fig13 generation, fig15 architecture of variant B). They draw structure, not measured numbers, so nothing feeds them but the code; the counts in fig8 are constants at the top of the script, each with its source. fig13 is an illustration of sampling on a known salt, not a run of the model. Each is laid out in inches on its own canvas. `--only` picks one. Every schematic is written as PDF and PNG; the PNGs are for the blog.
- `results.py`: the model-result figures (fig9 denoising curves, fig10 partner benefit, fig11 validity, fig12 similarity). It reads the evaluation reports of the article runs from `$OPTIMIL2_DATA/runs`, saves what it needs, seed by seed, to `data/results_numbers.json`, and draws from that file, so `--plot-only` redraws without the data volume. `--figures` picks which to draw and `--format png` changes the file type. fig14 (valid salts of three pilot backbones) is drawn by the same script from the pilot's run folders, `--pilot-runs`.
- `out/`: the drawn figures.
