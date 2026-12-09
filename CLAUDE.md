# CLAUDE.md

## Purpose

The purpose of this project is **ionic liquid generation**.

## Environment

This project uses the `optimIL2` conda environment (Python 3.12). Activate it before running any code:

```bash
conda activate optimIL2
```

Main dependencies: numpy, PyTorch, RDKit, and PyTorch Geometric (`torch_geometric`). These are installed with pip inside the conda environment, since PyTorch no longer publishes conda packages.

Dependencies are listed in `pyproject.toml` under `dependencies`, which is the single source of truth. `environment.yml` pins Python 3.12 and installs the project with `pip install -e .`. When adding a dependency, add it to `pyproject.toml` only, then rerun `pip install -e .`.

- With conda: `conda env create -f environment.yml`
- Without conda: activate a Python 3.12 venv and run `python scripts/run/setup.py`.

The project itself is installed as an editable package (`optimil2`), so `import optimil2` works from any script or notebook without `sys.path` changes.

## Layout

- `src/optimil2/`: importable project code. Reusable logic (data processing, datasets, models) goes here.
  - `src/optimil2/data/`: code for downloading and processing data.
    - `src/optimil2/data/raw/`: one module per source that downloads untouched files into `data/raw/<source>/`, plus shared helpers in `download.py`. Scripts in `scripts/data/` only call these.
    - `src/optimil2/data/process/`: code that reads `data/raw/` and writes cleaned files to `data/process/`. Never modifies `data/raw/`.
    - `src/optimil2/data/build/` creates model inputs.
      - `il_molecules.py` decides which ILs are kept and how they are split into train and val. Every representation (graphs in `il_graphs.py`, strings in `il_strings.py`) is built from it, so that models are compared on the same molecules. Add a new representation the same way; do not filter or split anywhere else.
  - `src/optimil2/model/`: the generator, a masked discrete flow over the two ions of a salt. `config.py` (the one Config and checkpoints), `data.py` (ion blocks and batches) and `flow.py` (masking, loss, sampler) sit beside `modules/` (backbone, ion heads, melting-point scorer) and `train/` (the shared loop and one module per phase). Only functionality lives here; `scripts/model/` mirrors the structure and runs it. The design choices are recorded in the module docstrings.
  - `src/optimil2/evaluation.py`: metrics for generated molecules (validity, uniqueness, novelty). They are computed on SMILES, so every model is scored by the same code.
- `scripts/`: thin entry points that import from `optimil2` and run something.
  - `scripts/run/`: `setup.py` prepares the project and `build_data.py` runs the complete data pipeline.
  - `scripts/data/`: download and process datasets.
  - `scripts/model/`: smoke-test, train (`train/<phase>.py`), evaluate and sample the model.
- `data/`: data files only, never code. Gitignored; recreate it by running `scripts/data/`.
- `repos/`: cloned external repos (e.g. FlowMol). Gitignored.
  - Clone them with `python scripts/run/setup.py --with-flowmol`.
  - They are for reading only. Never install them or their environments into `optimIL2`: they pin older, conflicting versions of Python, PyTorch and RDKit. To run one, use a separate conda environment.
- `investigate/`: one-off scripts for exploring a question. Not part of the pipeline; nothing imports them. Downloads are cached in `data/investigate/`.
- `docs/`, `research/`: notes and reference material.
