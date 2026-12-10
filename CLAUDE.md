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
    - `src/optimil2/data/similarity.py`: the one definition of similarity between ions (Tanimoto on Morgan fingerprints), used by the PubChem filter, the evaluation and the figures.
    - `src/optimil2/data/build/` creates model inputs.
      - `il_molecules.py` lists the collections of real ILs in `IL_SOURCES`: `il` (NIST and CEMP, the default) and `ilgen` (optional, larger, less documented, no licence so never committed). Each has its own module in `raw/` and `process/` and its own folders under `data/`; the IL scripts pick one with `--source`.
      - `il_molecules.py` decides which ILs are kept and how they are split into train and val. Every representation (graphs in `il_graphs.py`, strings in `il_strings.py`) is built from it, so that models are compared on the same molecules. Add a new representation the same way; do not filter or split anywhere else.
  - `src/optimil2/model/`: the generator, a masked discrete flow over the two ions of a salt. `config.py` (the one Config and checkpoints), `data.py` (ion blocks and batches) and `flow.py` (masking, loss, sampler) sit beside `modules/` (backbone, ion heads, melting-point scorer) and `train/` (the shared loop and one module per phase). Only functionality lives here; `scripts/model/` mirrors the structure and runs it. The design choices are recorded in the module docstrings.
  - `src/optimil2/evaluation/`: everything that scores a trained model. `generation.py` judges what the sampler makes from nothing (valid ions and pairs, distinct ones, how they are new, similarity to training ions); `denoising.py` judges how well hidden labels of held-out ILs are filled in and what the true partner is worth; `report.py` saves a report next to its checkpoint. Add a metric here, not in a script or in `model/train/`, which keeps only the validation loss its loop stops on.
- `scripts/`: thin entry points that import from `optimil2` and run something.
  - `scripts/run/`: `setup.py` prepares the project and `build_data.py` runs the complete data pipeline. `export_data.py` and `import_data.py` pack and unpack parts of the data folder (runs, ILGen, PubChem) to hand to another machine; their logic is `src/optimil2/data/bundle.py`.
  - `scripts/data/`: download and process datasets.
  - `scripts/model/`: smoke-test, train (`train/<phase>.py`) and sample the model.
  - `scripts/evaluation/`: one script per module of `optimil2.evaluation` (`generation.py`, `denoising.py`). Each writes `eval/<kind>.json` into the run's folder.
- Runs: every training run gets its own folder `data/runs/<name>_<key>/`, where the key is a hash of its whole configuration, its data and the run it started from (`model/config.py`: `start_run`, `find_run`). It holds `run.json`, `config.json`, `model.pt`, `log.jsonl`, `result.json` and `eval/`. Scripts take a run by its name, or by its full folder name when several runs share the name.
- `data/`: data files only, never code. Gitignored; recreate it by running `scripts/data/`.
- `repos/`: cloned external repos (e.g. FlowMol). Gitignored.
  - Clone them with `python scripts/run/setup.py --with-flowmol`.
  - They are for reading only. Never install them or their environments into `optimIL2`: they pin older, conflicting versions of Python, PyTorch and RDKit. To run one, use a separate conda environment.
- `investigate/`: one-off scripts for exploring a question. Not part of the pipeline; nothing imports them. Downloads are cached in `data/investigate/`.
- `docs/`, `research/`: notes and reference material.
