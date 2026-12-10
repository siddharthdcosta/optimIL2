# Ionic Liquid Generation

## Setup

Use Python 3.12 on Linux or macOS, a JDK with the Java source launcher (11 or newer), curl and gzip. Setup installs the project into the active environment, creates its data folders and downloads the pinned OPSIN parser. Processing runs offline.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python scripts/run/setup.py
```

Set `OPTIMIL2_DATA` before running the scripts to select a data volume. The default is the top-level `data/`. Use `setup.py --with-flowmol` for the optional reference checkout, `--skip-install` for an existing environment, or `--skip-opsin` for PubChem-only extraction.

## Data

| Stage | Tracked implementation | Files on the data volume |
|---|---|---|
| Download | `src/optimil2/data/raw/` | `raw/IL/ilthermo/<release>/ilthermo.sqlite`, pinned exports in `raw/IL/{cemp,cemp_ml}/<snapshot>/`, and `raw/pubchem/CID-SMILES.gz` |
| Process | `src/optimil2/data/process/` | `process/IL/` holds compounds, validated pairs, pure-IL systems and observations, and the structure review queue. `process/pubchem/` holds the reusable inventory and filtered SMILES and observed pairs per strictness level. |
| Build | `src/optimil2/data/build/` | `build/IL/{graphs,strings}/` and `build/pubchem/<level>/` hold tensors, split assignments, vocabularies and build statistics. |

```bash
python scripts/run/build_data.py
```

The default builds the experimental IL catalogue, graph and SMILES datasets, PubChem ion inventories, filtered ions, observed pairs and ion graphs at levels 0 and 1. Use `--skip-download` to rebuild offline from complete local archives, or `--strictness 0` for the broad set alone. Sherlock runs the independent acquisition stages concurrently. NIST saves each successful dataset request and resumes on rerun. By default the NIST archive holds every pure-IL dataset plus one mixture dataset for each compound never measured pure, about 19,000 of the 51,000 datasets; `get_ils.py --mixtures` archives all of them. The PubChem inventory is reused when its source checksum matches. Filtering uses the training IL reference and excludes held-out ion skeletons. Use the same IL split flags across filtering and building. `--ion-val-fraction` controls the separate PubChem pretraining split.

ILGen is an optional second collection of real ILs: about 7,200 pairs as bare SMILES, against about 3,150 documented pairs from NIST and CEMP. `build_data.py --with-ilgen` also downloads, processes and builds it, into its own folders (`raw/ILGen/`, `process/ILGen/`, `build/ILGen/`). Each IL script takes `--source ilgen` to do the same one step at a time; the default source is always the NIST and CEMP catalogue. `build_data.py --reference ilgen` filters PubChem against ILGen instead of the default catalogue: the allowed elements, size limits, held-out ions and class numbering all come from the reference, and `process/pubchem/<level>/summary.json` records which one was used. The Sherlock jobs use ILGen. The ILGen files have no licence, so they and everything built from them stay on the data volume and out of Git.

`process_ils.py --melting-below-k 373.15` also writes a low-melting view. All eligible pairs stay in `pairs.csv`, including salts observed only as mixture components. Pure measurements retain source links. Mixture datasets supply compound identities only; their measurements are not processed. The CEMP prediction workbook stays in raw storage. Review decisions live in version control. [Data schema, validation and coverage](docs/data.md)

For a shorter run, use `get_ils.py --limit 2` and `process_ils.py --preview 2`. This reads the complete CEMP experimental exports and two NIST datasets per system size. Its output data root is `$OPTIMIL2_DATA/previews/nist_2`. To run the IL builders on that preview, point `OPTIMIL2_DATA` there.

### Handing data to someone else

What is slow to recompute, or cannot be rebuilt identically because PubChem changes its dump, can be packed and unpacked instead of built:

```bash
python scripts/run/export_data.py --to /path/to/export     # on the machine that has the data
python scripts/run/import_data.py --from /path/to/export   # on the other machine, after transferring the folder
```

The export writes one archive per part and a `manifest.json` with their checksums. The parts are `runs` (every trained run: weights, logs, evaluations), `ilgen` (the ILGen collection as downloaded, processed and built), `pubchem` (the dump, the inventory, the filtered sets and the ion graphs) and `il` (the NIST and CEMP catalogue; not in the default). `--parts` picks among them on either side. The import checks every archive first and unpacks into the data folder, `data/` or `OPTIMIL2_DATA`, where the code reads it; it stops if a run or data folder is already there unless `--replace` is given. The archives hold ILGen structures, which have no licence: share them directly, never through a public link.

## Sherlock

The Sherlock checkout keeps its Slurm scripts in a local `jobs/` directory. Submit from the root of that checkout. The jobs load the tested Python, Java and X11 modules, use a shared venv and store datasets on scratch by default. Jobs 01 and 02 run independently. Job 03 uses both results.

```bash
mkdir -p logs
env_job=$(sbatch --parsable jobs/00_env.sbatch)
il_job=$(sbatch --parsable --dependency=afterok:$env_job jobs/01_ils.sbatch)
pub_job=$(sbatch --parsable --dependency=afterok:$env_job jobs/02_pubchem.sbatch)
sbatch --dependency=afterok:$il_job:$pub_job jobs/03_ions.sbatch
```

For a durable research snapshot, copy the selected release, source manifests, processed catalogue and split assignments to persistent project storage. [Sherlock storage](https://www.sherlock.stanford.edu/docs/storage/)

## Models

`src/optimil2/model/` holds the generator: a masked discrete flow over the two
ions of a salt. A salt is a cation graph and an anion graph with no bonds
between them. Training hides atom and bond labels behind a MASK symbol, each
ion at its own noise level, and a small graph transformer predicts the hidden
labels from the visible ones. Sampling starts from two fully hidden ions of
drawn sizes and reveals a few labels per step.

| File | What it holds |
|---|---|
| `config.py` | the one `Config` every part reads, and checkpoints under `data/runs/<name>_<key>/` |
| `data.py` | ions as padded blocks, salts as pairs of rows, batching, the size prior, decoding |
| `flow.py` | masking, the loss, the sampler (guidance; optional charge, connection and valence rules), `generate` |
| `modules/backbone.py` | the shared graph transformer; block-diagonal attention, no positional input |
| `modules/ion_heads.py` | per-sign adapters and the gated exchange between the two ions (`none`, `vector`, `four`, `atoms`) |
| `modules/property_predictor.py` | the melting-point scorer, a separate model |
| `train/` | the shared training loop and one module per phase |

The design choices are recorded at the top of each file. Scripts mirror the
package: `scripts/model/train/<phase>.py` runs `optimil2.model.train.<phase>`.

```bash
python scripts/model/smoke_test.py                            # the nine checks of MODEL.plan.md, CPU
python scripts/model/train/pre_lone_ions.py                   # 1. backbone on single PubChem ions
python scripts/model/train/pre_pairs.py --start pre_lone_ions # 2. ion heads on PubChem salts, backbone frozen
python scripts/model/train/il_finetune.py --start pre_pairs   # 3. the real ionic liquids
python scripts/model/train/predictor.py                       # 4. melting-point scorer, independent of 1-3
python scripts/evaluation/generation.py --name il_finetune    # what it generates: validity, variety, novelty, similarity
python scripts/evaluation/denoising.py --name il_finetune     # held-out ILs: losses, bond metrics, what the true partner is worth
python scripts/model/sample.py --name il_finetune --count 100 # salts as SMILES, optionally for a given ion
python scripts/model/sample.py --name il_finetune --count 100 --constrain --connect --valence  # with the sampler rules
```

Each training run writes to its own folder, `data/runs/<name>_<key>/`. The key
is a hash of the run's whole configuration, its data and the run it started
from, so any change of architecture or setting gets a new folder and the same
run repeated replaces itself. The folder holds `run.json` (phase, data, parent
run, code version), `config.json`, `model.pt`, `log.jsonl` (training and
validation losses), `result.json` and `eval/`. Wherever a script takes a run
(`--start`, `--name`), its name alone is enough while only one run has it;
otherwise the script lists the full folder names to choose from.

Every training script takes the `Config` fields as flags (`--exchange atoms`,
`--freeze-backbone`, `--layers 8`); a flag that is not given keeps the value
of the phase or of the checkpoint being continued. The sampler rules
(`--constrain`, `--connect`, `--valence`) are off by default: they raise valid
salts from about 600-700 to about 970 per 1,000 draws, and the numbers
without them are the measure of the network itself. Measured results are in
`docs/model_results.md`.

### Evaluation

Everything that scores a checkpoint is in `src/optimil2/evaluation/`, with one
script per module in `scripts/evaluation/`. Each script writes a JSON report to
the run's `eval/` folder. Pass `--source ilgen` when the model was trained for
the ILGen collection, as the Sherlock data is.

| Script | Module | What it reports |
|---|---|---|
| `generation.py` | `evaluation/generation.py` | From 5,000 draws from nothing, invalid ones included: valid cations, anions and pairs; failures by reason (`valence`, `pieces`, `charge`, `radical`); distinct cations, anions and pairs among the valid pairs; each distinct pair as a training pair, a new pairing, a new cation only, a new anion only or both new; similarity of the new ions to their nearest training ion, beside the same for the real held-out ions. `--recover N` adds how often the true partner of a held-out ion is returned. |
| `denoising.py` | `evaluation/denoising.py` | On the held-out ILs, with 25%, 50% and 75% of one ion hidden and its partner in view: atom and bond cross-entropy, bond precision, recall and F1, bond type accuracy, and the benefit of the true partner over a substitute of the same sign and size. Also the validation loss and the loss by time. |

Compare checkpoints at the same `--draws`, `--seed` and sampler flags: they are
then asked for the same sizes, hidden labels and substitutes. `--tag` keeps
reports for several sampler settings apart. The definitions and the reasons
behind them are at the top of each module.

See `docs/data.md` for a survey of all data sources.
