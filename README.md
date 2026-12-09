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
| Process | `src/optimil2/data/process/` | `process/IL/` holds compounds, validated pairs, systems, observations and the structure review queue. `process/pubchem/` holds the reusable inventory and filtered SMILES and observed pairs per strictness level. |
| Build | `src/optimil2/data/build/` | `build/IL/{graphs,strings}/` and `build/pubchem/<level>/` hold tensors, split assignments, vocabularies and build statistics. |

```bash
python scripts/run/build_data.py
```

The default builds the experimental IL catalogue, graph and SMILES datasets, PubChem ion inventories, filtered ions, observed pairs and ion graphs at levels 0 and 1. Use `--skip-download` to rebuild offline from complete local archives, or `--strictness 0` for the broad set alone. Sherlock runs the independent acquisition stages concurrently. NIST saves each successful dataset request and resumes on rerun. The PubChem inventory is reused when its source checksum matches. Filtering uses the training IL reference and excludes held-out ion skeletons. Use the same IL split flags across filtering and building. `--ion-val-fraction` controls the separate PubChem pretraining split.

`process_ils.py --melting-below-k 373.15` also writes a low-melting view. All eligible pairs stay in `pairs.csv`, including salts observed only as mixture components. Pure and mixture measurements retain source links. The CEMP prediction workbook stays in raw storage. Review decisions live in version control. [Data schema, validation and coverage](docs/data.md)

For a shorter run, use `get_ils.py --limit 2` and `process_ils.py --preview 2`. This reads the complete CEMP experimental exports and two NIST datasets per system size. Its output data root is `$OPTIMIL2_DATA/previews/nist_2`. To run the IL builders on that preview, point `OPTIMIL2_DATA` there.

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
| `config.py` | the one `Config` every part reads, and checkpoints under `data/model/<name>/` |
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
python scripts/model/evaluate.py --name il_finetune           # losses, partner information, generation counts
python scripts/model/sample.py --name il_finetune --count 100 # salts as SMILES, optionally for a given ion
python scripts/model/sample.py --name il_finetune --count 100 --constrain --connect --valence  # with the sampler rules
```

Every training script takes the `Config` fields as flags (`--exchange atoms`,
`--freeze-backbone`, `--layers 8`); a flag that is not given keeps the value
of the phase or of the checkpoint being continued. The sampler rules
(`--constrain`, `--connect`, `--valence`) are off by default: they raise valid
salts from about 600-700 to about 970 per 1,000 draws, and the numbers
without them are the measure of the network itself. Measured results are in
`docs/model_results.md`.

### Evaluation

`optimil2.evaluation.score_salts` counts what a two-ion model generated, per
1,000 draws: valid cations, valid anions and valid salts, the invalid draws by
reason (`valence`, `pieces`, `charge`, `radical`), and the distinct valid salts
split by how they are new (a new pairing of two training ions, one new ion, two
new ions). `optimil2.evaluation.evaluate` scores any list of salt SMILES by
validity, uniqueness, novelty and the share that are one +1 and one -1 ion.

See `docs/data.md` for a survey of all data sources.
