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

`src/optimil2/model_primitive/` holds two first, crude generative models.
Neither is trained yet and there is no training loop.

- **Graph model.** Discrete diffusion on the IL graphs, in the style of
  DiGress. Noise replaces atom and bond classes at random, a small graph
  transformer predicts the clean classes, and sampling walks back from pure
  noise.
- **String model.** The controlled baseline for it: the same diffusion on the
  characters of the SMILES. A small bidirectional transformer predicts the
  clean character of every position at once; nothing is generated left to
  right.

The two share everything except the representation and the denoiser. Both use
the one noise process in `noise.py`: classes are redrawn from their training
frequencies (marginal transitions), on a cosine schedule with 500 steps, and
sampling uses the same posterior. Both train on cross-entropy against the
clean classes, on the same ILs with the same split, and both are scored by
`optimil2.evaluation`. The dimensions below describe the historical baseline. Builders derive current class counts from the catalogue.

| | Graph model | String model |
|---|---|---|
| One IL is | 56 atom slots and their 1,540 pairs | 128 character positions |
| Classes | 23 atom classes, 4 bond classes | 31 character classes |
| Padding, diffused like any other class | the empty atom slot | the padding character |
| Denoiser | dense graph transformer, 1.32M parameters, blind to atom order | bidirectional transformer, 1.27M parameters, learned position embeddings |
| Loss | atoms + 5 × bonds | characters |
| Code | `diffusion.py`, `denoiser.py`, `checks.py` | `string_diffusion.py`, `string_denoiser.py`, `string_checks.py` |

The design choices are recorded at the top of each of those files.

```bash
python scripts/model/smoke_test.py          # graph model, about 40 seconds
python scripts/model/smoke_test_string.py   # string model, about 25 seconds
```

Each builds its model with random weights and runs forward passes on real ILs,
one backward pass and full sampling, on CPU and on MPS if available. The
string test needs both `data/build/IL/` folders: it also checks that they
hold the same ILs row for row. Samples from the untrained models are not valid
molecules; that is expected.

```python
from optimil2.model_primitive.diffusion import build_model
from optimil2.model_primitive.string_diffusion import build_string_model

graph_model = build_model()            # random weights, sized from data/build/IL/graphs/
parts = graph_model.loss(x0, e0)       # x0: (B, 56) atom classes, e0: (B, 56, 56) bond classes
x, e = graph_model.sample(8)           # 8 generated graphs

string_model = build_string_model()    # random weights, sized from data/build/IL/strings/
parts = string_model.loss(tokens0)     # tokens0: (B, 128) character classes
tokens = string_model.sample(8)        # 8 generated strings
```

### Evaluation

`optimil2.evaluation.evaluate` scores samples given as SMILES, so both models
go through the same code:

```python
from optimil2.data import molgraph, molstring
from optimil2.data.build.il_graphs import IL_GRAPHS_DIR
from optimil2.data.build.il_molecules import split_smiles
from optimil2.data.build.il_strings import IL_STRINGS_DIR
from optimil2.evaluation import evaluate

train_smiles = split_smiles(IL_GRAPHS_DIR, "train")   # IL_STRINGS_DIR gives the same list
graph_vocab = molgraph.Vocab.load(IL_GRAPHS_DIR / "vocab.json")
string_vocab = molstring.CharVocab.load(IL_STRINGS_DIR / "vocab.json")

from_graphs = [molgraph.to_smiles(x[i], e[i], graph_vocab) for i in range(len(x))]
from_strings = [molstring.decode(row, string_vocab) for row in tokens]
print(evaluate(from_graphs, train_smiles))    # valid ..%, unique ..%, novel ..%, ion pairs ..%
print(evaluate(from_strings, train_smiles))
```

| Metric | Meaning |
|---|---|
| `validity` | Share of samples that RDKit parses and that have net charge 0 |
| `uniqueness` | Share of the valid samples that are distinct |
| `novelty` | Share of the distinct valid samples that are not in the training set |
| `ion_pair` | Share of samples that are one +1 ion and one -1 ion without radicals, which is what the training data calls an IL |

Validity alone is lenient: a neutral molecule with no ions passes. `ion_pair`
is the number that says whether a model makes ionic liquids.

See `docs/data.md` for a survey of all data sources.
