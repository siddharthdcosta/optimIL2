# Handoff: the two-ion model

State of `feature/model-initial` after the overnight build. Results, with every number labelled,
are in [`docs/model_results.md`](docs/model_results.md); this file says what exists, what was
checked, how to launch training, and what is still open.

Last updated: 2026-12-08 22:10 UTC (phase 1 still training; this file is updated as runs finish).

## Read this first

1. **Nothing is pushed.** This machine has no GitHub credentials (`git push` fails with "could
   not read Username"). All commits are local on `feature/model-initial`, authored by
   Siddharth D'costa, with no co-author trailers. Run `git push origin feature/model-initial`
   from a machine that is logged in.
2. **A second agent session shares this working tree.** It finished the NIST download, built the
   full data, edited `src/optimil2/data/raw/ilthermo.py` (accept extra NIST points) and left
   that edit uncommitted. I did not touch or commit that file. Decide whether to keep it.
3. **"Near-zero" overfit loss (smoke test 1) is not reachable**, for a reason that is a property
   of the loss and not a bug. The check instead requires a large drop and that the exchange
   carries partner information. Details in the results file.
4. **Samples are only partly valid.** A quarter-trained single-ion backbone gives about 600-700
   valid salts per 1,000 draws. The cause was found (pairs of atoms could not tell their graph
   distance) and one fix is in (`--walk-steps`).

## What was built

All of it from scratch; nothing from the old `model_primitive` was reused.

```
src/optimil2/model/
  config.py                      Config (one dataclass for model, flow and training), checkpoints, CLI flags
  data.py                        batches of ions and salts, loaders, size prior, decoding samples to SMILES
  flow.py                        the model class, masking, loss, sampler, generate / complete
  modules/backbone.py            dense pair-biased graph transformer; no positional input, no clock
  modules/ion_heads.py           per-sign adapters and the gated exchange: none | vector | four | atoms
  modules/property_predictor.py  melting-point scorer (separate model; ensemble on fingerprints)
  train/__init__.py              the one training loop, validation, loss by time, partner information
  train/pre_lone_ions.py         phase 1: backbone on single PubChem ions
  train/pre_pairs.py             phase 2: ion heads on PubChem salts
  train/il_finetune.py           phase 3: the real ILs
  train/predictor.py             the scorer's training
scripts/model/
  smoke_test.py                  the nine checks
  train/{pre_lone_ions,pre_pairs,il_finetune,predictor}.py
  evaluate.py                    losses, partner information and generation counts of a checkpoint
  sample.py                      salts as SMILES, optionally for a given cation or anion
src/optimil2/evaluation.py       + score_salts: counts per 1,000 draws
```

`config.py` and `data.py` are the two extra files beside `flow.py`.

Removed: `src/optimil2/model_primitive/` (8 files) and `scripts/model/smoke_test_string.py`.
Left in place because they are data pipeline, not model: `src/optimil2/data/string_dataset.py`,
`graph_dataset.py`, `molstring.py`, `build/il_strings.py`, `scripts/data/build_strings.py`.
Nothing in the new model reads them; they can go if the string route is abandoned.

Things in the code that the brief did not ask for, each off by default and each an ablation:
`walk_steps`, `tree_feature`, `pair_pooling` (inputs and a route that let the network see how
the revealed bonds connect atoms), `ema` (weight averaging), most-certain-first reveal and
temperature in the sampler.

## Smoke test, item by item

`python scripts/model/smoke_test.py --device cuda`, full data, 2026-12-08: **all nine pass**.

| # | Check | Measured |
|---|---|---|
| 1 | Overfit 32 salts, each exchange width | loss 2.13 -> 0.40 (`vector`, `four`, `atoms`), 0.50 (`none`) in 1,200 steps; a shuffled partner costs 5.0-5.8 nats per ion, and 0.0 with `none` |
| 2 | Equivariance | largest gap 2.6e-6 (atoms), 2.9e-7 (bonds); bond logits symmetric |
| 3 | Fresh heads are a no-op | 0.0 for all four widths |
| 4 | Padding | largest loss difference 9.5e-7 |
| 5 | Bookkeeping | monatomic anions have bond term 0; hidden and absent partner differ |
| 6 | Reveal arithmetic | 0.1667 for 0.40 -> 0.50; 64 steps match 1 step to 0.003 |
| 7 | Round trip | 2,989 ILs, 1,567 ions |
| 8 | Charge constraint | 1,316 real ions reproduced; 100% right charge constrained, 9.4% unconstrained in one step |
| 9 | Sampler | runs in every mode; every draw is a readable ion or a recorded failure |
| 10 | Old primitive | void: removed |

The CPU run of all nine with the final code is still to do (the other session has been running
an older copy of the test on the CPU for over an hour).

## Launching training, in order

Inside the container (`apptainer exec --nv --bind "$PWD:/workspace" --pwd /workspace
--env PYTHONPATH=/workspace/src optimil2.sif ...`), after `scripts/run/build_data.py`:

```bash
python scripts/model/smoke_test.py --device cuda

# 1. backbone on single PubChem ions (about 90 minutes alone on this GPU)
python scripts/model/train/pre_lone_ions.py --lr 1e-3 --steps 60000 --eval-every 2000 --walk-steps 12

# 2. ion heads on PubChem salts, backbone frozen
python scripts/model/train/pre_pairs.py --start pre_lone_ions --exchange vector

# 3. the real ionic liquids
python scripts/model/train/il_finetune.py --start pre_pairs

# 4. melting-point scorer (independent of 1-3)
python scripts/model/train/predictor.py

# scores and samples
python scripts/model/evaluate.py --name il_finetune --draws 1000
python scripts/model/sample.py --name il_finetune --count 100 --cation "CCCC[n+]1ccn(C)c1" --predictor predictor
```

Checkpoints go to `data/model/<name>/` (`config.json`, `model.pt`, `log.jsonl`, `eval*.json`).
Every `Config` field is a flag on every training script.

## Open questions

- Which backbone inputs to make the default (`walk_steps`, `tree_feature`, `pair_pooling`):
  decided by the phase-1 table in the results file once the runs finish.
- Validity of three successive checkpoints of one run was 402, 180 and 586 per 1,000 while the
  validation loss barely moved. Whether weight averaging (`--ema 0.999`) removes this is untested.
- The brief's learning rate for phase 1 (1e-4) was clearly too low on a 6,000-step test; 1e-3
  is used. The rates of phases 2 and 3 (3e-5, 1e-5) are still the brief's and unswept.
- Masked against marginal noise: not started.
