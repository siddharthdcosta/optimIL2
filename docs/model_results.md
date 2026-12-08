# Two-ion model: measured results

Results of the model in `src/optimil2/model/`, written as they arrive. Every number here was
**measured** on this machine (one RTX PRO 4500, 32 GB) unless a line says otherwise. Counts of
generated molecules are per 1,000 draws. One draw is one salt: a cation and an anion.

Last updated: 2026-12-08 23:10 UTC. Five of seven backbone variants are finished; the exchange
ladder (phases 2 and 3) is training. Rows marked *running* are not final.

## Where things stand

| Question | Answer so far |
|---|---|
| Does the code work end to end? | Yes. Checks 2-8 of the smoke test pass on the full data; the overfit and sampler checks pass with the caveats below. All three training phases, the melting-point scorer, `evaluate.py` and `sample.py` have run. |
| Does the loss go down? | Yes, in every phase run so far (tables below). |
| Does the exchange carry partner information? | Yes on 32 memorised salts: a shuffled partner costs 4.0-4.7 nats per ion for `vector`, `four` and `atoms`, 0 for `none`. Not yet measured on the full data. |
| Are the samples valid molecules? | Mostly. The best single-ion backbone gives 736 valid salts per 1,000 draws at 64 sampler steps and 815 at 256 (both ions valid; about 90% of single ions). The failures are ions left in several pieces and atoms over their valence. |
| What limits it? | The network could not tell how the revealed bonds connect two atoms. Two inputs that say so (`--walk-steps 12`, `--tree-feature`) raise valid salts from 709 to 815 per 1,000. A clock input does nothing. |

## Data used

| Set | Size | Source |
|---|---|---|
| Real ILs, training | 2,603 salts; 1,043 distinct cations, 273 distinct anions | `data/build/IL/graphs` |
| Real ILs, held out | 386 salts; 96 cations that no training salt has, 35 anions that no training salt has | same |
| PubChem single ions, training | 1,183,690 (714,513 cations, 469,177 anions) | `data/build/pubchem/broad` |
| PubChem single ions, held out | 11,956 | same |
| PubChem salts | 193,919 pairs; phase 2 uses a stratified subset of 40,000 | `data/process/pubchem/broad/pairs.csv.gz` |
| ILs with a measured melting point | 865 pairs in the catalogue, 860 usable | `data/process/IL/pairs.csv` |

Largest ion: 56 heavy atoms (ILs), 41 (PubChem). Atom classes: 20 in the ILs, 34 in PubChem, with
the IL classes at the same indices in both.

## Smoke tests

`python scripts/model/smoke_test.py`. Items are numbered as in `MODEL.plan.md`.

| # | Check | Result |
|---|---|---|
| 1 | Overfit 32 salts, per exchange width | Loss 2.06 -> 0.42-0.47 in 3,000 steps for all four widths. A shuffled partner costs 4.0-4.7 nats per ion (`vector`, `four`, `atoms`) and exactly 0 (`none`). **The loss does not go to "near zero", and cannot**: see the next section. |
| 2 | Equivariance | Atom logits move by at most 2.4e-7 and bond logits by 1.5e-7 under a random permutation of each ion's slots; bond logits are exactly symmetric. All variants, including walk features. |
| 3 | Fresh ion heads are a no-op | Largest logit difference from the backbone alone: 0.0 for all four widths. |
| 4 | Padding | An ion's loss in a mixed-size batch differs from its loss alone by at most 9.5e-7. |
| 5 | Bookkeeping | 8 monatomic anions have bond term exactly 0; a hidden partner and an absent one give different logits (gap 0.51); losses are reported per sign. |
| 6 | Reveal arithmetic | Reveal probability from 0.40 to 0.50 is 0.1667 (= 0.1 / 0.6); 64 small steps give the same label frequencies as one step, to 0.003. |
| 7 | Round trip | All 2,989 ILs and their 1,567 distinct ions encode and decode to the same SMILES. |
| 8 | Charge constraint | 1,316 real ions are reproduced under the constraint; constrained samples have the right total charge 100% of the time in 1 step and in 16 steps, against 9.4% unconstrained in 1 step. |
| 9 | Sampler runs end to end | Every draw is either a readable ion or a recorded failure, at 32, 64 and 128 steps, with guidance, with the constraint, most-certain-first and at temperature 0.7. Validity of the memorising model is low: next section. |
| 10 | Old primitive still runs | Void: the primitive was removed, as the build instructions say. |

Checks 2-8 above ran on the GPU with the full data (2026-12-08 21:13 UTC). Check 1 ran on the
GPU with the two-dataset NIST preview, before the full download had finished.

## What the model can memorise, and what it cannot

The brief asks for "near-zero" loss on 32 salts. The masked loss has a floor well above zero for
any network that treats an ion's atoms as unnamed, and the floor is not a defect:

- With every label hidden there is nothing to tell slot 3 from slot 7, so the network must
  predict the same distribution at every slot. Which slot gets which atom is decided by the
  sampler's dice, not by the network. The loss at early times is therefore the entropy of the
  composition, however long the training.
- Only once enough labels are revealed to break the symmetry can the rest be predicted.

Measured on 32 salts of the NIST preview, 3,000 steps unless stated:

| Variant | Validation loss on the same 32 salts |
|---|---|
| default (4 layers, 4 heads, width 128) | 0.416 |
| 12,000 steps | 0.400 |
| 8 layers, 8 heads | 0.409 |
| clock input | 0.414 |
| tree feature | 0.416 |

Four times the training, twice the depth and a clock all move the loss by less than 0.02. The
second finding is the one that mattered: **the memorising model could not reproduce its own 32
salts.** Sampling it gave 143-168 valid salts per 1,000 and at most 3% that were one of the 32.
About half of all cations came out in several pieces. More sampler steps barely helped (tree
feature plus 12,000 steps: 289 valid at 64 steps, 346 at 256), so the sampler's step size was
not the cause.

One salt alone, trained with 128 different maskings per step, shows where the error sits.
Cross-entropy per hidden bond label, by share of labels revealed:

| Share revealed | default | tree feature | walk features (12) |
|---|---|---|---|
| 0.75 | 0.121 | 0.045 | 0.053 |
| 0.90 | 0.045 | 0.0075 | 0.0089 |

With 90% of one memorised molecule on the table the default network was still unsure about the
rest. Atoms have no names, and a pair of atoms read only its own bond state and the two atom
vectors, so two carbons with the same neighbours were interchangeable and the pair could not
tell whether a bond between them would close a three-ring, a six-ring, or join two fragments.
Two inputs fix this, both computed from the revealed bonds at every call and both equivariant:

- **walk features** (`--walk-steps K`): for every pair, the weight of walks of 1..K revealed
  bonds between the two atoms and whether any path joins them; for every atom, the weight of
  walks that return to it (ring membership).
- **tree feature** (`--tree-feature`): for every hidden pair, the chance that a random spanning
  tree of the still-possible graph uses it. It is 1 for the last possible link between two
  fragments.

Both cut the late-time error by a factor of five to six on one molecule. Phase 1 measures them
on real data.

## Phase 1: backbone on single PubChem ions

### Learning rate (NIST preview build, 6,000 steps)

| Peak learning rate | Validation loss |
|---|---|
| 1e-4 | 0.6558 |
| 3e-4 | 0.6440 |
| 1e-3 | 0.6365 |

All later phase-1 runs use 1e-3, cosine decay, 500 warmup steps, batch 256, equal numbers of
cations and anions per pass.

### Backbone variants (full data, 60,000 steps each)

Runs with the same seed and data, differing in one setting each. Each has about 0.65 million
parameters (8 layers: 1.3 million) and took 85-100 minutes with six sharing the GPU.

Validation loss is on held-out PubChem ions. "IL ions" is the same loss on the ions of the
real training ILs, which this phase never trains on. The generation columns are per 1,000
draws with sizes drawn from the training ILs; a salt is valid when both of its ions are.

| Run | Setting | Val loss | IL ions | Bond error at 0.9 / 0.97 revealed | Valid salts, 64 steps | Valid salts, 256 steps |
|---|---|---|---|---|---|---|
| `lone_base` | default | 0.6198 | 0.7048 | 0.132 / 0.082 | 646 | 709 |
| `lone_clock` | `--clock-inputs` | 0.6199 | 0.7044 | 0.133 / 0.079 | 656 | 715 |
| `lone_walk` | `--walk-steps 12` | 0.6186 | 0.7044 | 0.121 / 0.062 | 697 | 779 |
| `lone_tree` | `--tree-feature` | 0.6198 | 0.7056 | 0.123 / 0.065 | 701 | 815 |
| `lone_walk_tree` | both | **0.6181** | 0.7084 | **0.119 / 0.056** | **736** | **815** |
| `lone_8x8` | `--layers 8 --heads 8` | *running* | | | | |
| `lone_walk_pool` | walk + `--pair-pooling` | *running* | | | | |

"Bond error" is the cross-entropy in nats per hidden bond label of the held-out IL cations
when that share of all labels is revealed.

Why the invalid ions were invalid, per 1,000 draws at 256 steps:

| Run | Cations in pieces | Cations over valence | Cations wrong charge | Anions in pieces | Anions over valence | Anions wrong charge |
|---|---|---|---|---|---|---|
| `lone_base` | 142 | 34 | 3 | 93 | 24 | 16 |
| `lone_clock` | 137 | 24 | 4 | 90 | 28 | 23 |
| `lone_walk` | 88 | 20 | 7 | 72 | 24 | 17 |
| `lone_tree` | 51 | 34 | 5 | 44 | 40 | 21 |
| `lone_walk_tree` | 53 | 41 | 2 | 42 | 34 | 23 |

What this says:

- **The loss averaged over times cannot rank these variants** (0.6181 to 0.6199). It is
  dominated by early times where nothing can be predicted. The error when little is left
  hidden, and what gets generated, do rank them.
- **The clock does nothing**: 656 against 646 valid salts at 64 steps and 715 against 709 at
  256 are inside the noise of about 20, and the losses are equal. The design choice to leave
  it out holds.
- **Walk features: +51 valid salts at 64 steps, +70 at 256.** The late bond error falls by a
  quarter (0.082 to 0.062).
- **Tree feature: +55 at 64 steps, +106 at 256.** It removes two thirds of the ions that came
  out in pieces (142 to 51 per 1,000 cations), which is what it was designed for.
- **Both together: +90 at 64 steps, +106 at 256**, and the lowest late bond error. This is the
  backbone the later phases start from.
- More sampler steps help every variant: mostly by removing valence failures.

The remaining failures at 256 steps are about 5% of ions in pieces and 4% over valence.

At a quarter of the training (step 14,000) the default gave 522 valid salts at 64 steps and
walk features 610; at the end they give 646 and 697. Validity was still rising with training.

Repeating one evaluation of 500 draws: 600 and 620 for two seeds, 586 and 580 for batch sizes
512 and 32. So a difference of 40 between two rows of 500 draws is noise; for 1,000 draws the
standard error of a count near 700 is about 15.

## Sampler settings

Measured on the walk-features checkpoint of step 14,000, 500 draws, 64 steps.

| Setting | Valid salts | Note |
|---|---|---|
| default (random reveal, temperature 1) | 600 | |
| last steps reveal fewer labels each, share revealed = 1 - (1 - k/K)^2 | 588 | no gain |
| same, exponent 3 | 546 | worse: the first steps reveal too much at once |
| same, exponent 5 | 514 | worse; valence failures up from 86 to 138 |

The bent clock was removed from the code again. The independence of labels revealed in the same
step hurts early as much as late.

Most-certain-first reveal and temperature below 1 were tried only on moving checkpoints so far
and are not reported; they are rerun on the finished backbones.

**Observation, one run, not yet explained:** three successive best-validation checkpoints of
`lone_walk` (steps 4,000, about 12,000 and 14,000), sampled the same way, gave 402, 180 and
586 valid salts per 1,000, while their validation losses were 0.6369, 0.630 and 0.6287.
Validity can swing between checkpoints that the loss cannot tell apart, at least while the
learning rate is high. `Config.ema` (a running average of the weights, off by default) was
added to test whether averaging removes this.

## Melting-point scorer

`python scripts/model/train/predictor.py`: an ensemble of 8 small networks on Morgan counts and
10 RDKit descriptors of each ion, bootstrap resamples, 300 epochs.

| | Salts | MAE (K) | RMSE (K) | R² |
|---|---|---|---|---|
| Training | 754 | 10.7 | 16.3 | 0.91 |
| Held out (cations no training salt has) | 106 | 22.5 | 31.9 | 0.43 |
| Held out, predicting the training median | 106 | 35.8 | 44.6 | -0.12 |

Single members score 25.4-28.7 K on the held-out salts; the ensemble mean is better than any of
them. The ensemble's spread correlates with its absolute error at 0.22, so the spread is a weak
guide to which predictions to trust.

## How to reproduce

```bash
python scripts/model/smoke_test.py
python scripts/model/train/pre_lone_ions.py --name lone_walk --lr 1e-3 --steps 60000 --eval-every 2000 --walk-steps 12
python scripts/model/evaluate.py --name lone_walk --draws 1000 --steps 256
python scripts/model/train/predictor.py
```
