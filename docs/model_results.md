# Two-ion model: measured results

Results of the model in `src/optimil2/model/`, written as they arrive. Every number here was
**measured** on this machine (one RTX PRO 4500, 32 GB) unless a line says otherwise. Counts of
generated molecules are per 1,000 draws. One draw is one salt: a cation and an anion.

Last updated: 2026-12-09 04:20 UTC. Running now: ablations of the ion heads, a 150,000-step
backbone, and the partner-recovery test on the larger model.

## Where things stand

| Question | Answer so far |
|---|---|
| Does the code work end to end? | Yes. All nine smoke checks pass on the CPU and on the GPU with the full data. All three training phases, the melting-point scorer, `evaluate.py` and `sample.py` have run. |
| Does the loss go down? | Yes, in every phase (tables below). |
| Does the exchange carry partner information? | Yes. On held-out ILs a shuffled partner costs 0.27-0.34 nats per cation and 0.53-0.62 per anion against the true one (three seeds), and exactly 0 with `none`. Given a held-out cation, the sampler produces its true anion in 17.4% of draws with `vector` and 13.8% with `none`. One vector in the last one or two layers is enough; four vectors, atom-level attention, attention pooling or an exchange in every layer are no better or worse. The effect on the loss is small (0.003) and repeats in every seed. |
| Are the samples valid molecules? | Without rules in the sampler: 863 valid salts per 1,000 draws for the best single-ion backbone (256 steps) and 682-726 after training on the real ILs (64 steps). With three sampler rules (charge, connection, valence): 96-98%, and every cation. Generated salts look like ionic liquids. |
| Does pretraining help? | Yes: validation loss on held-out ILs 0.5467 against 0.5636 for an IL-only model, and 583-605 valid salts per 1,000 against 479. |
| Is the brief's recipe right? | Not the learning rates. Phase 1 wants 1e-3 (brief: 1e-4) and phase 3 wants 3e-4 with the backbone training (brief: 1e-5, frozen). Both are the defaults now. |
| What limits it? | The network could not tell how the revealed bonds connect two atoms. Two inputs that say so (walk features, tree feature; on by default now) raise valid salts from 709 to 815 per 1,000. With them in place depth pays too: 8 layers and pair pooling reach 863, and carry through to the IL model (682 against 583 valid salts, 0.009 lower loss). A clock input does nothing. |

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

**Final code, full data, CPU (2026-12-09 02:27 UTC): all nine pass in 4 minutes.** Check 1 at
its default 1,200 steps: loss 2.04 -> 0.39-0.40 (`vector`, `four`, `atoms`) and 0.50 (`none`); a
shuffled partner costs 5.5-6.1 nats per ion and exactly 0 with `none`. Check 9 also runs the
three sampler rules and requires what each one promises: no charge failure under the charge
rule, no ion in pieces under the connection rule, no atom over its valence under the valence
rule alone or with the other two. The sampler part was run again on the GPU after the last
change to the connection rule (03:00 UTC) and passes.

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

Runs with the same seed and data. The first seven differ from `lone_base` in one setting each;
the last three combine the settings that helped. Each has about 0.65 million parameters (8
layers: 1.2-1.3 million) and took 82-105 minutes with three to six sharing the GPU. The
"Setting" column is relative to `lone_base`, which is the model without walk and tree
features (`--walk-steps 0 --no-tree-feature` now that both are on by default).

Validation loss is on held-out PubChem ions. "IL ions" is the same loss on the ions of the
real training ILs, which this phase never trains on. The generation columns are per 1,000
draws with sizes drawn from the training ILs; a salt is valid when both of its ions are.

| Run | Setting | Val loss | IL ions | Bond error at 0.9 / 0.97 revealed | Valid salts, 64 steps | Valid salts, 256 steps |
|---|---|---|---|---|---|---|
| `lone_base` | default | 0.6198 | 0.7048 | 0.132 / 0.082 | 646 | 709 |
| `lone_clock` | `--clock-inputs` | 0.6199 | 0.7044 | 0.133 / 0.079 | 656 | 715 |
| `lone_walk` | `--walk-steps 12` | 0.6186 | 0.7044 | 0.121 / 0.062 | 697 | 779 |
| `lone_tree` | `--tree-feature` | 0.6198 | 0.7056 | 0.123 / 0.065 | 701 | 815 |
| `lone_walk_tree` | both (the default now) | 0.6181 | 0.7084 | 0.119 / 0.056 | 736 | 815 |
| `lone_8x8` | `--layers 8 --heads 8` | 0.6150 | 0.7021 | 0.121 / 0.076 | 675 | 754 |
| `lone_walk_pool` | walk + `--pair-pooling` | 0.6178 | 0.7027 | 0.122 / 0.059 | 725 | 808 |
| `lone_wt_pool` | walk + tree + pair pooling | 0.6176 | 0.7049 | 0.114 / 0.057 | 745 | 836 |
| `lone_wt_8x8` | walk + tree, 8 layers, 8 heads | 0.6144 | 0.7013 | 0.109 / **0.051** | 746 | 861 |
| `lone_wt_pool_8x8` | walk + tree + pair pooling, 8 layers, 8 heads | **0.6138** | **0.7006** | **0.104** / 0.053 | **771** | **863** |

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
| `lone_8x8` | 115 | 25 | 6 | 82 | 18 | 16 |
| `lone_walk_pool` | 58 | 23 | 6 | 50 | 29 | 35 |
| `lone_wt_pool` | 37 | 28 | 5 | 46 | 24 | 28 |
| `lone_wt_8x8` | 31 | 30 | 4 | 35 | 29 | 16 |
| `lone_wt_pool_8x8` | 44 | 20 | 3 | 32 | 14 | 27 |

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
- **Both together: +90 at 64 steps, +106 at 256.** Both are on by default since, and this is
  the backbone the first round of later phases starts from.
- **Twice the depth and heads (no extra inputs): +29 at 64 steps, +45 at 256**, for twice the
  parameters and 60% more time. It has the lowest loss of all (0.6150) and still leaves 115
  cations per 1,000 in pieces: capacity does not replace the missing input.
- **Pair pooling on top of walk features: +28 and +29**, about what the tree feature adds to
  walk features. It halves the cations in pieces (88 to 58) by a different route.
- More sampler steps help every variant: mostly by removing valence failures.
- **Depth pays once the inputs are there.** On top of walk + tree, 8 layers and 8 heads add
  +10 at 64 steps (noise) and +46 at 256, and cut the late bond error again (0.119 / 0.056 to
  0.109 / 0.051). Cations in pieces fall from 53 to 31 per 1,000; depth alone had left 115.
- **Pair pooling on top of walk + tree: +9 and +21**, at the edge of the noise.
- **Everything together (`lone_wt_pool_8x8`, 1.29 million parameters) is the best backbone**:
  771 and 863 valid salts, +35 and +48 over `lone_walk_tree`, with the lowest loss on PubChem
  ions (0.6138) and on IL ions (0.7006). The later phases were run again on it (Phase 3).

For the best backbone the remaining failures at 256 steps are about 4% of ions in pieces and
2% over valence.

At a quarter of the training (step 14,000) the default gave 522 valid salts at 64 steps and
walk features 610; at the end they give 646 and 697. Validity was still rising with training.

Repeating one evaluation of 500 draws: 600 and 620 for two seeds, 586 and 580 for batch sizes
512 and 32. So a difference of 40 between two rows of 500 draws is noise; for 1,000 draws the
standard error of a count near 700 is about 15.

**Observation, one run, not explained:** three successive best-validation checkpoints of
`lone_walk` (steps 4,000, about 12,000 and 14,000), sampled the same way with 500 draws, gave
402, 180 and 586 valid salts per 1,000 while their validation losses were 0.637, 0.630 and
0.629. Validity can swing between checkpoints that the loss cannot tell apart, at least while
the learning rate is high. `Config.ema` (a running average of the weights, off by default) was
added to test whether averaging removes this; it has not been tested yet.

## Phase 2: ion heads on PubChem salts

`pre_pairs.py`, backbone `lone_walk_tree` frozen, 10,000 steps, 40,000 PubChem salts, validation
salts held out by cation. About 100,000 parameters train (adapters and exchange).

| Exchange | Val loss | Cation loss | Anion loss |
|---|---|---|---|
| `none` (adapters only) | 0.5763 | 0.5019 | 0.6506 |
| `vector` | **0.5656** | 0.4998 | **0.6314** |
| `four` | 0.5669 | 0.4999 | 0.6339 |
| `atoms` | 0.5677 | 0.5001 | 0.6354 |

Before training the loss was 0.602-0.605 for all four. Letting the ions see each other is worth
0.011 on PubChem salts, nearly all of it on the anion side: knowing the cation helps predict the
anion, not the reverse. One vector carries all of it; four vectors or atom-level attention add
nothing.

The same phase on the best backbone, `lone_wt_pool_8x8` (134,000 parameters train):

| Exchange | Val loss | Cation loss | Anion loss |
|---|---|---|---|
| `none` | 0.5697 | 0.4975 | 0.6419 |
| `vector` | **0.5560** | 0.4958 | **0.6161** |

A better backbone makes the exchange worth more, not less: 0.014 against 0.011.

## Phase 3: the real ionic liquids

`il_finetune.py`, 6,000 steps, batch 128 salts plus 32 lone ions. Validation is on the 386
held-out ILs, whose cations no training salt contains. "Partner worth" is how many nats per ion
a shuffled partner costs against the true one (`partner_information`), cation / anion, with its
standard error. Generation: 1,000 draws, 64 sampler steps.

### The training recipe matters more than the exchange

All with `vector`, starting from `pairs_vector`:

| Run | Backbone | Peak lr (heads x10) | Val loss | Partner worth | Valid salts |
|---|---|---|---|---|---|
| `il_vector` (the brief's recipe) | frozen | 1e-5 | 0.5845 | 0.10 ± 0.08 / 0.04 ± 0.03 | 582 |
| `il_vector_fr_1e-4` | frozen | 1e-4 | 0.5625 | 0.28 ± 0.12 / 0.29 ± 0.07 | 558 |
| `il_vector_ft_1e-5` | trained | 1e-5 | 0.5757 | 0.11 ± 0.08 / 0.06 ± 0.03 | 586 |
| `il_vector_ft_1e-4` | trained | 1e-4 | 0.5500 | 0.31 ± 0.12 / 0.38 ± 0.09 | 605 |
| `il_vector_ft_3e-4` | trained | 3e-4 | **0.5467** | 0.34 ± 0.13 / 0.53 ± 0.15 | 583 |
| `il_nopairs` (phase 2 skipped) | frozen | 1e-5 | 0.5916 | 0.10 ± 0.08 / 0.00 ± 0.02 | 585 |
| `il_scratch` (no pretraining at all) | trained | 1e-3 | 0.5636 | 0.53 ± 0.19 / 0.31 ± 0.10 | 479 |

- **The brief's learning rate (1e-5) is too low.** At 1e-5 the loss was still falling at the
  end, frozen or not, and the model had learned almost nothing about pairing. Thirty times
  higher with the backbone training gives the best model, 0.5467.
- **Freezing the backbone costs 0.016** at the better rate (0.5625 against 0.5467).
- **Pretraining helps.** The best pretrained model beats the IL-only model by 0.017 in loss
  (0.5467 against 0.5636) and gives 583-605 valid salts per 1,000 against 479.
- **Phase 2 helps a little** under the brief's recipe: 0.5845 with it, 0.5916 without.
- At the low rate the true partner was worth *less* than a hidden one (-0.10 ± 0.04 nats): the
  exchange still spoke PubChem. At the higher rates the sign is right.

### Exchange width, with the better recipe

Backbone trained, peak lr 3e-4, each starting from its own phase-2 checkpoint:

| Exchange | Val loss | Cation loss | Anion loss | Partner worth | Valid salts |
|---|---|---|---|---|---|
| `none` | 0.5495 | 0.4841 | 0.6149 | 0 / 0 (exactly) | 640 |
| `vector` | **0.5467** | 0.4847 | **0.6086** | 0.34 ± 0.13 / 0.53 ± 0.15 | 583 |
| `four` | 0.5488 | 0.4844 | 0.6133 | 0.28 ± 0.11 / 0.52 ± 0.14 | 605 |
| `atoms` | 0.5523 | 0.4856 | 0.6190 | 0.20 ± 0.10 / 0.23 ± 0.06 | 593 |

And with the brief's recipe (frozen, 1e-5): `none` 0.5808, `vector` 0.5845, `four` 0.5838,
`atoms` 0.5818, partner worth 0.04-0.13.

- **The exchange carries real information about the partner**: 0.3 nats per cation and 0.5 per
  anion on salts whose cations the model never saw, three to four standard errors from zero,
  and exactly zero for `none` as it must be.
- **It moves the validation loss by 0.003** (0.5495 to 0.5467), all of it on the anion. That is
  small; three seeds (next table) say it is real.
- **Wider is not better.** One vector does as well as four; atom-level attention does worse,
  in loss and in partner worth. Real ILs pair a few common anions with many cations, so there
  is not much to say about a partner beyond a summary.
- Valid salts per 1,000 differ by up to 57 between widths with a noise of about 20 each;
  `none` being highest is real (next table).

### Three seeds of `none` and `vector`

Same recipe, `--seed 0|1|2`. The training log scores 2 fixed maskings of every held-out salt
and `evaluate.py` scores 4, so the two loss columns are not comparable with each other, only
down a column.

| Exchange | Seed | Val loss, best logged | Val loss, 4 maskings | Cation / anion loss, 4 maskings | Partner worth | Valid cations | Valid anions | Valid salts |
|---|---|---|---|---|---|---|---|---|
| `none` | 0 | 0.5495 | 0.5614 | 0.5028 / 0.6199 | 0 / 0 | 830 | 775 | 640 |
| `none` | 1 | 0.5491 | 0.5620 | 0.5024 / 0.6216 | 0 / 0 | 821 | 793 | 653 |
| `none` | 2 | 0.5486 | 0.5603 | 0.5026 / 0.6180 | 0 / 0 | 808 | 767 | 624 |
| `vector` | 0 | 0.5467 | 0.5575 | 0.5030 / 0.6120 | 0.34 ± 0.13 / 0.53 ± 0.15 | 802 | 724 | 583 |
| `vector` | 1 | 0.5467 | 0.5580 | 0.5050 / 0.6109 | 0.27 ± 0.11 / 0.53 ± 0.14 | 792 | 733 | 576 |
| `vector` | 2 | 0.5486 | 0.5593 | 0.5054 / 0.6132 | 0.34 ± 0.14 / 0.62 ± 0.16 | 793 | 731 | 586 |
| mean `none` | | 0.5491 | 0.5612 | 0.5026 / 0.6198 | | 820 | 778 | 639 |
| mean `vector` | | 0.5473 | 0.5583 | 0.5045 / 0.6120 | | 796 | 729 | 582 |

- **The loss gain is real and small.** With 4 maskings every `vector` seed (0.5575-0.5593) is
  below every `none` seed (0.5603-0.5620); the mean gap is 0.003. It is an anion gain of
  0.008 less a cation loss of 0.002.
- **The partner worth repeats**: 0.27-0.34 nats per cation and 0.53-0.62 per anion in all
  three seeds.
- **The exchange costs validity when the sampler has no rules**: 582 valid salts per 1,000
  against 639, in every seed (576-586 against 624-653). Most of it is anions (729 against
  778), and there it is valence: 121-148 anions over valence per 1,000 with `vector`, 86-108
  with `none`. With the sampler rules on the gap closes (Sampler settings).

### A running average of the weights (EMA) changes nothing here

`--ema 0.999`, otherwise the same recipe and seed 0:

| Run | Val loss, best logged | Val loss, 4 maskings | Valid salts |
|---|---|---|---|
| `il_vector_ft_3e-4` | 0.5467 | 0.5575 | 583 |
| `il_vector_ft_3e-4_ema` | 0.5457 | 0.5570 | 586 |
| `il_none_ft_3e-4` | 0.5495 | 0.5614 | 640 |
| `il_none_ft_3e-4_ema` | 0.5491 | 0.5612 | 648 |

The averaged weights are ahead early (0.5573 against 0.5660 at step 1,000 for `vector`) and
level at the end, where the cosine schedule has taken the learning rate to zero anyway. The
swings in validity between checkpoints seen in phase 1 were at a high learning rate; they are
not a problem for a finished run. EMA stays off by default.

### The same chain on the best backbone

Phases 2 and 3 again from `lone_wt_pool_8x8` (8 layers, 8 heads, pair pooling; 1.42 million
parameters with the heads), same recipe:

| Run | Val loss, best logged | Val loss, 4 maskings | Bond error at 0.9 / 0.97 revealed | Partner worth | Valid cations | Valid anions | Valid salts |
|---|---|---|---|---|---|---|---|
| `il_none_ft_3e-4` (4 layers) | 0.5495 | 0.5614 | 0.079 / 0.025 | 0 / 0 | 830 | 775 | 640 |
| `il_none_big` | 0.5394 | 0.5526 | 0.072 / 0.019 | 0 / 0 | 859 | 842 | **726** |
| `il_vector_ft_3e-4` (4 layers) | 0.5467 | 0.5575 | 0.081 / 0.031 | 0.34 ± 0.13 / 0.53 ± 0.15 | 802 | 724 | 583 |
| `il_vector_big` | **0.5372** | **0.5491** | 0.070 / 0.026 | 0.31 ± 0.11 / 0.45 ± 0.09 | 843 | 805 | 682 |

- **The better backbone carries through**: 0.009 lower loss on held-out ILs and 86-99 more
  valid salts per 1,000, without rules in the sampler.
- The picture between `none` and `vector` is the same as on the small backbone: `vector` has
  the lower loss (by 0.0035) and the lower validity (by 44).
- **The larger model overfits the 2,603 training salts sooner**: its best validation loss is
  at step 2,750-3,000 of 6,000 and the last is 0.001-0.005 worse (the best checkpoint is the
  one saved). Shorter and gentler schedules are in the next table.

### What the best IL model generates

`il_vector_ft_3e-4`, 1,000 draws at 256 steps: 837 valid cations, 766 valid anions, 639 valid
salts, 636 distinct. Of those: 13 are training salts, 38 are new pairings of two training
ions, 397 have one ion that is not in the training ILs, 188 have two. 6 of the 96 held-out
cations and 2 of the 386 held-out salts were generated without ever being seen. Examples:

```
CCCC[N+](CC)(CC)CCC . NCCCC(=O)[O-]
CCC[N+](C)(C)CCCO . N#C[N-]C#N
CCCCCCC[N+](C)(C)CCC . [NH-]S(=O)(=O)C(F)S(=O)(=O)S(F)(F)(F)(F)F
CCn1cc[n+](C)n1 . O=[N+]([O-])[O-]
C=CC[N+](C)(C)CC . CCO[PH](=O)[O-]
CCCCCCCCCCCC(CCCC)CCC[n+]1ccc(C)cc1 . CC1CC(C(=O)[O-])CC1C
```

These are recognisably ionic liquids: quaternary ammonium, imidazolium and pyridinium cations
with alkyl chains, and dicyanamide, nitrate, carboxylate and sulfonyl anions.

Validity is lower than the backbone's own (815 at 256 steps) because IL ions are harder for
this kind of model than PubChem ions: long alkyl chains of interchangeable CH2 groups must end
up as one path (cations in pieces: 123 per 1,000), and perfluorinated anions put four or five
neighbours on one carbon (anions over valence: 94 per 1,000; of 98 such anions, 38 had a
carbon with five single bonds).

## Sampler settings

On `il_vector_ft_3e-4`, 1,000 draws each, same seed and sizes.

| Setting | Valid cations | Valid anions | Valid salts | Note |
|---|---|---|---|---|
| 32 steps | 770 | 677 | 526 | |
| 64 steps (default) | 802 | 724 | 583 | second seed: 597 |
| 128 steps | 869 | 780 | 688 | |
| 256 steps | 837 | 766 | 639 | not better than 128 |
| temperature 0.9 | 795 | 733 | 588 | |
| temperature 0.8 | 813 | 729 | 601 | fewer valence failures, more ions in pieces |
| temperature 0.7 | 770 | 727 | 560 | cations in pieces 147 -> 202 |
| most certain first | 705 | 693 | 494 | worse: valence failures 38 -> 174 (cations) |
| charge constraint | 811 | 750 | 610 | charge failures 13 and 20 -> 0 |
| guidance 1.5 | 797 | 722 | 580 | |
| guidance 2 | 787 | 708 | 570 | |
| guidance 3 | 775 | 652 | 529 | |
| cation first, then anion | 818 | 729 | 596 | twice the network calls |
| anion first, then cation | 832 | 742 | 625 | twice the network calls |

- **Steps**: 32 is too few; 128 is the best trade. 256 was not better than 128 here (639
  against 688, about two standard errors), although it was for every single-ion backbone.
- **Temperature and most-certain-first do not help.** Sharper predictions lean towards "no
  bond", the majority class, and leave more ions in pieces.
- **Guidance does not help**: validity falls steadily, and neither the number of training
  salts reproduced (16, 15, 14, 10 for guidance 1, 1.5, 2, 3) nor the held-out salts found
  goes up.
- **The charge constraint does what it says** and costs nothing in validity.
- Finishing one ion before starting the other is no worse and possibly a little better.

A bent clock (later steps reveal fewer labels) was also tried, on an early single-ion
checkpoint, 500 draws: 600 valid salts with the uniform clock, 588, 546 and 514 with exponents
2, 3 and 5. It was removed from the code.

### Three sampler rules: charge, connection, valence

Every invalid draw is one of three things: an ion in several pieces, an atom with more bonds
than it can carry, or the wrong total charge. Each has a rule in the sampler. The rules are not
learned and all three are off by default, so that the numbers above stay the measure of the
network itself.

- **Charge** (`--constrain`): an atom may only take a class that leaves the ion's charge
  reachable by the atoms still hidden.
- **Connection** (`--connect`, `flow.keep_whole`): when the "no bond" draws of a step leave an
  ion unable to end up in one piece, the draws between the pieces are taken back and made
  again in a later step, when the network is told they are the last possible links. Only on
  an ion's last step is a bond forced, at the pair the network rates most likely.
- **Valence** (`--valence`, `flow.keep_valence`): no bond order that an atom has no room for,
  and no atom class that the atom's bonds already exceed. The limits are asked of RDKit, which
  is also the judge of validity. Bonds drawn in the same step that together overfill an atom
  are taken back and drawn again later.

`il_vector_ft_3e-4`, 1,000 draws, 64 steps unless stated:

| Sampler | Valid cations | Valid anions | Valid salts | Remaining failures per 1,000 (cation / anion) |
|---|---|---|---|---|
| no rules | 802 | 724 | 583 | pieces 147 / 108, valence 38 / 148, charge 13 / 20 |
| `--connect` | 932 | 789 | 731 | valence 51 / 189, charge 17 / 22 |
| `--valence` | 850 | 749 | 642 | pieces 135 / 230, charge 15 / 21 |
| `--connect --constrain` | 941 | 830 | 783 | valence 59 / 170 |
| `--connect --valence` | 982 | 945 | 927 | pieces 1 / 24, charge 17 / 31 |
| all three | 1000 | 967 | **967** | pieces 0 / 33 |
| all three, 32 steps | 1000 | 978 | 978 | pieces 0 / 22 |
| all three, 128 steps | 999 | 980 | 979 | pieces 1 / 20 |
| all three, 256 steps | 1000 | 979 | 979 | pieces 0 / 21 |

All three rules on other checkpoints, 64 steps:

| Checkpoint | Valid salts without rules | Valid salts with all three |
|---|---|---|
| `il_vector_ft_3e-4`, seeds 0 / 1 / 2 | 583 / 576 / 586 | 967 / 978 / 970 |
| `il_none_ft_3e-4`, seeds 0 / 1 / 2 | 640 / 653 / 624 | 965 / 978 / 962 |
| `lone_walk_tree` (single-ion backbone) | 736 | 1000 |
| `lone_wt_pool_8x8` (single-ion backbone) | 771 | 999 |

- **With all three rules 96-98% of draws are valid salts**, against 58-65% without, and every
  cation is valid. One rule alone does little, because fixing one failure exposes another:
  with `--valence` alone the anions that were over valence come out in pieces instead.
- **The gap between `none` and `vector` closes** (mean 968 against 972). The exchange cost
  validity only through failures the rules remove.
- **With the rules the number of steps stops mattering**: 32 steps give 978. That halves the
  cost of sampling.
- **What is left is anions in pieces, 2-3%, and only in the models trained on ILs** (the
  single-ion backbones reach 999-1000). They are perfluorinated anions: the network builds a
  complete, saturated anion out of fewer atoms than it was asked for and the remaining
  fluorines have nothing left to bond to (`F.O=C([O-])C(F)(F)F`,
  `FC(F)(F)F.O=S1(=O)[N-]S(=O)(=O)C1(F)F`). The connection rule counts free valences (joining
  k pieces takes 2 (k - 1) of them) and takes back steps that use up the last ones; that
  halved this failure (44 to 21.5 per 1,000 anions on 2,000 draws) and did not end it. A
  hidden atom is counted as able to carry anything until it is revealed, which is where the
  count is too generous.
- **Valid is not the same as good.** The rules turn broken draws into molecules, and those are
  more often unfamiliar ones. Of the distinct valid salts, 31% have two ions that are not in
  the training ILs without rules and 42% with them, and the distinct anions that no training
  IL has go from 247 to 415 per 1,000 draws. Training salts reproduced go from 16 to 28 per
  1,000 draws, about in step with the valid count (583 to 967).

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

Walk and tree features and the measured learning rates of phases 1 and 3 are the defaults now.
Runs named `*_ft_3e-4` were made with `--no-freeze-backbone --lr 3e-4` before those became the
defaults of phase 3.

```bash
python scripts/model/smoke_test.py --device cuda

# the default backbone (4 layers, 0.65 million parameters): most tables above
python scripts/model/train/pre_lone_ions.py --name lone_walk_tree
python scripts/model/train/pre_pairs.py --start lone_walk_tree --name pairs_vector --exchange vector
python scripts/model/train/il_finetune.py --start pairs_vector --name il_vector_ft_3e-4

# the best backbone measured (8 layers, 8 heads, pair pooling, 1.3 million parameters)
python scripts/model/train/pre_lone_ions.py --name lone_wt_pool_8x8 --pair-pooling --layers 8 --heads 8
python scripts/model/train/pre_pairs.py --start lone_wt_pool_8x8 --name pairs_vector_big --exchange vector
python scripts/model/train/il_finetune.py --start pairs_vector_big --name il_vector_big

python scripts/model/evaluate.py --name il_vector_big --draws 1000
python scripts/model/evaluate.py --name il_vector_big --draws 1000 --tag rules --constrain --connect --valence
python scripts/model/train/predictor.py
```

The ablation rows change one flag each: `--walk-steps 0`, `--no-tree-feature`, `--clock-inputs`,
`--pair-pooling`, `--layers 8 --heads 8` in phase 1; `--exchange none|vector|four|atoms` in
phase 2; `--lr`, `--freeze-backbone`, `--scratch`, `--seed`, `--ema` in phase 3; `--steps`,
`--temperature`, `--reveal certain`, `--guidance`, `--order`, `--constrain`, `--connect`,
`--valence` in `evaluate.py`. Every run writes `data/model/<name>/log.jsonl` and `eval*.json`, which is where
the numbers in this file come from.
