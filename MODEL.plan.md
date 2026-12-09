# MODEL.plan.md

Written 2026-12-08 for an autonomous agent working overnight. The human starts
training in the morning. Deadline: Dec 10, 11:59 pm Pacific (CS224W project).

**This file is the current plan.** Where it differs from
`docs/context_dump.md`, the research plan or the defaults in the code, this
file wins. The next section says how it got here and where the code does not
match it yet.

## How this plan changed

1. **First brief (Dec 8, early morning).** 4 layers at widths 128/32; the
   backbone frozen after lone-ion pretraining; a learning rate of 1e-5 on the
   real ILs; 50–100k PubChem ions per sign; the backbone wrapping the old
   `model_primitive` layer.
2. **The build (Dec 8, afternoon and evening).** An agent built the model on
   the branch `feature/model-initial` from the first brief and the human's
   note at the bottom of this file. It never saw the revisions in item 3.
   The branch was merged into `main` that night. What exists and what was
   measured is in `MORNING_HANDOFF.md` and `docs/model_results.md`.
3. **Revisions by the human (Dec 8, evening), made before the build's results
   were read.** A larger model (10 layers at 256/128, adapters 256→64→256);
   the backbone trains through both pretraining phases and is frozen only for
   IL fine-tuning; pretraining on most of the PubChem pool; the backbone
   written from scratch and the old primitive deleted.

The sections "This session", "Data reality check" and "Smoke tests" describe
the first build, which is done. They are kept as the record.

**Where the code on `main` does not match this plan yet.** Parameter counts
were measured by constructing the model; the flags have not been run.

| | This plan | Code as built | Flag that runs the plan |
|---|---|---|---|
| Backbone | 10 layers, 8 heads, 256/128: 7,127,671 params | default 4 layers, 4 heads, 128/32: 637,815; best run 8 layers, 8 heads, pair pooling: 1,287,847 | phase 1: `--layers 10 --heads 8 --width 256 --pair-width 128` |
| Heads | adapter width 64: 925,956 params for both signs | adapter width 16: 100,484 | phase 2: `--adapter-width 64` |
| PubChem pairs (phase 2) | backbone trains | backbone frozen | `--no-freeze-backbone` |
| Real ILs (phase 3) | backbone frozen, only the heads train | backbone trains at 3e-4 | `--freeze-backbone` |
| Lone-ion data (phase 1) | most of the pool | all of it already: 1,183,690 ions | none |

**What the build measured that bears on this plan** (all from
`docs/model_results.md`, on the 4-layer model unless stated):

- **Freezing the backbone on the real ILs scored worse**: held-out loss
  0.5625 frozen against 0.5467 with the backbone training. This plan keeps the
  freeze, which is untested at the planned size. Run it both ways before
  relying on it.
- **Learning rates.** The first brief's rates were estimates and too low:
  1e-3 beat 1e-4 in phase 1, and 1e-5 left phase 3 under-trained. Use the
  code's measured defaults, not the rates in "Training phases" below.
- **Less IL data than the numbers below.** The production build has 2,603
  training salts (1,043 cations, 273 anions), 386 held out, and 860 usable
  melting points. The 6,851 / 6,107 / 744 counts and the 23 atom classes
  further down are from the pilot build.
- **Overfitting.** The 1.29M model overfits the 2,603 salts within about
  3,000 steps of phase 3 when its backbone trains. Expect a 7M backbone to do
  so sooner (not measured).
- **Additions that are not in this plan**, on by default in the code: two
  inputs that tell a pair of atoms how the revealed bonds connect them
  (709 → 815 valid salts per 1,000 draws). Off by default: three sampler
  rules for charge, connection and valence.
- **Not started:** the masked-against-marginal noise comparison.

## This session

- Agent works on branch `feature/model-initial` (create from `main`).
- Commit at high granularity: one commit per function.
- Build the barebones model first: one shared backbone with
  anion/cation-specific heads. The backbone trains through both pretraining
  phases and is frozen only for IL fine-tuning.
- Main model structure to land first:

```
model/
	modules/
		backbone
		ion_heads
		property_predictor
	train/
		pre_lone_ions
		pre_pairs
		il_finetune
		predictor
	flow.py
```

## Design brief: the barebones model

**Representation.** Each salt is two blocks: a cation block (+1) and an anion
block (−1). Atom label = one joint class of (element, formal charge,
bracket-H info) — the existing 23-class vocabulary. Bonds live only inside a
block: one label per unordered atom pair, classes {NO_BOND, SINGLE, DOUBLE,
TRIPLE} under the repo's Kekulé convention, stored symmetric. There are no
cross-ion covalent labels, ever. Atom counts (n_cat, n_an) are drawn per salt
upfront from a smoothed training histogram; identical size lists across
comparison arms; median salt is 14 + 10 heavy atoms. Blocks are padded to
per-sign widths (train max + buffer) so batches stack; **PAD is a batching
device only** — excluded from attention, losses and counts, never predicted
(the drawn size replaces the current model's predict-EMPTY size mechanism).

**Noise: masked flow, independent per-ion levels.** A hidden label shows as
MASK; MASK, NO_BOND and PAD are three different things. Training draws an
**independent noise level per ion**, t_cat and t_an ~ Uniform(0,1) per
example — this replaces the research plan's 40/20/30/10 corruption mix (the
three-phase scheme covers its special cases; independent levels are the
Multiflow design). With small probability (~10%, split evenly) snap one ion's
level to 0 (fully revealed — the fix-one-ion inference condition) or to 1
(fully masked at known size — the null-partner condition and the guidance
denominator); continuous draws give these probability zero otherwise. MASK is
never a prediction target and never sampled.

**Sampler.** Each ion advances on its **own clock**: per step, a token still
masked at level t reveals with probability min(1, Δt/(1−t)); on reveal it
draws its label from the model's current categorical prediction; revealed
labels are final (monotone sampler); bond draws respect symmetry (one draw
per unordered pair); the last interval runs from t<1. Default 64 steps,
flags for 32/128. Modes: both ions from noise (primary), fix-cation,
fix-anion. Recompute logits every step.

**Network.** Lives at `src/optimil2/model/` (repo src-layout). `backbone`
is written from scratch there. It imports nothing from `model_primitive/`,
which is deleted at the end of this build (see the human's instructions at
the bottom). Self-attention is **block-diagonal**: cross-block keys are masked
out in every layer — the exchange is the only route between ions. Input
vectors carry role embeddings (cation/anion) plus projected state scalars:
per-ion unresolved-slot counts, remaining charge budget, drawn size; per-edge
endpoint visible degrees and unresolved incident counts. Only quantities
derivable from the current noisy state; no slot indices, no clock inputs
(default; see future work).

**ion_heads.** Two things, per sign, per layer: (1) an adapter MLP
(256→64→256) on the block's atom vectors with a **zero-initialised output
layer** — a no-op at init; (2) the gated cross-attention between ions, in the
**last two layers only**, placed **after** the atom feed-forward (and after
the adapter) and **before** the pair update reads the atom vectors — bond
predictions come only from within-ion pair states, so a later placement would
silently leave every bond prediction untouched. Width flag
`--exchange none|vector|atoms`: `vector` (priority) pools one summary per ion
(mean over real slots, or one learned attention-pool query), projects it, and
adds it through the gate to every atom of the other block; `atoms` is
per-atom cross-attention with one head or a width-32 projection per
direction; `none` passes a learned constant (the null-partner control, same
shapes). Gate: one scalar per direction per layer, `tanh(g)` with `g`
initialised to exactly 0; the projection it multiplies is **not**
zero-initialised (both at zero ⇒ no gradient anywhere). Cross-block pair
positions are excluded from losses, sampling and pair updates.

**Size.** Backbone: 10 layers, 8 heads, atom width 256, pair width 128. With
the layer as built that is 7,127,671 parameters (measured, 34 atom classes).
The earlier figure of about 10M was an estimate made before the layer
existed; 14 layers would be about 10M (estimate). Heads: the adapter above in
every layer plus the `vector` exchange is 925,956 parameters for the two
signs together (measured). This is the starting size. If the timing run shows
it is too slow, shrink in this order: pair width 128 → 96 (12 layers is then
7,713,991 parameters, measured, and cheaper per step because the pair width
dominates the cost), then fewer layers. Every size is a config flag, and
every comparison arm must use the same one.

**Loss.** Cross-entropy on withheld clean labels only. Per ion: normalise the
atom term by its real atom count and the bond term by its unordered
within-block pair count, combine 1:1 (flag `--edge-loss-weight`, default
1.0), then average over present ions. A single-atom block (halide) has zero
bond term. Log per-sign losses separately — anion quality is the project's
blind spot.

**Charge.** Local valence is *learned*: the joint label carries the charge,
and edges condition on endpoint features and incident counts. The only hard
constraint is the sampler's charge-budget rule (compute which total charges
remain reachable from unrevealed slots; mask unreachable choices; process
reveals sequentially so the budget is not spent twice): implemented and
unit-tested but **default off** — enable only if charge failures dominate.
Validity is measured at evaluation, never assumed.

**Infrastructure.** One shared config dataclass used by `modules/`, `train/`
and `flow.py`. Checkpoint save/load between phases under `data/model/<name>/`
(phases chain: pretrain → pairs → IL). Device handling: CPU is the smoke-test
bar; MPS optional; the training card is the cluster container
(`container/README.md`). All randomness derives from (seed, example index) so
comparison arms see identical batches and masks.

## Training phases (matches the `train/` tree)

| Phase | Data | Notes |
|---|---|---|
| `pre_lone_ions` | PubChem-pool ions, as much of the pool as the timing run allows (a 10M backbone wants most of the ~1.2M ions, not 50–100k per sign), signs sampled 50:50 | trains the backbone; partner absent throughout; untimed, so time 500 steps first; excludes the 21 held-out cations that appear verbatim in the pool (leak) |
| `pre_pairs` | fixed 25–50k PubChem-salt subset, stratified so non-halides are seen | trains the backbone and the ion_heads; both ions present, independent per-ion levels |
| `il_finetune` | the 6,107 catalogue training pairs | backbone frozen, only the ion_heads train; interleave some lone ions to limit forgetting; independent levels + endpoint snaps |
| `predictor` | measured melting-point salts only | separate scorer (pilot: ExtraTrees on fingerprints + descriptors, 33.6–35.6 K MAE); generation itself never sees melting point |

Learning rates (estimates; the plan sets none): ≈1e-4 / 3e-5 / 1e-5 across
the three generator phases, warmup ~500 steps, cosine decay; ion_heads
modules train at 10× those rates. In `il_finetune` the backbone is frozen, so
only the ion_heads train there. Stop each phase on validation masked loss. Build order in this session: model + smoke tests first, then the train
stages, then minimal eval entry points.

## Data reality check (do this first)

- Local pilot build: `data/processed/il_graphs/` — 6,851 pairs; train 6,107,
  val 744; validation cations all unseen in training; `vocab.json`: 23 atom
  classes, 4 bond classes, n_max 56; `molecules.csv` columns
  `split,row,n_atoms,smiles,cation,anion,source_smiles`. Use this build
  tonight; the production layout (`data/build/IL/graphs`) is not built here.
- Inventory `data/processed/pubchem_ions/` and `data/raw/ilgen/` before
  phase 1. Targets from our own PubChem extraction (reported in
  `docs/ideas.md`): 921,391 permanent-charge cations; 537,733 anions,
  including 22,862 borates; 246k–375k salt pairs. The ILGen pool fallback
  has **zero borates** (13.8% of real IL anions) — record the gap if used.
  Do not re-crawl PubChem overnight.

## Smoke tests (the done bar)

1. Overfit 32 paired salts to near-zero loss, for each exchange width.
2. Permutation equivariance per block (node logits PX, edge logits PEPᵀ)
   with adapters and each exchange width on.
3. Zero-module no-op: zero-init adapters + zero gate ⇒ output equals the
   module-free wrapper.
4. Padding: mixed-size batch losses equal solo losses; PAD excluded from
   attention, loss and counts.
5. Bookkeeping: halide has zero bond term; absent vs known-size-fully-masked
   partners are distinguishable in the inputs; per-sign losses logged.
6. Reveal arithmetic: the plan's worked numbers reproduce (t .40→.50 ⇒ 1/6;
   a .90 belief in SINGLE ⇒ .15 step probability); multi-step reveals
   approximate one-step marginals within seed tolerance.
7. Round-trip: encode→decode reproduces all 6,851 `molecules.csv` SMILES.
8. Charge constraint: B⁻, P⁻, hypervalent S, monatomic halides; the budget
   is never spent twice within a reveal group.
9. Sampler end-to-end at 32/64/128 steps on the overfit model; outputs
   decodable or recorded failures.
10. Purge: once `model_primitive/` and its two smoke-test scripts in
    `scripts/model/` are deleted, nothing in `src/` or `scripts/` imports
    them, and tests 1–9 still pass.

## Future work packages (ablations — not this session)

- Exchange width ladder: no exchange / one pooled vector per ion / four
  pooled vectors / all-atom cross-attention.
- Backbone variant comparison: frozen only for IL fine-tuning (the default)
  vs frozen from the pair stage on vs never frozen.
- Spanning-tree edge feature: on vs zeroed input channel.
- Per-ion clock (noise-level) inputs: on vs off.
- Partner-contrast guidance at sampling: guidance-strength sweep.
- Noise-process comparison: masked flow vs the repo's marginal diffusion
  (deleted in this build; its last version is in git history before the
  purge commit).
- Pairing readout from the trained network's ion vectors, plus an optional
  contrastive auxiliary loss.
- Backbone size: the 10M default vs smaller (for example the research
  plan's 4 layers at widths 128/32: 687,755 params, measured on the pilot
  vocabulary).

## Context for the agent

- **Read order:** `CLAUDE.md` → `docs/ionic_liquid_research_plan.md` (the
  research plan) → `docs/exchange_architecture.md` (the design review;
  sections 1–4 and 6 are binding context) → `docs/brief.md` §3 and §6 →
  `investigate/partner_information.py` and its summary JSON.
- **Calibration** (measured on the pilot catalogue): anion entropy 3.91 nats
  over 397 training anions; cation entropy 7.19; mutual information of the
  training pairs 2.38 nats; partner information recoverable for unseen
  cations 0.30 nats (0.68 with a fingerprint-identical training cation, 0.21
  otherwise; 699 scored validation pairs); 20.7% of training pairs have a
  single-atom anion. Consequence: the inter-ion signal is tiny — keep the
  exchange small, attribute effects carefully, expect small deltas, and do
  not read a near-zero gate as evidence of absence.
- **Git:** work on `feature/model-initial`; commit per function; **do not
  push** — the human pushes.
- **When done:** write `MORNING_HANDOFF.md` at the repo root — what was
  built, smoke-test results per item, the exact command sequence to launch
  training in order, and any open questions.
- **Style:** follow `CLAUDE.md`; docstrings explain decisions, not just
  mechanics; lines ≤ ~110 chars; label numbers measured / reported / estimate
  in any documentation written.

From human (make sure to follow these instructions):
 - Do not use any existing code that's currently in the model primitive; just follow the structure and build things out from scrathc in the model folder. at the same level where flow.py is, if there are any other files needed, implement there (try to limit to 1-2). You have a gpu access, when everything is downloaded, make sure you smoke test. purge any files (like the old model primitive) etc that exist after building out everything; this is a new build. we want things cleanly written, and not extremely cluttered. thoroughly make sure everything is working; and once it's all doing so, run tests to see the loss decreasing and write all results as they come immediately to a new file in docs (call it hwat you want) and commit and push. we want to be able to see how this architecture is performing and its potential, etc, and of course that everything is working fine. amke sure that the stuff you're writing in src is just functionality, and the scripts are what's used toa cutally bring everything together, so mirror structure in scripts.
