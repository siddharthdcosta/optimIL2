# MODEL.plan.md

Written 2026-12-08 for an autonomous agent working overnight. The human starts
training in the morning. Deadline: Dec 10, 11:59 pm Pacific (CS224W project).

## This session

- Agent works on branch `feature/model-initial` (create from `main`).
- Commit at high granularity: one commit per function.
- Build the barebones model first, using the frozen-backbone version with
  anion/cation-specific heads.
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
(128→16→128) on the block's atom vectors with a **zero-initialised output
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
positions are excluded from losses, sampling and pair updates. Backbone size:
4 layers, 4 heads, width 128, edge width 32 (687,755 params on the pilot
vocabulary, measured); flags exist for 8/8 but every arm must match.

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
| `pre_lone_ions` | PubChem-pool ions, 50–100k per sign, signs sampled 50:50 | partner absent throughout; ~10 h (plan's untimed estimate); excludes the 21 held-out cations that appear verbatim in the pool (leak) |
| `pre_pairs` | fixed 25–50k PubChem-salt subset, stratified so non-halides are seen | both ions present, independent per-ion levels |
| `il_finetune` | the 6,107 catalogue training pairs | interleave some lone ions to limit forgetting; independent levels + endpoint snaps |
| `predictor` | measured melting-point salts only | separate scorer (pilot: ExtraTrees on fingerprints + descriptors, 33.6–35.6 K MAE); generation itself never sees melting point |

Learning rates (estimates; the plan sets none): ≈1e-4 / 3e-5 / 1e-5 across
the three generator phases, warmup ~500 steps, cosine decay; ion_heads
modules train at 10× the backbone LR; stop each phase on validation masked
loss. Build order in this session: model + smoke tests first, then the train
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
- Backbone variant comparison: frozen backbone + ion-specific heads vs
  shared backbone fine-tuned on pairs.
- Spanning-tree edge feature: on vs zeroed input channel.
- Per-ion clock (noise-level) inputs: on vs off.
- Partner-contrast guidance at sampling: guidance-strength sweep.
- Noise-process comparison: masked flow vs the repo's marginal diffusion
  (deleted in this build; its last version is in git history before the
  purge commit).
- Pairing readout from the trained network's ion vectors, plus an optional
  contrastive auxiliary loss.
- Backbone size: 4 layers / 4 heads vs 8 layers / 8 heads.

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
