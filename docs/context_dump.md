# Context dump — the working session behind the current plan

Written 2026-12-08. This file exists so an agent on another machine can pick
up the full state of the discussion that produced the current plan, without
re-deriving it. The durable outputs already live in the repo; this file
captures the rationale, decisions, corrections and open questions around
them, and points to the repo docs instead of repeating them.

## 0. Where the durable output lives

| File | What it is | Status |
|---|---|---|
| `MODEL.plan.md` | The overnight build brief for the initial model | Binding; supersedes the research plan where they conflict |
| `docs/ionic_liquid_research_plan.md` | The research plan (representation, evaluation, comparisons) | Binding except where `MODEL.plan.md` supersedes |
| `docs/exchange_architecture.md` | Literature-grounded review of the ion-to-ion exchange, with the ranked options | Reference; its sections 1–4 and 6 are design context |
| `docs/brief.md`, `docs/ideas.md`, `docs/data.md` | Data audits, earlier design notes, data-source surveys | Reference |
| `investigate/partner_information.py` + `data/investigate/partner_information/summary.json` | The measured partner-information numbers | Measured on the pilot catalogue |

## 1. How the session went

The human read `docs/ionic_liquid_research_plan.md` through the assistant,
one question at a time (discrete flow on variable-size graphs, token
layouts, the transformer pass, training corruption, sampling, the exchange).
The human proposed a per-ion supernode for the exchange; the assistant first
argued for atom-level cross-attention, then reversed itself on evidence
(see §3). The human then asked for a literature-grounded review of novel
options on top of the self+cross-attention part, delivered as
`docs/exchange_architecture.md`. A probe (`investigate/partner_information.py`)
was written and run to bound what the exchange can carry. Three backbone
proposals from the human were evaluated; the second (frozen backbone +
anion/cation-specific heads) was chosen as the base. The corruption mix of
the research plan was replaced by independent per-ion noise levels inside the
three-phase training scheme. A first overnight-brief draft was rejected for
going beyond what the human dictated; `MODEL.plan.md` is the tightened
rewrite.

## 2. Decisions and their rationale (decided — do not relitigate without the human)

1. **Base architecture = frozen pretrained backbone + per-sign adapter heads
   (the human's proposal 2).** Rationale: clean attribution (with gates and
   adapters at zero the model is exactly the pretrained one, which matters
   because the partner signal is ~0.2–0.3 nats per salt), no catastrophic
   forgetting, cheap per-arm training. Caveat recorded: a null result is
   ambiguous (frozen features may be too rigid); unfreezing is the
   follow-up. Proposal 1 (split the backbone into two fine-tuned copies) was
   rejected: it adds capacity where data is scarcest (397 training anions,
   five anions = 47% of pairs) and muddies the B-vs-D comparison. Proposal 3
   (two networks from scratch) is coherent and is what ILGen-ion does, but
   duplicates pretraining work and gives up shared chain/ring chemistry;
   `docs/ideas.md` already recommends one model for both signs (untested).
2. **The exchange is a width ladder** (none / one pooled vector / four /
   all-atom), with the one-vector version built first. Rationale in
   `docs/exchange_architecture.md` §3: while the target ion is fully hidden
   its atoms receive identical messages, and for a single-atom partner
   (20.7% of training pairs) the same holds at every step — atom-level
   cross-attention collapses to a pooled vector exactly there; and a pooled
   summary is sufficient in principle for a 2D model.
3. **The backbone bake-off (frozen+heads vs shared fine-tuned) runs with the
   exchange ON in both arms.** Rationale: the deliverable is a model *with*
   the exchange; the best soloist need not be the best host (a frozen
   backbone is a worse generator but a plausibly better graft site — the
   Flamingo pattern). If the two land within noise, take the frozen variant
   and move on.
4. **Run order:** backbone bake-off → exchange-width ladder → tree
   on/zeroed pair → guidance dial (free, sampling-time). Clocks and network
   size are decided, not ablated. The frozen variant's no-exchange control
   is free (its adapter-only stage is that control); the shared variant's is
   not.
5. **Noise process: masked flow is the default build**; the repo's marginal
   process remains for the flat baseline and as fallback. The masked-vs-
   marginal comparison is a morning gate (bake-off at equal training on
   validity *and* distribution match), not an overnight decision — the
   reported evidence leans marginal for molecules (`exchange_architecture.md`
   §6).
6. **Training corruption: no 40/20/30/10 mix.** Independent per-ion levels
   (t_cat, t_an ~ Uniform(0,1)) per example, plus ~10% endpoint snap (one
   ion snapped to t=0 fully revealed, or t=1 fully masked at known size,
   split evenly) because continuous draws give those conditions measure zero
   while inference needs both (fix-one-ion mode; null-partner scoring and
   the guidance denominator). Phase 1 (lone ions) covers the absent-partner
   case. The sampler must advance each ion on its own clock to match
   (Multiflow precedent: independent times per modality).
7. **Three training phases** matching the `train/` tree (lone ions → PubChem
   salt pairs → IL pairs), LR decreasing across phases (~1e-4 / 3e-5 /
   1e-5, estimates), new modules at 10× the backbone LR, validation-gated
   stopping. Full training happens once; every ablation arm pays only the
   pair+IL phases from the shared checkpoint (~5–6 h each, estimates;
   tree pair ~1–2 h each; 36 GPU-h cap, cut order: run C, flat-baseline A
   repeats, PubChem exposure — never the paired comparison).
8. **Melting point never enters generation.** The human pressed that ILs are
   definitionally low-melting pairs; resolution: fine-tuning on the catalogue
   is the implicit push toward low-melting *chemistry*, but the cutoff stays
   a post-hoc screen — the catalogue is "salts the literature calls ILs", and
   903 of its 2,554 measured entries are at or above 373.15 K, so
   catalogue membership is not a melting label. Pushing generation harder
   toward the cutoff would cut the dataset fivefold, import selection bias,
   and invite the chain-length shortcut the plan warns against; the
   generate-then-rank design (ExtraTrees scorer, 33.6–35.6 K MAE pilot)
   captures the gain downstream.
9. **Git discipline for agents:** work on `feature/model-initial` from
   `main`, commit per function, never push (the human pushes). The remote
   URL is stale (`opitmIL2` → GitHub redirects to `optimIL2`); pushes work
   through the redirect and the setting was deliberately left alone.

## 3. Corrections from this session (earlier assistant statements that were wrong or overstated)

An agent reading older notes should not inherit these:

- "Dense — every atom attends to all atoms in both blocks" — wrong. Layers
  1–2 (and within-block attention generally) are within-ion only; the
  exchange is the sole cross-ion route.
- The plan's 4-layer/4-head network is *not* "close to the repo's 1.32M
  model". The repo default is 8 layers × 8 heads = 1,320,507 params; 4×4 =
  687,755 (both measured with the pilot vocab). Two different networks;
  arms must match.
- The cross-attention sublayer order and the "four scalar gates, init 0.01"
  were the assistant's illustrations, not the plan's. The plan specifies only
  a residual gate "initialized near zero"; Flamingo uses exactly zero and
  reports instabilities without it. The projection *behind* the gate must
  not be zero-initialised (gradient would be dead).
- "A gate that stays ≈0 is itself a finding" — not reliable: with ~0.002
  nats of signal per label the gate can stay small for optimisation reasons.
  The shuffled-partner test is the measurement.
- "Atom-level cross-attention beats the supernode because coupling is
  plausibly local" — overstated, then retracted: the supernode is
  theoretically sufficient (the visible partner enters the target's
  conditional only through a partner-side statistic), and the two designs
  are exactly equivalent when the target is fully masked or the partner is
  monatomic.
- "Masked noise is required for the three inference modes" — wrong:
  per-ion noise levels give the fixed-partner and absent-partner modes under
  any noise process (Multiflow fixes one modality's time).

## 4. Explanations the human asked for (condensed so they are not re-derived)

- **Clocks** = the per-ion noise-level inputs (t_cation, t_anion) fed to the
  network like a diffusion time embedding. Droppable under masked noise
  because *which* labels are hidden does not depend on *what* they are: the
  optimal prediction of a hidden label depends on the visible state only.
  Precedent: RADD and Zheng et al. (time factors out as a known scalar), the
  MDLM time-input ablation (minimal impact). Invalid once masking becomes
  label-dependent (e.g. learned per-element schedules). The sampler's reveal
  schedule is arithmetic outside the network and is unaffected.
- **Scalars.** Two injection points. (a) State scalars enter the input
  embeddings, once per forward pass, and are recomputed each sampler step:
  per-ion unresolved-slot counts, remaining charge budget, drawn size, role
  embedding; per-edge endpoint visible degrees, unresolved incident counts,
  (stretch) the spanning-tree value. (b) The pair-bias scalar is added to
  the attention score itself, in every layer, from that layer's own pair
  vectors — a revealed bond may raise its endpoints' attention weight. The
  existing repo re-adds the clock inside every layer (`x + self.time(time)`);
  under the dropped-clock default this disappears. Intuitions: budget ≈ soft
  charge constraint; degrees/incident counts ≈ local valence competition;
  tree value ≈ bridge-vs-redundant connectivity, exact for trees, a prior
  otherwise.
- **Spanning-tree feature.** Chemical intuition: while a molecule grows from
  a partial sketch, an edge that is the sole remaining link between two
  fragments *must* appear or the block disconnects (disconnection is a
  rejection criterion), whereas an edge deep inside a connected region is
  redundant. Recipe: contract revealed-bond components to supernodes; for
  each masked within-block edge, its inclusion probability under a uniform
  spanning tree of the still-possible multigraph (Laplacian pseudoinverse
  formula); 1 = lone bridge, ~0 = deep inside a region, 2/n at the fully
  masked start. Fed as an input scalar; never a hard rule (a 0-valued edge
  can still be a ring closure). Measured probe gain: 0.010–0.018 nats on
  anion masked-edge log loss beyond cheap features (plan appendix).
- **Rings without spatial input.** Local nonsense (valence, bond orders) is
  learnable; global nonsense (ring sizes/fusions absent from training) is
  the known weak spot — the repo docstring itself says this network cannot
  count rings. The 2D fix is topological inputs (ring counts, largest open
  cycle), not spatial data (the plan is 2D by design); the size-based
  bond-density prior already encodes mean cycle rank per sign and size.
  Expect copied motifs with failures concentrated in unusual ring sizes.
- **Charge/valence consistency.** Split three ways: learned (joint
  element+charge labels; edges conditioned on endpoint features and incident
  counts; bracket-H info in the label), constrained (only the global
  charge-sum budget at the sampler), measured (validity counts; RDKit
  decode). The budget constraint guarantees the sum only — it cannot stop a
  five-bonded carbon. Possible extension if valence errors dominate: extend
  the reachability masking to bond orders (mask orders that would exceed an
  endpoint's allowed valence given its class) — assistant's suggestion, not
  in the plan.
- **PAD vs MASK vs NO_BOND.** The drawn sizes are the truth; PAD is the
  rectangular-batching margin only (excluded from attention, loss, counts;
  never predicted). MASK is an unresolved variable; NO_BOND is a resolved
  chemical outcome. This differs from the existing repo model, where EMPTY
  slots are ordinary tokens the network *predicts* (that was its size
  mechanism; the drawn-size design replaces it).

## 5. Repo and environment facts (verified this session)

- **Branches:** `main` (data pipeline + model primitive; **no training loop
  anywhere** — verified by searching for optimizer/`.backward(` across all
  origin branches; only `checks.py`/`string_checks.py` call `backward()`),
  `model-primitive`, `data-processing`. Tonight's upstream commits by Arjun
  Malpani added `container/` (Apptainer) and removed `jobs/` and
  `tests/test_data_pipeline.py`; local `main` was fast-forwarded before
  committing (no collisions with session files).
- **`src/optimil2/model_primitive/`:** `denoiser.py` (dense graph transformer;
  defaults 8 layers/8 heads, hidden_x 128, hidden_e 32, hidden_t 128;
  no padding mask — EMPTY slots are ordinary predicted tokens; no positional
  encoding; pair logits symmetrised at output), `noise.py` (DiGress marginal
  transitions, cosine schedule, T=500; absorbing/MASK noise deliberately
  unsupported), `diffusion.py` (ModelConfig defaults match; `build_model`),
  `checks.py`, string-model siblings.
- **Local data:** `data/processed/il_graphs/` (pilot build; 6,851 pairs;
  train 6,107 / val 744; validation cations all unseen; `vocab.json` = 23
  atom classes, 4 bond classes, n_max 56; `molecules.csv` columns
  `split,row,n_atoms,smiles,cation,anion,source_smiles`; readable via
  `optimil2.data.build.il_molecules.read_table`). The production layout
  `data/build/IL/graphs` is **not** built on this machine; scripts use
  `optimil2.paths` (`OPTIMIL2_DATA` overrides the data root).
- **PubChem locally:** `data/processed/pubchem_ions/` and `data/raw/ilgen/`
  exist but were not inventoried this session — the overnight agent must
  check contents before phase 1. Extraction targets (reported in
  `docs/ideas.md`): 921,391 permanent-charge cations; 537,733 anions
  (22,862 borates); 246k–375k salt pairs; the ILGen pool fallback has zero
  borates and 21 held-out cations leaking verbatim.
- **Environment:** conda env `optimIL2`, python at
  `/opt/miniconda3/envs/optimIL2/bin/python`; RDKit installed; ruff/pyflakes
  not installed; macOS (darwin), no CUDA — CPU is the smoke-test bar, the
  training card is the cluster via the Apptainer container. Git identity on
  this machine: `Siddharth D'costa <siddharthddcosta@gmail.com>` (all prior
  commits on main are Arjun Malpani's).
- **Session commits on `main`:** `908a297` (exchange review doc),
  `6fd7e46` (partner-information probe), `4d610ee` (`MODEL.plan.md`), plus
  this file.

## 6. Literature map

Every citation in play is listed, with links, in
`docs/exchange_architecture.md` §Sources; the arXiv IDs were re-verified
against the arXiv API on 2026-12-08. Key numbers used in the discussion:
DeFoG's initial-distribution ablation (marginal ≥ others everywhere except
one synthetic dataset, where a third variant — not masking — won); MELD
(plain masked diffusion on ZINC250K: FCD 25.4–26.4 and scaffold 0.001, vs
DiGress 3.48/0.416; their learned per-element schedule reaches 1.51/0.560;
failure attributed to state-clashing, worst with symmetric motifs — and
62%/58% of IL cations/anions contain symmetric atoms); SymPE on DiGress/QM9
(NLL 129.7 → 30.3 with symmetry breaking on atoms *and* bonds; random noise
features hurt validity 95.4→90.7 and barely moved NLL; nodes-only 128.8);
DiffAlign (permutation-equivariant denoisers output identical marginals at
high noise; atom alignment lifted retrosynthesis 5%→54.7% top-1); MBT
(bottleneck fusion matched or beat vanilla cross-attention at every fusion
depth, B=4 tokens, results flat from 4 to 1,024 tokens); Flamingo
(zero-initialised tanh-gated cross-attention onto a frozen host);
RADD/Zheng/MDLM (time-conditioning unnecessary or minimal for masked
models); Multiflow (independent per-modality times); Nisonoff/Schiff
(discrete classifier-free guidance; the per-label form
p ∝ p_uncond^(1−γ)·p_cond^γ). Two search passes found **no** published
generator that produces both ions of a salt atom-by-atom with information
passing between them during generation (ILGen-ion, ILGen-overall,
DualIonVAE, Beckner et al. all generate ions separately or pair existing
ions). Raw page dumps used for verification exist only on this machine and
are not part of the repo; the cited numbers were transcribed into the repo
docs from them.

## 7. Open questions (the next agent should check or decide)

1. Does `ion_heads` contain the cross-attention exchange as well as the
   adapters, or does the exchange get its own module? The human was asked;
   not yet answered. Default in `MODEL.plan.md`: both inside `ion_heads`.
2. Masked-vs-marginal bake-off outcome (the morning gate) — decides whether
   the base noise process switches.
3. Local/cluster PubChem inventory: are the filtered ion tables and salt
   pairs present where the agent will run? Phase-1 feasibility depends on
   it; the ILGen pool is the fallback (borate gap noted).
4. The production build (`data/build/IL/graphs`) does not exist on this
   machine; rerun `investigate/partner_information.py` on it when it exists
   (the held-out numbers will shift with the smaller production validation).
5. Whether the spanning-tree feature gets built in the initial pass
   (stretch) or waits for its future-work package.
6. Whether run A (flat baseline) and run C (IL-only) are in scope at all
   given the deadline; current triage drops C first, then A repeats.

## 8. Standing instructions from the human

- "Be briefer going forward"; one question at a time; slow down when the
  human says they don't follow; define every named term explicitly — assume
  the human is reading the plan *through* the assistant.
- For plan documents: "do not take liberties beyond what i tell you to put
  in there" — write what is dictated; ask before adding.
- The ablations belong at the bottom of the plan as future-work packages.
- Commits at per-function granularity on `feature/model-initial`; the human
  pushes to `main` themselves.
