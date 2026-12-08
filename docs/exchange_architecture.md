# Options for the ion-to-ion exchange

Written 2026-12-08. This reviews one part of the generator proposed in the
[research plan](ionic_liquid_research_plan.md): the part that lets the two
ions of a salt inform each other while they are generated. It checks that part
against the code in this repo and against published work, and asks whether
any architectural change to it fits the chemistry and is worth testing.

Numbers are marked as in the brief: **measured** (computed for this report on
the repo's data or code), **reported** (taken from a paper, not rerun) and
**estimate**. No model has been trained for this report.

## Summary

- **The partner can say very little, in absolute terms.** In the IL catalogue,
  one ion can tell a model at most 3.9 nats about the other per salt
  (measured). A nat is the unit of the log-loss the model is trained on; 3.9
  nats is a choice among about 50 equally likely options. Of that, 2.4 nats
  can be had on the training set by memorising which pairs were recorded. For
  a cation the model has never seen, a nearest-neighbour predictor recovers
  0.2 to 0.3 nats. A median salt has 160 labels to predict.
- **Atom-to-atom cross-attention, the plan's design, reduces to one pooled
  vector in the cases that matter most.** While the ion being generated is
  still fully hidden, every one of its atoms receives the same message. When
  the partner is a single atom (21% of training pairs, measured), the same
  holds at every step.
- **So the change best supported by the data is to build the exchange as a
  narrow channel and make its width the thing that is varied**: nothing, one
  summary vector per ion, a few, then every atom. One summary vector is a few
  lines of code in the existing layer.
- Three smaller changes are worth having: a sampling-time dial that amplifies
  what is specific to the partner, dropping the two clock inputs, and a direct
  readout of pairing from the trained network.
- **None of these mechanisms is new.** Each has a published precedent. What
  would be new is the measurement: how much one ion's graph informs the
  generation of the other, and through how narrow a channel. No published IL
  generator found here passes information between the two ions during
  generation.
- One risk sits outside the exchange and affects everything built on it: the
  published evidence on molecular graphs favours the repo's current noise
  process over the masked one the plan adopts (section 6).

| Change | What it is | Needs training | Verdict |
|---|---|---|---|
| 4.1 Width ladder | Exchange through 0, 1, 4 summary vectors or all atoms | one extra branch | Do first; build the 1-vector version before atom-level attention |
| 4.2 Partner-contrast guidance | Sample from the prediction with the partner, pushed away from the prediction without it | no | Do once any interacting model exists |
| 4.3 No clocks | Remove both noise-level inputs | no, less code | Do if the masked process is kept |
| 4.4 Pairing readout | Rank true partners from the network's own ion vectors | a small fit on frozen vectors | Do as a diagnostic |
| Others (section 5) | Random atom features, cross-ion pair state, charge-anchored attention, atom matching, partner self-conditioning | | Not recommended now |

## 1. What exists and what the plan adds

Terms used below:

- **Block.** The atom slots of one ion. A salt is a cation block and an anion
  block. Each atom has a label (element and formal charge). Each pair of
  atoms inside one block has a bond label (none, single, double, triple).
  There are no bond labels between blocks.
- **Masked.** A label that is hidden from the network and shown as a MASK
  symbol. Training hides a random share of the labels and asks the network
  to predict them from the visible ones. Generation starts with every label
  hidden and reveals a few per step.
- **The exchange.** The only route by which features of one block reach the
  other. The plan uses cross-attention in the last two layers: each cation
  atom takes a weighted average of the anion atoms' feature vectors, and the
  reverse, multiplied by a gate (a learned number that starts near zero).
- **Runs B and D.** B is the model with no partner content crossing. D is the
  model with the exchange. D against B is the plan's main comparison.

| | In the repo (measured) | In the plan |
|---|---|---|
| Graph | One 56-slot graph holding both ions | Two blocks, bonds only inside a block |
| Noise | Labels are redrawn from training frequencies over 500 steps (DiGress-style). No MASK class | Labels are hidden behind MASK and revealed over about 64 steps |
| Network | Dense graph transformer, 8 layers, 8 heads, 1,320,507 parameters | "4 layers, width 128, 4 heads": 687,755 parameters at the same widths and vocabulary |
| Exchange | None. All 56 slots attend to each other | Gated cross-attention in the last two layers |
| Training | No training script on any branch | Single-ion pretraining, then pairs |

Two points in the plan to settle before building:

1. **Size.** The plan says to reuse "the existing 1.32M-parameter" network and
   also to start from 4 layers and 4 heads. Those are two different networks
   (table above). Either works. B and D must use the same one.
2. **Where the exchange sits inside a layer.** In `Layer.forward`
   ([denoiser.py](../src/optimil2/model_primitive/denoiser.py)) the order is:
   atoms attend to atoms, atom feed-forward, pair vectors read their two
   atoms, pair feed-forward. Bond predictions are computed from the pair
   vectors alone. The exchange therefore has to write into the atom vectors
   *before* the pair vectors read them. Placed after the last pair update, it
   would change atom predictions and leave every bond prediction untouched.

## 2. How much can the partner tell?

Whatever a generator learns from the partner, its expected gain in
log-likelihood per salt is at most the mutual information between the two
ion identities, and that cannot exceed the entropy of the less varied ion.
The bound is the same in both directions.

[investigate/partner_information.py](../investigate/partner_information.py)
measures this. The numbers below are from the catalogue build present in this
checkout (`data/processed/il_graphs`, 6,851 pairs, validation cations all
unseen in training). That is the pilot catalogue. Rerun the script on the
production build once it exists; with fewer pairs the held-out number will be
noisier.

| Quantity, in nats per salt (measured) | Value | Reading |
|---|---:|---|
| Entropy of the anion | 3.91 | The ceiling. 397 training anions, as varied as 50 equally likely ones |
| Entropy of the cation | 7.19 | 2,645 training cations |
| Mutual information of the training pairs | 2.38 | What memorising the 6,107 recorded pairs is worth on the training set |
| Recovered for unseen cations | 0.30 | Nats saved in naming the true anion: 3.96 by popularity, 3.65 by the 10 most similar training cations. 699 validation pairs |
| The same, cations with a fingerprint-identical training cation | 0.68 | 138 pairs. These are mostly chain-length homologues of a training cation |
| The same, all other cations | 0.21 | 561 pairs |

20.7% of training pairs have a single-atom anion (Br⁻, Cl⁻, I⁻, BH₄⁻, OH⁻;
measured). In the PubChem salt pairs planned for pretraining, 61% are halide
salts (122,163 of 201,372, from the brief's counts).

Limits of the 0.30 figure: it is what a fingerprint nearest-neighbour
predictor finds, and a trained network could find more. It leaves out the 45
validation pairs whose anion never occurs in training. The plan's own
retrieval pilot saw the same association on a ranking scale: for a new
cation, mean reciprocal rank rose from .53–.55 by popularity to .72–.75 by
neighbours over three splits (reported in the plan). The two agree that the
signal exists. Nats say how large it is next to the loss.

Three consequences:

1. **The training signal that reaches the exchange is weak.** A median salt
   has 160 labels (14 and 10 atoms, 91 and 45 atom pairs). Spread over them,
   0.3 to 2.4 nats per salt is 0.002 to 0.015 nats per label. A real B-to-D
   difference will be small, so it needs identical masks and seeds in both
   arms and a per-ion paired comparison, which the plan already specifies.
2. **The exchange is where memorising pays.** 67% of cations have one recorded
   anion (measured, brief), so on the training set the cation nearly fixes
   the anion. That is the gap between 2.38 and 0.2 to 0.3. A wide exchange can
   lower training loss by memorising recorded pairs. Only held-out ions show
   whether it learned anything. The plan's run C, the interacting model
   trained on IL data alone, is the most exposed.
3. **The channel never needs to carry more than about 4 nats.** One 128-wide
   vector has far more capacity than that.

## 3. Three facts about atom-to-atom cross-attention here

**Fact 1. A fully hidden ion receives one message, not one per atom.** The
network has no positional encoding, so hidden atoms of one ion start with
identical features and stay identical through the within-ion layers. (The
plan states this itself: a fully masked ion has identical logits at every
site.) Identical atoms ask identical questions of the partner and get the
identical answer. With the plan's single head, that answer is one
attention-weighted average of the partner's atoms: a pooled summary.

**Fact 2. A single-atom partner sends one message at every step.** Attention
over one atom has nothing to choose between. Every cation atom receives the
same vector from a bromide.

**Fact 3. A pooled summary is enough in principle.** What the target ion
needs from the partner is the answer to one question: given what is visible
of the partner, how plausible is each complete partner? Formally,

    p(target | visible target, visible partner)
        ∝ Σ over complete partners P of  p(target, P) · [P agrees with visible partner]

and the visible partner enters only through the bracket, which is a function
of the partner alone. So the target needs one statistic of the visible
partner, and every target atom needs the same one. A 2D graph has no
positions, so nothing in the data says which cation atom sits next to which
anion atom. Atom-to-atom attention cannot add information beyond a summary
that captures that statistic. It can only make it easier or harder to learn,
and that is an empirical question.

**A prediction that follows.** The partner should matter most while the
target is mostly hidden, because once a few of the target's own atoms are
visible they identify it better than the partner does. That is the regime of
fact 1. The plan's shuffled-partner test already stratifies by noise level.
Expect the effect to concentrate where the target is mostly hidden.

**On the gate.** Start the gate at exactly zero and leave the projection it
multiplies at its random initialisation. If both start at zero, neither gets
a gradient. Flamingo uses the same device, a gate initialised at zero on
cross-attention layers added to a pretrained network, and reports training
instabilities when it is removed (reported). Do not read the trained gate
value as a result. With a signal near 0.002 nats per label a gate can stay
small for optimisation reasons. The shuffled-partner test is the
measurement.

## 4. Changes worth testing

### 4.1 Make the width of the exchange the experimental variable

**What.** Replace "cross-attention, yes or no" with a ladder:

| Width | What crosses between the ions | Run |
|---|---|---|
| 0 | A learned constant | B |
| 1 | One pooled vector per ion | new |
| 4 | Four pooled vectors; each atom attends over them | optional |
| All atoms | The plan's cross-attention | D |

The one-vector version, in a layer where the exchange is on:

    summary_cation = pool(cation atom vectors)      # real slots only
    summary_anion  = pool(anion atom vectors)
    cation atoms  += gate · project(summary_anion)  # the same vector to every atom
    anion atoms   += gate · project(summary_cation)

`pool` is a mean, or attention pooling with one learned query. The existing
layer already adds one vector to every slot before attention (the time
vector, `x + self.time(time)`), so this is a change of a few lines at that
point. It is the "virtual node per ion" idea in graph-network terms. Width 4
uses four learned queries.

**Why it fits.** Sections 2 and 3: the signal is a few nats at most, is the
same for every atom, and is exactly a pooled vector for hidden targets and
single-atom partners. A narrow channel also limits the memorising described
in section 2.

**What it tells you.** Score each width on held-out salts with the plan's
test (loss on hidden labels of the target with the true partner against a
shuffled one). If width 1 matches D, the coupling between the ions is at the
level of identity: which ion is this. If D beats width 1, atom-level detail
of the partner matters. For single-atom partners the two are the same
function (fact 2), so any gap has to come from polyatomic partners, and the
plan's strata show at which noise levels. Either outcome is a finding about
the chemistry. A plain B-against-D difference cannot distinguish them.

**Precedent.** Bottleneck fusion between two streams of a transformer
(Nagrani et al. 2021): with 4 bottleneck tokens it matched or beat full
cross-attention at every depth tried, at lower compute, and 4 to 1,024 tokens
gave results within 0.5 points of each other (reported, on audio-video
classification). Attention pooling of a set into a few vectors is from the
Set Transformer (Lee et al. 2019).

**Cost.** One more branch from the shared single-ion checkpoint. The plan
caps the pair stage at 6 GPU-hours for two branches and adaptation with
repeats at 8, so a third branch is roughly 6 GPU-hours (estimate; the plan's
caps are untimed). If only one interacting model can be built by the
deadline, build width 1. It is less code than cross-attention with padding
masks, and by facts 1 to 3 it gives up little.

**Later, if width 1 is enough.** Make the summary a discrete code with K
entries. Its capacity is then exactly ln K nats (K = 64 gives 4.2, above the
3.9 ceiling), the codes can be read as a learned grouping of counterions,
and a code can be chosen at sampling time. This adds a training failure mode
(unused codes) and I have not surveyed the literature on it. Not for this
week.

### 4.2 Partner-contrast guidance at sampling

**What.** At each sampling step, predict each hidden label of the target
twice: with the partner as it stands (`p_with`), and with the partner fully
masked at the same size (`p_without`). Sample from

    p ∝ p_without^(1−γ) · p_with^γ        normalised per label

γ = 0 ignores the partner, γ = 1 is the ordinary model, γ > 1 pushes toward
what the partner specifically favours. In log terms γ > 1 adds (γ − 1) times
log(p_with / p_without), the amount by which the partner raises that choice
above its baseline rate.

**Why it fits.** Five anions make up 47% of recorded pairs (measured, brief).
A model that conditions on the partner still mostly proposes what is popular
with every partner. The ratio cancels that popularity and keeps what is
specific to this partner. It is the generative counterpart of the plan's
popularity baseline.

**What it tells you.** A dose-response curve from one trained model. If the
exchange carries partner-specific signal, then as γ rises the share of the
five most common anions among generated pairs should fall and agreement with
the plan's molecular-neighbour pairing baseline should rise, until validity
drops. If nothing moves with γ, the exchange carries nothing. This
complements B against D and needs no extra training: the plan's training mix
already gives 10% of examples to a partner that is absent or fully masked,
and a fully masked partner of known size is the `p_without` case.

**Precedent.** Classifier-free guidance carried over to discrete diffusion
and flows (Nisonoff et al. 2025; Schiff et al. 2025, whose per-label form is
the one above). The ILGen-ion preprint names diffusion or flow models with
classifier-free guidance as future work for IL generation. Guiding on the
content of the other component of a two-component generator was not found.

**Cost and risks.** Three network evaluations per step when both ions are
generated together, two when one ion is fixed. No retraining. γ > 1 trades
diversity and validity for specificity, and it down-weights popular anions
even where they are the right answer, so treat it as a dial to explore
(γ in 0, 1, 1.5, 2, 3) and report validity alongside.

### 4.3 Drop the two clocks

**What.** Remove the noise-level inputs of both ions. Keep the inputs that
can be read off the visible state (how many labels are still hidden, per
ion). Let the gate depend on those counts if it depends on anything.

**Why it is valid.** Which labels are hidden does not depend on what they
are. The best possible prediction of a hidden label therefore depends on the
visible labels only, at any pair of noise levels. For masked models this is
established: the time dependence factors out as a known scalar (Ou et al.
2025; Zheng et al. 2025). A network without the time input scored better
than its time-conditioned counterpart under the same loss (Ou et al.), and
an earlier ablation found minimal impact of the time input (Sahoo et al.
2024). All three are reported, on text.

**Why it fits.** The plan has three sampling modes (both ions from noise;
cation fixed; anion fixed) and a fourth that finishes one ion first. Without
clocks they are all the same input format, and there is no clock value to
choose for a fixed partner. The plan's training mix (40% both ions partly
hidden at a common level, 20% at independent levels, 30% one ion complete,
10% one ion absent or fully hidden) stays as it is: it is a distribution over
which labels are hidden. The sampler is unchanged, because the reveal
probability per step is arithmetic done outside the network.

**Limits.** It is a simplification, not an improvement to expect in the
metrics. It stops being valid if masking is made to depend on the label (the
learned per-element schedules of section 6). The "partner absent" flag of
single-ion pretraining is a fact about the example and stays.

### 4.4 Read pairing directly out of the network

**What.** After training, pool each complete ion's final atom vectors into
one vector, freeze them, and fit a small scorer on training pairs that ranks
the true partner among candidates. Compare with the plan's fingerprint
baseline on the same split.

**What it tells you.** Whether the network's picture of an ion contains what
predicts its partner. If frozen vectors from B do no better than
fingerprints, there is little for any exchange to pass. If they do better,
and D's exchange still shows no effect, the fault is in the exchange or its
training, not in the data.

**Optional training version.** Add a contrastive loss that pulls the summary
vectors of recorded pairs together, with other ions in the batch as
negatives and a correction for how often each ion appears (Yi et al. 2019).
This gives the summary a direct gradient, which the weak signal of section 2
does not. Two cautions. Only 0.54% of possible pairings are recorded
(measured, brief), so most "negatives" are unmeasured, not wrong. And the
loss must be applied to B as well as D, or the comparison no longer isolates
the exchange. Use it only if the exchange fails to train.

## 5. Considered and not recommended now

| Idea | Why not |
|---|---|
| Random features on hidden atoms, so they can be told apart | Tested on DiGress with QM9: adding noise features lowered validity (95.4% to 90.7%) and barely moved the negative log-likelihood (129.7 to 126.5). A learned symmetry-breaking encoding cut that to 30.3, but only when applied to atoms and bonds together; on atoms alone it stayed at 128.8 (Lawrence et al. 2025, reported). That method is a larger build. In a masked sampler the first revealed labels break the symmetry anyway. |
| A pair vector for every cation atom–anion atom pair | Nothing supervises it: there are no bonds between ions and no geometry in 2D. It becomes meaningful with 3D contacts, which is the plan's later extension. |
| Bias cross-attention by each atom's bond distance to the charged atom | The chemical motive is sound (ions meet at their charged groups). But where the formal charge is drawn is ambiguous in 49% of cations and 76% of anions (measured, brief), the charged atom is unknown while hidden, charged atoms are already distinct labels that attention can key on, and fact 3 says routing adds no information in 2D. Revisit with 3D. |
| Attention that matches atoms one-to-one across the ions | Matching helps when the output must copy its condition: aligning the atoms of product and reactants raised retrosynthesis accuracy from 5% to 54.7% top-1 (Laabid et al. 2025, reported). The same paper proves a relative of fact 1: at high noise a permutation-equivariant denoiser can only give every atom the same average prediction. A cation does not copy its anion, so there is nothing to align. |
| Feed each ion the model's current guess of the partner's final labels | The guess is computed from the same visible state, so it adds no information. It costs a second pass per step. |

## 6. A risk outside the exchange: masked noise

This is about the base model, not the exchange, but it decides what the
exchange can do.

- **Reported evidence favours the repo's noise over the plan's.** DeFoG
  compared starting states for graph flows, including marginal (labels drawn
  from training frequencies, as in this repo) and masking (a separate MASK
  class, as in the plan). Marginal was at least as good as the others
  everywhere except one synthetic dataset, and there the winner was a third
  variant (every label starts at its most common class), not masking (Qin et
  al. 2025, reported).
- **Plain masked diffusion matched the data badly in one molecular study.**
  On ZINC250K, three standard masked models scored 25.4 to 26.4 on Fréchet
  ChemNet distance (lower is better) and 0.001 on scaffold similarity,
  against 3.48 and 0.416 for DiGress (Seo et al. 2026, reported). Their
  validity was 100%; the damage was to how well samples resembled the data.
  The authors trace it to different molecules collapsing to the same partly
  masked state, "particularly pronounced in molecules with symmetric motifs".
  62% of IL cations and 58% of anions contain atoms that are symmetric to
  each other (measured, brief). Their fix, a learned noise schedule per
  element, reached 1.51 and 0.560. Their baseline is not this plan's model,
  so this is a warning, not a forecast.
- **The repo left MASK noise out for implementation reasons**, not empirical
  ones (see the docstring of
  [noise.py](../src/optimil2/model_primitive/noise.py)).
- **Interaction with the exchange.** Under masking a hidden atom has no
  identity, so atom-level attention has nothing to route by until labels are
  revealed (fact 1). Under marginal noise every atom carries a noisy label
  from the first step. Atom-level exchange is a more meaningful arm there.
- **What depends on masking.** The plan's charge-budget constraint, its
  spanning-tree feature and change 4.3 all assume a revealed label is final.
  Separate noise levels per ion do not: they work with any noise process
  (Campbell et al. 2024 fix one modality's time to generate the other).

Suggested check: as soon as a masked single-ion model samples at all, compare
it with the repo's marginal-noise model at equal training. Compare the valid
yield, and also how well samples match held-out ions (the size, ring and
family distributions the plan already lists), since that is where the
reported failure showed. If masking is clearly behind, switch the base. 4.1,
4.2 and 4.4 carry over unchanged.

## 7. What would be new

Not new, each with precedent: discrete flows on graphs, separate noise levels
per component, gated cross-attention, bottleneck fusion, attention pooling,
discrete guidance, masked models without a time input.

Published IL generators found in two search passes either generate the ions
separately or pair existing ions: two separate SMILES autoencoders plus a
melting-point model to choose pairs (ILGen-ion), link prediction on the
cation–anion graph (ILGen-overall), and separately encoded ions combined
into a pair representation (DualIonVAE; Beckner et al. 2020). None generates
both ions atom by atom with information passing between them. Not finding
one is not proof that none exists.

Claims the experiments above could support:

1. A measurement, in nats and on held-out ions, of how much one ion's graph
   informs the generation of the other, and of how narrow a channel carries
   it (4.1).
2. A popularity-corrected control for pairing during generation (4.2).

A claim they could not support: a new attention mechanism.

## 8. Order of work before Dec 10

As of this checkout there is no two-block model, masked process or training
script on any branch, and the deadline is Dec 10, 11:59 pm Pacific.

1. Decide masked or marginal noise (section 6). If masked, apply 4.3 from the
   start: it removes code.
2. Build B, then the width-1 exchange (4.1). Place it before the pair update
   (section 1). Add atom-level D only if time remains.
3. Add guidance to the sampler (4.2) once an interacting model samples.
4. Run the pairing readout (4.4) on whatever was trained. It needs minutes on
   a CPU.

Not this week: width 4, the discrete code, the contrastive loss, anything in
section 5.

## Sources

Fusion and pooling
- Nagrani et al. 2021, Attention Bottlenecks for Multimodal Fusion. [arXiv:2107.00135](https://arxiv.org/abs/2107.00135)
- Lee et al. 2019, Set Transformer. [PMLR 97](https://proceedings.mlr.press/v97/lee19d.html)
- Alayrac et al. 2022, Flamingo (zero-initialised gated cross-attention). [arXiv:2204.14198](https://arxiv.org/abs/2204.14198)

Guidance
- Nisonoff et al. 2025, Unlocking Guidance for Discrete State-Space Diffusion and Flow Models. [arXiv:2406.01572](https://arxiv.org/abs/2406.01572)
- Schiff et al. 2025, Simple Guidance Mechanisms for Discrete Diffusion Models. [arXiv:2412.10193](https://arxiv.org/abs/2412.10193)

Masked models and time
- Ou et al. 2025, Your Absorbing Discrete Diffusion Secretly Models the Conditional Distributions of Clean Data. [arXiv:2406.03736](https://arxiv.org/abs/2406.03736)
- Zheng et al. 2025, Masked Diffusion Models are Secretly Time-Agnostic Masked Models. [arXiv:2409.02908](https://arxiv.org/abs/2409.02908)
- Sahoo et al. 2024, Simple and Effective Masked Diffusion Language Models (time-input ablation). [arXiv:2406.07524](https://arxiv.org/abs/2406.07524)
- Campbell et al. 2024, Generative Flows on Discrete State-Spaces (separate times per modality). [arXiv:2402.04997](https://arxiv.org/abs/2402.04997)

Graph generation, noise and symmetry
- Qin et al. 2025, DeFoG. [arXiv:2410.04263](https://arxiv.org/abs/2410.04263)
- Seo et al. 2026, Learning Flexible Forward Trajectories for Masked Molecular Diffusion. [arXiv:2505.16790](https://arxiv.org/abs/2505.16790)
- Laabid et al. 2025, Equivariant Denoisers Cannot Copy Graphs. [arXiv:2405.17656](https://arxiv.org/abs/2405.17656)
- Lawrence et al. 2025, Improving Equivariant Networks with Probabilistic Symmetry Breaking. [arXiv:2503.21985](https://arxiv.org/abs/2503.21985)

Pairing
- Yi et al. 2019, Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations. [doi:10.1145/3298689.3346996](https://doi.org/10.1145/3298689.3346996)

Ionic-liquid generators
- ILGen-ion: [paper](https://doi.org/10.1039/D5SC08673F), [preprint](https://doi.org/10.26434/chemrxiv-2025-6b644)
- ILGen-overall: [paper](https://doi.org/10.1039/D5DD00282F)
- DualIonVAE: [paper](https://www.sciencedirect.com/science/article/pii/S1385894726095604)
- Beckner et al. 2020: [paper](https://doi.org/10.1021/acs.jpcb.0c05938)
