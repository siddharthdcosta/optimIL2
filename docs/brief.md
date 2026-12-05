# Project brief: a generative model for new ionic liquids

Written 2026-12-04 to hand to a reader with no knowledge of this project. It
describes the goal, the data, what has been measured, what has been built, and
the current plan, and ends with the questions we want answered.

Every number is marked by where it comes from:

- **measured**: we computed it on the data ourselves;
- **reported**: taken from a paper or dataset page, not checked by us;
- **estimate**: a guess from assumed costs, nothing has been timed.

Nothing has been trained yet, and no 3D structure has been generated yet.

## 1. What we want from you

Recommend a model architecture for this problem and justify it from the
structure of the data, in particular from the properties of the molecular
graphs in section 6 (size, sparsity, diameter, cycles, symmetry, ambiguous
charge placement, two disconnected components). We want to know why your
choice should perform best here, what it costs, and what could make it fail.
The specific questions are in section 12. Section 10 is our current plan.
Treat it as a proposal to attack, not as a decision.

## 2. Goal

Build a model that proposes new ionic liquids: salts that are liquid below
100 °C.

- **Ionic liquid (IL):** a salt, one cation (+) and one anion (−), with a
  melting point below 100 °C. Being an IL is a property of the pair, not of
  either ion.
- **New** means ions or pairs not in the known set, and ideally not just
  small edits of known ones.
- **Useful** means, in order: chemically valid ions with the right charge;
  ions that could be made; pairs that actually melt low.
- The long-term aim is to steer generation by properties, melting point
  first. No property conditioning exists yet.

Success has not been given a single number. Today the code scores samples on
validity, uniqueness, novelty, and whether a sample is one +1 ion plus one −1
ion (section 8). Part of what we ask is what to measure instead.

## 3. Background: what the ions look like

Kinds of cation among the 2,930 real IL cations (measured):

| Kind of charge | Example | Count | Share |
|---|---|---|---|
| Aromatic N⁺ | imidazolium, pyridinium | 1,522 | 51.9% |
| Quaternary ammonium (N⁺ with four carbons) | tetrabutylammonium | 692 | 23.6% |
| Protonated (removing H⁺ gives a neutral molecule) | ethylammonium | 465 | 15.9% |
| Phosphonium | trihexyltetradecylphosphonium | 111 | 3.8% |
| Iminium-type N⁺ (C=N⁺) | guanidinium | 93 | 3.2% |
| Sulfonium | | 45 | 1.5% |

Kinds of anion among the 436 real IL anions (measured): carboxylate 139,
sulfonate or sulfate 66, borate 60 (BF₄⁻ and relatives), other N⁻ 51
(dicyanamide, azolides), phenolate/alkoxide 35, phosphate 23, carbanion 18,
sulfonyl imide 18 (NTf₂⁻ type), fluorophosphate 5 (PF₆⁻), halide 3, other 12
(nitrate, perchlorate, chloroaluminate).

The usual explanation for a low melting point is physical: large ions, charge
spread over several atoms, awkward and flexible shapes that pack badly. None
of that is written in the bond graph directly. It shows up in 3D structure
and charge distribution.

## 4. Constraints

- **People:** a small team.
- **Compute:** a Mac (M4 Pro, 12 cores) and a cluster with up to 500 CPU
  cores. Whether GPUs are available, and how many, is not yet known. Assume
  a few GPUs at most.
- **Software:** Python 3.12, PyTorch, RDKit, PyTorch Geometric. Reference
  code such as FlowMol is read, not installed (it needs DGL and older
  versions).
- **Licences:** the ILGen data files have no licence, so they stay local.

## 5. Data

### 5.1 Real ionic liquids (the target distribution)

Source: `collected_ils.csv` from the ILGen project (Jelfs group, Imperial
College), built from the NIST ILThermo database plus literature. An entry is
there because a source called it an IL, not because its melting point was
checked.

After our cleaning (all measured):

| | Count |
|---|---|
| Source rows | 7,508 |
| Kept | 6,851 ILs |
| Distinct cations | 2,930 |
| Distinct anions | 436 |
| Train | 6,107 ILs (2,645 cations, 397 anions) |
| Validation | 744 ILs (285 cations, 186 anions) |

- Dropped: duplicates 224, rare atom types 176, not one +1 and one −1 ion
  131, over 56 heavy atoms 70, radicals 53, unparsable 3.
- The validation split holds out whole cations, so a validation cation never
  appears in training. Anions are not held out: there are too few.
- Elements: C, N, O, S, P, F, Cl, Br, I, B, Al, plus H.

The pairing is sparse and uneven (measured):

- 6,851 known pairs out of 1,277,480 possible pairings of the same ions
  (0.54%). The other pairs are untested, not known to fail, so there are no
  negative examples.
- 67% of cations appear with exactly one anion. The busiest cation has 133.
- Five anions account for 47% of all ILs (NTf₂⁻ 1,349, Br⁻ 1,029, BF₄⁻ 328,
  Cl⁻ 269, PF₆⁻ 234). 165 of the 436 anions are used once.

### 5.2 Melting points (the only labels)

From two ILGen files (measured):

| | Count |
|---|---|
| Organic 1:1 salts with a measured melting point | 5,366 |
| of which melting below 100 °C | 2,198 (41%) |
| of which melting below 25 °C | 719 |
| Real ILs (of the 6,851) with a melting point | 2,554 |
| of which below 100 °C | 1,651 |
| of which at or above 100 °C | 903 |
| Real ILs with no melting point in our files | 4,297 |

So 63% of the "real ILs" are unverified, and 35% of the verified ones are not
liquid below 100 °C.

### 5.3 PubChem (the pretraining source)

We read all 125,060,781 PubChem compounds (measured throughout):

- 1,480,548 distinct cations of charge +1 and 537,733 distinct anions of
  charge −1, alone or inside a salt record.
- 62% of real IL cations and 89% of real IL anions are in there exactly.
- 246,572 distinct salts pair an organic permanent-charge cation with a −1
  anion (176,024 distinct cations). 58% of them are halides.
- PubChem has almost no labels: a measured melting point for 34 of those
  salts. Its measured properties come from toxicology and drug databases.
- For a random sample of the salts, 53% are named in a patent, 18% are sold
  by a vendor, 14% are named in a paper, and 23% have none of these.

Proposed pretraining set. Each rule was chosen by how many PubChem ions it
removes against how many real IL ions it would remove:

| Rule for cations | PubChem cations left | Real IL cations left (of 2,930) |
|---|---|---|
| Net charge +1 | 1,480,548 | 2,930 |
| Contains carbon | 1,479,058 | 2,928 |
| One clear charged atom | 1,446,051 | 2,926 |
| Only elements found in real ILs | 1,418,967 | 2,926 |
| At most 38 heavy atoms (99% of real IL cations) | 1,112,636 | 2,898 |

- Of those, 629,310 have a permanent charge: all are kept.
- 483,326 are protonated, mostly drug molecules. Only those with at most 20
  heavy atoms are kept (130,835), which brings their share to 17%, close to
  the 16% among real IL cations.
- Anions: only elements found in real ILs and at most 34 heavy atoms, which
  leaves 436,790.
- Total: about 760k cations and 437k anions, about 1.2 million ions.
- 201,372 PubChem salts have both ions inside this set (141,884 distinct
  cations, 6,421 distinct anions; 79,209 are not halides).
- 166 of the 285 validation cations are in this set and must be removed
  before pretraining.

How far the pretraining set is from the target (measured on samples of
5,000; similarity is Tanimoto on Morgan fingerprints, radius 2, 2048 bits,
to the nearest known IL ion):

| | Permanent-charge cations | Anions |
|---|---|---|
| Is a known IL ion | 0.4% | 0.1% |
| Similarity 0.7 or more | 1.7% | 0.3% |
| 0.5–0.7 | 6.2% | 3.5% |
| 0.3–0.5 | 30.2% | 32.5% |
| Below 0.3 | 61.5% | 63.6% |

### 5.4 Other sources considered

- **ILGen PubChem ion pool** (834,945 cations, 364,311 anions after our ±1
  filter). The ILGen authors' own extraction. Nine elements only, at most 38
  heavy atoms, no borates, and it contains only 8% of real IL cations
  (measured). Superseded by our extraction.
- **IL Property Explorer** (Venkatraman et al. 2019): 8.3 million enumerated
  pairs, 219k cations from nine cation families times 38 anions, with
  predicted properties. Low variety: 228 ring frameworks, 82%
  tetraalkylammonium (measured). Predicted properties are rough.
- **NIST ILThermo:** measured properties for 2,746 pure ILs (melting point
  for 778). Not imported; needs name-to-structure conversion.

### 5.5 3D structures

No public 3D dataset of ionic liquids exists that has both variety and
relevance (reported, from the papers and dataset pages):

| Dataset | What it is | Limit for us |
|---|---|---|
| OMol25 (Meta, 2025) | Over 100 M DFT calculations, including clusters cut from simulated ionic liquids | About 13 IL cations and 28 anions |
| IL ion-pair set (2026, Zenodo) | Over 14,000 DFT-relaxed geometries, 55 cations × 9 anions | Small; a test set |
| Cambridge Structural Database | 1.43 M measured crystal structures | Licence; crystal, not liquid |
| PubChem3D | Force-field conformers | Has one for 60% of cations and 65% of anions (measured on 400 each), none for salts |
| GEOM-Drugs | 243,480 molecules, 5.74 M conformers | Neutral drug-like molecules |

So we would compute structures ourselves. Plan and cost on 500 cores, all
estimates (assuming 1 s per force-field relaxation and 30 s per xTB
relaxation, which could be off 2–3× either way):

| Job | Method | Time on 500 cores |
|---|---|---|
| 1.2 M PubChem ions | RDKit starting shapes, GFN-FF relaxation, keep up to 5 per ion | about 7 hours |
| Same, refined | GFN2-xTB on the best 3 per ion | about 2.5 days more |
| 3,366 real IL ions | Full CREST conformer search | 8–35 hours |
| 6,851 real IL pairs | Place the anion around the cation, relax with xTB | about 4 hours |

A 2026 paper reports that GFN1-xTB overestimates how strongly IL ions bind,
by about 0.43 eV against DFT (reported). Neural-network potentials trained on
OMol25 (Meta's UMA) are a possible better energy model; we have not tested
them.

## 6. The molecular graphs, as graphs

Heavy-atom graph: atoms are nodes, bonds are edges, hydrogens left out.
"PubChem" columns are random samples of 20,000 from the proposed pretraining
set. Entries with four numbers are median / 90th percentile / 99th percentile
/ largest. All measured (`investigate/graph_statistics.py`).

| | Real IL cations | Real IL anions | PubChem cations | PubChem anions |
|---|---|---|---|---|
| Ions | 2,930 | 436 | 20,000 | 20,000 |
| Heavy atoms | 14 / 25 / 38 / 53 | 10 / 19 / 34 / 43 | 22 / 34 / 38 / 38 | 20 / 30 / 34 / 34 |
| All atoms, hydrogens included | 34 / 62 / 98 / 136 | 16 / 32 / 62 / 94 | 43 / 68 / 92 / 113 | 35 / 55 / 73 / 101 |
| Mean neighbours per atom | 1.99 | 1.86 | 2.11 | 2.06 |
| Ions with an atom of 4 or more neighbours | 33% | 46% | 46% | 42% |
| Diameter in bonds | 9 / 16 / 26 / 40 | 5 / 10 / 18 / 38 | 11 / 17 / 26 / 35 | 10 / 16 / 22 / 33 |
| Ions with no ring (trees) | 23% | 56% | 11% | 14% |
| Rings | 1 / 2 / 4 / 10 | 0 / 1 / 4 / 4 | 2 / 5 / 7 / 13 | 2 / 4 / 5 / 9 |
| Ions with fused rings | 9% | 7% | 40% | 29% |
| Mean share of atoms in a ring | 0.39 | 0.28 | 0.55 | 0.47 |
| Ions where some atom has a twin | 62% | 58% | 74% | 67% |
| Mean share of atoms with a twin | 0.24 | 0.31 | 0.23 | 0.19 |
| Charge can be drawn on another atom | 49% | 76% | 23% | 78% |

A real IL pair has 22 / 48 / 56 heavy atoms (median / 99% / largest) and
42 / 119 / 157 atoms with hydrogens.

What these mean:

- **Twin:** an atom the labelled graph cannot tell apart from another one
  (the four F of BF₄⁻, the four butyl chains of tetrabutylammonium).
- **Charge can be drawn on another atom:** the formal charge sits on one atom
  in the SMILES, but the same ion can be drawn with it elsewhere (the two N
  of an imidazolium, the two O of a carboxylate). This is a lower bound: it
  misses NTf₂⁻, whose charge spreads onto its oxygens.
- A consequence already visible in the data: the EMIM cation appears twice
  among the five most common cations, as two different graphs, one per
  nitrogen carrying the plus. 1,320 of the 6,851 ILs have the same atoms and
  connections as another IL once charges and bond orders are ignored, which
  is an upper bound on such duplicates.
- **An IL is one graph with two connected components and no edge between
  them.**
- **Long chains are typical:** diameters up to 26 for 99% of cations, 40 at
  most (tetradecyl and longer alkyl chains).
- **Unusual valences occur:** B⁻ and P⁻ with four and six neighbours,
  S with four to six bonds, Cl in perchlorate.
- **Pretraining and target differ in shape:** PubChem cations are larger
  (median 22 heavy atoms against 14) and far more cyclic (40% with fused
  rings against 9%).

## 7. What "IL-like" means, and how far it predicts melting

"IL-like" in this project means resemblance to known IL ions. Among the 5,366
salts with a measured melting point (measured):

| Cation | Salts | Melt below 100 °C |
|---|---|---|
| Is a known IL cation | 3,389 | 57% |
| New, nearest known IL cation at 0.7 or more | 66 | 58% |
| New, nearest at 0.5–0.7 | 237 | 27% |
| New, nearest at 0.3–0.5 | 749 | 13% |
| New, nearest below 0.3 | 925 | 8% |

By kind of anion: sulfonyl imide 86%, other N⁻ 59%, carbanion 59%, borate
48%, fluorophosphate 45%, sulfonate 42%, halide 31%, carboxylate 27%,
phenolate 10%. By kind of cation: phosphonium 62%, quaternary ammonium 54%,
aromatic N⁺ 50%, iminium 43%, sulfonium 36%, protonated 24%.

Caveat: this is selection-biased. Salts outside the IL literature are mostly
pharmaceutical salts, which are studied because they are solids.

## 8. What exists in the code

All of this is 2D and untrained. There is no training loop.

- **Data pipeline:** cleaning and the train/validation split described in
  5.1. Every representation is built from the same molecules and split.
- **Graph representation:** one IL is one dense graph padded to 56 atom
  slots. Node class is the combined (element, formal charge), 22 classes such
  as `C`, `N+`, `O-`, `B-`, plus EMPTY. Edge class is none, single, double or
  triple (Kekulé; no aromatic class). Hydrogens are implicit. Stereochemistry
  is dropped. About 60% of slots are EMPTY and 98.6% of slot pairs are
  NO_BOND.
- **Graph model:** discrete diffusion after DiGress (Vignac et al. 2023),
  with marginal transitions, a cosine schedule and 500 steps. The denoiser is
  a small dense graph transformer, 1.32 M parameters: one vector per atom
  slot and one per slot pair, attention between all slots biased by the pair
  vectors. No positional encoding, and none of DiGress's extra input features
  (ring counts, spectral features, valency).
- **String baseline:** the same diffusion on SMILES characters with a
  bidirectional transformer, 1.27 M parameters. It exists to isolate the
  effect of the representation.
- **Evaluation:** validity (RDKit parses it, net charge 0), uniqueness,
  novelty against the training set, and "ion pair" (exactly one +1 ion and
  one −1 ion, no radicals). All computed on SMILES, so any model is scored
  the same way.

## 9. Prior work we know of

- **ILGen (Digital Discovery, 2026):** a SMILES VAE generates ILs, a
  classifier removes those predicted to melt above 100 °C, and molecular
  dynamics checked 20 candidates, 18 of which melted below 100 °C
  (reported). The ILGen project also proposes new pairings of known ions by
  link prediction on the cation–anion graph, giving 261,670 pairs.
- **ILGen-ion (Chemical Science, 2026):** from its code. A linear "ion
  scorer" on 2D descriptors separates real IL ions from PubChem ions. Two
  separate SMILES VAEs, one for cations and one for anions, are trained on
  PubChem ions with the scorer's label as a condition. Generated ions are
  filtered, every cation is paired with every anion, and pairs are ranked by
  a melting-point regressor. The generators never train on real IL ions as
  targets.
- **Beckner et al. (2020):** a VAE pretrained on general molecules and
  fine-tuned on ILs (reported).
- **FlowMol3 (Dunn and Koes, 2025):** flow matching for 3D molecules, the
  starting point we first looked at. Positions are continuous; atom type,
  formal charge and bond order are discrete. The network is message passing
  with geometric vector perceptrons on a fully connected graph with explicit
  hydrogens. It has an attention option, turned off in the released
  configuration. About 6 M parameters (inferred from ratios in the paper).
  Trained on GEOM-Drugs for 20 epochs on 4 L40 GPUs in 4–5 days (reported).
  Its element list has no boron or aluminium; 11% of the source ILs contain
  an element it lacks (measured).
- **SemlaFlow (Irwin et al., 2024):** flow matching for 3D molecules with an
  E(3)-equivariant architecture built on attention. About 22 M parameters,
  trained on GEOM-Drugs for 200 epochs on one A100 (reported). Two later
  papers that retrain SemlaFlow-based models report 155 and about 200
  GPU-hours (reported).
- Megalodon, ADiT and TABASCO are transformer-based 3D generators that
  FlowMol3 compares itself with. We have not studied them.

A quick search found no 3D generative model for charged ions or ionic
liquids, and no public 3D conformer set for ions. That was one search, not a
literature review.

## 10. Current plan (a proposal, nothing built)

1. **Extract** the pretraining set of section 5.3 from PubChem, with the
   validation cations removed.
2. **Compute 3D structures** as in section 5.5.
3. **Pretrain one 3D generative model on single ions**, cations and anions
   together. The model is told which sign to make, and batches are drawn at a
   fixed ratio of cations to anions.
4. **Fine-tune on the real IL ions**, 2,645 training cations and 397 anions.
5. **Baseline:** the same model trained on real ILs only, to learn whether
   pretraining helps at all.
6. **Later:** give the model the partner ion as an optional input, so that
   one model can make a single ion, an ion for a given partner, or a whole
   pair. The 201k PubChem salts and the 6,851 real pairs would train that.
   Then condition on melting point.

Why 3D is the current leaning: the physical causes of low melting are
geometric, 3D lets us steer by them instead of by resemblance to known ILs,
and ions in a pair interact through space, not through bonds. The cost is
that all structures must be computed first, and the 2D models that exist
would not carry over.

## 11. Open decisions

- 2D graph or 3D. Leaning 3D, not settled.
- Which architecture.
- One model for both signs, or one per sign.
- How to represent charge when its position is ambiguous.
- Explicit or implicit hydrogens.
- Whether to pretrain on everything or only on the part near real ILs. Only
  8% of the pretraining cations are within 0.5 similarity of a known IL
  cation.
- How pairing is modelled: generate ions separately and score pairings,
  generate the pair jointly, or generate one ion given the other.
- What to measure.

## 12. Questions

Please tie each answer to the numbers above, say what you are assuming, and
rank the options instead of listing them.

1. **Architecture.** Which architecture would you use for the ion generator,
   and which would you rule out? Consider at least: message passing on the
   bond graph; a dense graph transformer as in section 8; equivariant message
   passing (FlowMol-style); equivariant attention (SemlaFlow-style); a plain
   transformer on atoms with coordinates as features and no built-in
   equivariance (ADiT-style).
2. **Graph-theoretic justification.** Justify the choice from section 6:
   - sparse graphs with mean degree 2, but diameters of 16 to 40, where
     local message passing needs many layers and long-range signal is
     squeezed through few edges;
   - 23% of cations and 56% of anions are trees, the rest have few rings,
     while the pretraining set is 40% fused-ring: how much does the ability
     to count and close cycles matter, given what local message passing can
     and cannot distinguish;
   - twins in about 60% of ions: a network that treats atoms alike gives
     twins identical outputs, yet a generator must sometimes make them
     different;
   - an IL is a graph of two components with no edge between them.
3. **Charge.** For half the cations and most anions the formal charge can be
   drawn on more than one atom, and the same ion then enters the data as
   different graphs. How should charge be represented so the target is well
   defined? Options we see: a canonical choice of form, a charge per
   connected component instead of per atom, fractional charges, or predicting
   the skeleton and assigning charges afterwards.
4. **2D or 3D.** Given 1.2 M pretraining ions, about 3,000 fine-tuning ions,
   computed (not measured) geometries, and the compute in section 4, is 3D
   the right call? What would 3D have to deliver to justify its cost, and
   what is the cheapest experiment that would show it?
5. **Generative framework.** Discrete diffusion, flow matching with discrete
   and continuous parts, or autoregressive generation: which fits, and why?
   How should the number of atoms be chosen?
6. **Hydrogens.** Explicit hydrogens roughly double the atom count (cations:
   median 34 atoms, 99% under 98) and attention over all pairs costs atoms
   squared. Are they worth it?
7. **Pretraining and fine-tuning.** The pretraining set is larger, more
   cyclic and mostly unrelated to the target, and the fine-tuning set is
   tiny, especially for anions (397). How would you get the most out of
   pretraining: sequential fine-tuning, mixing, a source label with guidance,
   adapters, or a learned "IL-likeness" condition as ILGen-ion uses?
8. **Pairing.** The known pairs are a bipartite graph that is 0.54% filled,
   with no negatives, where five anions cover 47% of the pairs. How should
   pairing be modelled, and when in the project?
9. **Conditioning on melting point.** There are 5,366 labelled salts, 41%
   liquid, biased as described in section 7. What is a sound way to use them?
10. **Evaluation.** What should "performance" mean here, beyond validity,
    uniqueness and novelty? What would convince a reviewer that pretraining
    helped and that the generated ions are worth making?
11. **Size and cost.** What model size and training budget would you plan
    for, given the published costs in section 9?
12. **Risks.** What is most likely to go wrong with your recommendation, and
    what would you check first?

## 13. What is not known

- Whether pretraining on PubChem ions helps at all.
- Whether force-field or xTB geometries are good enough to train on.
- Every compute time above.
- Whether GPUs are available.
- How many of the PubChem salts melt below 100 °C. A rough extrapolation
  gives about 19%; nobody has measured it.
