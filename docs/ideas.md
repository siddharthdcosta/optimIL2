# Ideas

Design ideas for the generator, written down 2026-11-26. Nothing here is
decided or implemented. For what data exists, see `data.md`; that is the only
plan the repo has committed to so far.

## The problem

We want a model that invents new ionic liquids: a cation (+) and an anion (−)
that together melt below 100 °C.

To invent molecules a model first has to learn what a valid molecule is: how
atoms bond, where a charge can sit. That normally takes hundreds of thousands
of examples. We have about 7,500 real ILs, built from about 3,200 distinct
cations and 500 distinct anions. Trained on those alone a model would mostly
memorise them or emit broken structures.

## Two stages

**Pretraining.** Train on the filtered PubChem ions (835k cations at +1,
364k anions at −1) to generate one ion at a time. The model picks up general
rules for charged molecules: how a positive nitrogen is bonded, what a
carboxylate or a sulfonate looks like. Most of these ions are charged
drug-like molecules rather than IL ions, which is acceptable here because the
aim is breadth.

**Fine-tuning.** Start from the pretrained weights and keep training on the
7,505 real ILs, shifting the model towards imidazolium, ammonium and
pyridinium cations and fluorinated, sulfonate and borate anions. Far less
data is needed now, since the basic chemistry is already in the weights.

### Why fine-tuning does not undo pretraining

Separate what the model *knows* from what it *generates*.

- What it **generates** does change, and should: it stops favouring drug-like
  ions and starts favouring IL ions. Losing the pretraining distribution is
  the point.
- What it **knows** mostly survives, because ILs obey the same chemistry.
  Nothing in IL training pushes the model to forget that carbon makes four
  bonds, so that knowledge is never overwritten.

The result generates like an IL model but knows chemistry like a model
trained on a million molecules.

The real risk is the amount of fine-tuning, not the fact of it:

| Fine-tuning | Result |
|---|---|
| Too little | still generates drug-like ions |
| About right | IL-style ions, new and valid |
| Too much | memorises the IL set, starts losing general chemistry (catastrophic forgetting) |

Usual controls: small learning rate, few epochs, stop when held-out results
stop improving. Note how small the fine-tuning set really is: if the model
generates single ions it is ~3,200 cations and ~500 anions, not 7,505 ILs.
500 anions is few enough that overdoing it is a real risk.

### Ways to combine the two datasets

1. **Sequential.** Pretrain, then fine-tune on ILs only. Simplest; the
   baseline.
2. **Mix pretraining data back in.** During fine-tuning make ~80% of each
   batch IL ions and ~20% PubChem ions, keeping general chemistry fresh.
   Cheap and common.
3. **An intermediate stage.** All PubChem ions → the IL-like PubChem slice
   (tens of thousands) → real ILs, so there is no jump from 1M to 3k.
4. **Freeze part of the model.** Lock early layers during fine-tuning, or add
   adapter layers (LoRA), protecting the general knowledge by construction.
5. **One run, with a source label.** Train on all the data at once, each
   molecule tagged `pubchem` or `IL`; ask for `IL` when generating. No
   sequential forgetting problem, and classifier-free guidance then lets you
   push from "IL-like" towards "very IL-like" with one setting. The same tag
   can later carry properties ("IL melting below 50 °C"), which is where the
   melting-point probe in `investigate/` leads.

Suggested order: build 1 first, to find out whether pretraining helps at all,
then try 5 and compare on held-out IL ions.

## Pairing the two ions

Pretraining only ever sees single ions, but an IL is a pair, so something has
to put them together.

**A. Generate separately, then pair.** One model emits cations, another
emits anions, and a third scores combinations. This is what ILGen-overall
does with link prediction. Simple, and pretraining carries straight over, but
the generator never knows what partner its ion will get. Data problem: we
know 7,505 pairs that work out of 1.64M possible pairings of the same ions.
The other 1.63M are not known to be bad, merely untested, so there are no
negative examples to learn from.

**B. Generate the pair in one go.** The output is both ions at once, one
structure with two disconnected fragments
(`C[n+]1ccn(C)c1.F[B-](F)(F)F`). Pretraining still transfers, since the
chemistry inside each ion is unchanged, and fine-tuning gets all 7,505 pairs
rather than the ~3,700 ions they decompose into. The model learns which ions
go together, but always emits both, so it cannot be asked to keep one ion
fixed.

**C. Generate one ion given the other.** The partner is an input. The most
useful mode in practice: there are only ~509 known anions, so "I want to use
TFSI, design a cation for it" is a real question. Works in both directions
with one model.

**Combining them: one model, partner optional.** Every training example is a
pair in which one ion may be absent.

| Training data | What the model sees |
|---|---|
| PubChem cation | cation, no anion |
| PubChem anion | anion, no cation |
| Real IL | cation and anion |

Pretraining is then just "pairs with the partner absent" over all 1.2M
PubChem ions; fine-tuning adds the real pairs, where the relationship between
the two ions is learned. At generation time you choose what to leave out:
nothing fixed → a whole new IL (B); anion fixed → design a cation (C); cation
fixed → design an anion; partner absent → a single ion. Training randomly
hides part of the input and generation fills in whatever is left out, which
is standard practice in image models (inpainting) and fits flow models like
FlowMol.

For a 3D model there is no literal "slot": absent simply means the partner's
atoms are not in the atom list, and fixed means they are present but held
constant while the other ion's atoms are generated. Each atom carries two
extra labels, which ion it belongs to and whether it is fixed. Pretraining is
then ordinary single-molecule training, exactly like FlowMol on GEOM-Drugs.

Practical notes:

- Start with 1:1 pairs only (one +1 cation, one −1 anion). Leave the 133
  ILGen entries with other ion ratios out for now.
- In 3D a pair also needs the two ions' positions relative to each other, and
  no such data is published. Starting point would be ions placed side by side,
  built with RDKit or a quick force-field optimisation.

Recommendation: the partner-optional model, with A as the fallback if that
proves too complex to get working first.

## Is the PubChem ion set the right pretraining data?

Defensible but not obviously right, and `data.md` records why: most of these
ions are drug-like molecules that happen to carry a charge. 74% of cations
and 60% of anions have no real IL ion above 0.3 similarity; they average 2.66
rings against 1.16 for real IL cations.

For it: pretraining is meant to teach general chemistry, not IL chemistry, so
volume and variety matter more than being on target — and the ILGen authors
used this same set for this same purpose. Against it: the gap between
pretraining and fine-tuning data is wide, which leaves more work to be done
from only ~3,700 ions.

Alternatives:

| Option | Size | Trade-off |
|---|---|---|
| Neutral molecule sets (GEOM-Drugs, QM9, ZINC, ChEMBL) | millions; GEOM-Drugs already 3D | teach nothing about charge, the defining feature of an IL |
| The IL-like PubChem slice | ~80k cations, ~47k anions at 0.4 similarity | much closer to target, still ~30× the real IL set |
| ILPE cations | 219k | already IL chemistry, but 228 ring frameworks and 82% tetraalkylammonium |
| Fragment assembly from known IL cores | n/a | no pretraining at all; limited to known chemistry |
| Staged: broad → IL-like → real | — | option 3 above |

The cheap decider is to compare the IL-like slice against the full pool as
pretraining data and see which fine-tunes better. That is a measurement, not
a judgement, and it needs a working model first.

### Measured: what the pool contains

From `investigate/pubchem_ion_pool.py`, run 2026-11-27 on the ±1 pool against
the ions of the cleaned real ILs (2,930 cations, 436 anions). Similarity is
Tanimoto on Morgan fingerprints; 0.7 or more counts as a close analogue, 0.4
as a loose relative. These numbers describe the data only. Whether
pretraining on it helps still needs a trained model.

Cations (834,945):

| Kind of charge | Share of pool | Share of real IL cations | Pool ions with a real IL cation at ≥ 0.4 |
|---|---|---|---|
| Protonated (remove H⁺ and a neutral molecule is left) | 48.3% | 15.9% | 3.1% |
| Aromatic N⁺ (imidazolium, pyridinium) | 19.1% | 51.9% | 21.9% |
| Quaternary ammonium | 15.9% | 23.6% | 18.1% |
| Iminium-type N⁺ | 8.1% | 3.2% | 1.5% |
| Phosphonium | 5.1% | 3.8% | 10.3% |
| Sulfonium | 1.9% | 1.5% | 8.3% |

(`data.md` gives 37.6% protonated; that counted protonated amines only, on a
sample of the unfiltered pool.)

- **Most of the pool is far from IL chemistry.** 9.4% of pool cations have a
  real IL cation at ≥ 0.4 (about 78k), 2.2% at ≥ 0.55 and 0.5% at ≥ 0.7.
  Pool cations average 2.2–3.0 rings (real: 1.15), and 49% of the protonated
  ones contain an amide (real: 2%).
- **IL chemistry is in there, though.** 55.2% of real IL cations have a close
  analogue in the pool and 8.2% are in it exactly. The permanent-charge half
  (418,512 ions) alone gives 49.5%; the protonated half alone gives 5.9%.
- **The pool adds information about unseen cations.** Of the 285 held-out
  validation cations, 53.3% have a close analogue among the training cations,
  55.1% in the pool, and 70.2% in either.
- **Leak.** 21 of the 285 held-out cations are in the pool exactly. They must
  be removed before pretraining, and any "IL-like" filter must be defined from
  the training cations only.
- **Limits set by the ILGen authors' filters.** The pool holds only C, N, O,
  S, P, F, Cl, Br and I, nothing above 38 heavy atoms and nothing above 17
  rotatable bonds. 4.6% of real IL cations have more rotatable bonds than
  that (long alkyl chains).

Anions (364,311):

- No borates at all, against 13.8% of real IL anions, because boron was
  filtered out of the pool. Sulfonyl imides are 0.9% (real: 4.1%), and 14.3%
  contain fluorine (real: 27.5%).
- 53.5% are carboxylates (real: 31.9%), mostly drug-like acids: about 2 rings
  per anion against 0.56 for real IL anions.
- 36.5% of real IL anions have a close analogue in the pool; 11.3% of pool
  anions have a real IL anion at ≥ 0.4.

Reading: PubChem is a reasonable source for cations, but this extraction of it
is about half protonated drug-like molecules and misses borates and long
chains. For anions it is a poor fit.

### Measured: what our own extraction of PubChem would give

From `investigate/pubchem_extract.py`, run 2026-11-27 on all 125,060,781
PubChem compounds (`CID-SMILES.gz`, 1.5 GB; the scan takes about 3 minutes).
No filter on element or size.

| | ILGen pool | Our own extraction |
|---|---|---|
| +1 cations | 834,945 | 1,431,082 |
| …with carbon and a permanent charge | 418,512 | 921,391 |
| …over 17 rotatable bonds | 0 | 190,658 |
| −1 anions | 364,311 | 537,733 (381,419 as their own compound) |
| …borates | 0 | 22,862 |
| Real IL cations found exactly (of 2,930) | 8.2% | 61.9% |
| Real IL anions found exactly (of 436) | 9.9% | 88.8% |
| Salts kept as cation–anion pairs | none | 374,986 with a carbon-containing cation |

Salts as pairs (compounds that are exactly one +1 ion and one −1 ion):

- 246,572 distinct pairs have a cation with a permanent charge: 176,024
  cations and 7,622 anions. These are registered compounds, so the cations
  are ones somebody has made or offered for sale, though PubChem does not
  guarantee that.
- 58% of them are chlorides, bromides or iodides, the usual starting salts
  from which ILs are made by swapping the anion. Next come BF₄⁻ (9,021),
  perchlorate, triflate, trifluoroacetate, tosylate, PF₆⁻ and NTf₂⁻ (2,355).
- 2,176 of the 6,851 real ILs (31.8%) are in PubChem as a salt.
- 211,327 pairs combine a permanent cation with an anion already used in real
  ILs. In 201,570 of them the cation is not among the real IL cations
  (166,005 distinct cations).
- Being a salt in PubChem says nothing about melting point. Most halide salts
  are solids.

Reading: our own extraction roughly doubles the permanent-charge cations,
brings back borates and long chains, and adds about 250k real pairs, which
the ion pool cannot give.

### Measured: what PubChem records besides the structure

From `investigate/pubchem_properties.py`, run 2026-11-27. "Salts" are the
247k above: an organic permanent-charge cation with a −1 anion.

| PubChem lists a measured... | Compounds in all of PubChem | Of which such salts |
|---|---|---|
| Melting point | 12,040 | 34 (6 below 100 °C) |
| Physical description | 98,411 | 220 |
| Density | 5,684 | 26 |
| Viscosity | 679 | 0 |

PubChem's measured properties come from toxicology and drug databases (HMDB,
HSDB, CAMEO, DrugBank), so the 34 are surfactants, dyes and drugs. BMIM
chloride has no melting point there. **PubChem gives no labels:** it cannot
say which of its salts are ionic liquids.

What it does record, on a random sample of 5,065 of the salts:

| Sign that the salt was made | Share of the sample |
|---|---|
| Named in a patent | 53% |
| Sold by a chemical vendor | 18% |
| Named in a paper | 14% |
| None of the three | 23% |

The same sample by how close the cation is to a known IL cation, and by
anion:

| Cation | Share |
|---|---|
| Is a known IL cation | 10% |
| Nearest known IL cation at 0.7 or more | 4% |
| Nearest at 0.5–0.7 | 12% |
| Nearest at 0.3–0.5 | 37% |
| Nearest below 0.3 | 37% |

Anions: 59% halide, 13% sulfonate or sulfate, 8% borate, 7% carboxylate, 1.3%
sulfonyl imide (NTf₂⁻ type).

Rough estimate, not a measurement: applying the liquid share measured for
each similarity group (first table of the next section) to these shares gives
about 19% of the salts melting below 100 °C, roughly 45,000. Two biases pull
in opposite directions. The PubChem salts hold far more halides than the
measured set (59% against 21%), which makes 19% too high. The measured set
over-represents solids among unfamiliar cations, which makes it too low.

Reading: PubChem is a source of structures, of real pairings, and of evidence
that a salt was made. Melting points have to come from somewhere else.

### Proposed: which PubChem ions to pretrain an ion model on

From `investigate/pubchem_ion_rules.py`, run 2026-11-28. Each rule was judged
by how many PubChem ions it removes and how many real IL ions it would remove.
Size limits are the size that 99% of the real IL ions stay within. Not built
yet, and whether pretraining on this set helps is untested.

Cations, rules applied in order:

| Rule | PubChem cations left | Real IL cations left (of 2,930) |
|---|---|---|
| Net charge +1 | 1,480,548 | 2,930 |
| Contains carbon | 1,479,058 | 2,928 |
| One clear charged atom | 1,446,051 | 2,926 |
| Only elements found in real ILs (C N O S P F Cl Br I B Al) | 1,418,967 | 2,926 |
| At most 38 heavy atoms | 1,112,636 | 2,898 |

What is left splits into two groups that should be treated differently:

| | Permanent charge | Protonated |
|---|---|---|
| PubChem cations | 629,310 | 483,326 |
| Share of real IL cations | 84% | 16% |
| Within 0.5 similarity of a known IL cation (sample of 5,000) | 8% | 1.5% |
| Below 0.3 similarity | 62% | 81% |
| Validation cations inside (must be removed) | 147 of 285 | 21 of 285 |

- **Permanent charge: take all 629,310.**
- **Protonated: take only those with at most 20 heavy atoms, 130,835.** Taken
  whole, protonated cations would be 43% of the set against 16% of real IL
  cations, and they are mostly drug molecules. Real protic IL cations are
  small (median 11 heavy atoms, 87% at most 20). The limit of 20 brings the
  share to 17%.
- **Remove the validation cations.** Our own extraction finds most real IL
  cations, so most held-out cations are in it. With the ILGen pool it was 21.
- That gives about 760k cations. A lower size limit is the cheapest way to
  shrink it if 3D compute is short: at most 30 heavy atoms leaves 469k
  permanent-charge cations and still covers 96% of the real ones; at most 25
  leaves 340k and covers 90%.

Anions, after the element rule and a limit of 34 heavy atoms (99% of real IL
anions). "Near" is within 0.5 similarity of a known IL anion and "unrelated"
is below 0.3, both on samples of 5,000:

| Set | Anions | Real IL anions in it (of 436) | Near a real IL anion | Unrelated |
|---|---|---|---|---|
| Every anion | 436,790 | 384 | 3.9%, about 17,000 | 64% |
| Every anion with at most 19 heavy atoms | 202,184 | 358 | 5.1%, about 10,000 | 56% |
| Seen in a salt with an organic cation | 13,282 | 288 | 14.5%, about 1,900 | 45% |
| Seen in a salt with a permanent-charge cation | 6,538 | 273 | 20.2%, about 1,300 | 37% |

- **Take all 436,790.** The first version of this proposal took only the
  13,282 that have served as a counter-ion. That set is more concentrated,
  but it drops about 15,000 of the 17,000 anions that are near a real IL
  anion, so it throws away most of the relevant ones as well. The full set is
  also no further from real IL anions (64% unrelated) than the
  permanent-charge cations are from real IL cations (62%), and those are
  taken whole.
- Keep "has served as a counter-ion" as a column, not a filter. With only 436
  real anions to fine-tune on, generated anions will stay closer to the
  pretraining set than generated cations will. If they come out looking like
  drug acids, give the counter-ion anions more weight.
- If 3D compute is short, lower the size limit as for cations: at most 25
  heavy atoms leaves 316k and covers 97% of real IL anions; at most 20 leaves
  221k and covers 92%.
- 201,372 PubChem salts have both a passing permanent-charge cation and a
  passing anion (141,884 distinct cations); 79,209 of them are not halides.

One model for both signs, not one per sign (a recommendation, untested):

- The model is told which sign to make. Chains, rings and bond geometry are
  the same chemistry in cations and anions, and anions have the least real
  data, so they gain the most from sharing.
- Unequal counts are handled by how batches are drawn (a fixed ratio of
  cations to anions), so they are not a reason to split.
- A model that handles both ions can later be given the partner ion as input
  and learn from the PubChem salts which ions go together. Two separate
  models cannot.
- ILGen-ion trains two separate models. Split ours as well if anion quality
  turns out worse than a dedicated anion model gives.

Still open: whether to keep everything or only the part near real ILs. Only
8% of the permanent-charge cations are within 0.5 of a known IL cation (about
52k); 62% are unrelated. That can only be settled by training on both and
comparing on the validation set.

## What "IL-like" means, and how far it can be trusted

An ionic liquid is defined by behaviour: a salt that melts below 100 °C.
"IL-like" in these notes means resemblance: an ion whose structure is similar
to the ions of known ILs. The second is only a stand-in for the first.

From `investigate/il_likeness_vs_melting.py`: 5,366 organic 1:1 salts with a
measured melting point (the two ILGen melting-point files), 41% of them
liquid below 100 °C.

| Cation | Salts | Melt below 100 °C |
|---|---|---|
| Is a known IL cation | 3,389 | 57% |
| New; nearest known IL cation at 0.7 or more | 66 | 58% |
| New; nearest at 0.5–0.7 | 237 | 27% |
| New; nearest at 0.3–0.5 | 749 | 13% |
| New; nearest below 0.3 | 925 | 8% |

| Kind of ion | Melt below 100 °C |
|---|---|
| Anion: sulfonyl imide (NTf₂⁻ type) | 86% |
| Anion: borate | 48% |
| Anion: halide | 31% |
| Anion: carboxylate | 27% |
| Anion: phenolate, alkoxide or enolate | 10% |
| Cation: phosphonium | 62% |
| Cation: quaternary ammonium | 54% |
| Cation: aromatic N⁺ | 50% |
| Cation: protonated | 24% |

- Resemblance raises the odds a lot (8% to 58%) but guarantees nothing: 43%
  of salts with a known IL cation are not liquid, and of the 2,206 "real ILs"
  with a measured melting point only 60% melt below 100 °C (22% below 25 °C).
- Liquids exist far from known IL chemistry: 172 measured liquids have a
  cation with no known IL cation at 0.5 or above.
- The kind of anion matters at least as much as resemblance.
- Caveat: these are the salts somebody chose to measure. Outside the IL
  literature that is mostly pharmaceutical salts, studied because they are
  solids, so the low shares for unfamiliar cations overstate the risk.

Straying from IL-like chemistry and still getting a liquid is the most
valuable outcome, since near-analogues of known ILs can be listed without a
generative model. The costs are lower odds, a melting-point predictor that is
least reliable exactly there, and harder synthesis. The physical causes of a
low melting point (large ions, spread-out charge, awkward shape, flexible
chains) do not depend on resemblance, and they can be computed from 3D
structures. That is an argument for 3D: it allows steering by those
quantities instead of by similarity to known ILs.

## Open decisions

- 2D (SMILES or graph) or 3D (atoms with coordinates, FlowMol-style). Our
  data has no 3D coordinates, so 3D means generating conformers first.
- Single ions, whole pairs, or partner-optional.
- Pretrain on all PubChem ions or only the IL-like slice.
- Which properties to condition on, melting point first.
- How to evaluate generated ILs.
