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

## Open decisions

- 2D (SMILES or graph) or 3D (atoms with coordinates, FlowMol-style). Our
  data has no 3D coordinates, so 3D means generating conformers first.
- Single ions, whole pairs, or partner-optional.
- Pretrain on all PubChem ions or only the IL-like slice.
- Which properties to condition on, melting point first.
- How to evaluate generated ILs.
