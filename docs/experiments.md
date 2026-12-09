# Experiments for the article

What is trained, what is compared, and which numbers are reported. Written
2026-12-08. Nothing here has been run yet; `docs/model_results.md` holds the
earlier pilot runs, which used the NIST and CEMP ILs and are not comparable.

All runs use the ILGen collection (`--source ilgen`): 6,041 training salts,
798 held out with cations no training salt has.

## Training ablations

### 1. How should the two ions exchange information?

One ablation with three variants. Every ion has a super node in all three: one
extra node that attends to every atom of its ion, and that every atom attends
to, in every layer of self-attention. The variants differ only in what crosses
between the ions in the last two layers, so all three share one pretrained
backbone.

| Variant | What crosses between the ions | Flags | Comparison |
|---|---|---|---|
| A. No exchange | nothing about the partner | `--exchange none` | baseline |
| B. Super-node exchange | the partner's super node, added to every atom | `--exchange vector --exchange-pool super` | B against A: does partner information help at all? |
| C. Atom-level cross-attention | every atom attends over the partner's atoms | `--exchange atoms` | C against B: does atom-level access help beyond one summary? |

The earlier exchange that averaged the partner's atom vectors
(`--exchange-pool mean`) is not part of the article. It stays in the code.

### 2. Do explicit graph features help?

One named feature: the spanning-tree feature, which tells a pair of atoms
whether a bond between them is needed to keep the ion in one piece. The
feature is on by default, so the ablation removes it.

| Variant | Difference from B | Flags |
|---|---|---|
| D. B without the tree feature | `--no-tree-feature` from pretraining on | needs its own backbone |

Degree and valence inputs stay in both. A–C come before D if time is short.

### Runs

Backbone: 8 layers, 8 heads, pair pooling (the best measured in the pilot).

```bash
S="--source ilgen"
# single-ion pretraining: one backbone for A, B and C, one for D
python scripts/model/train/pre_lone_ions.py $S --name ions      --layers 8 --heads 8 --pair-pooling --super-node
python scripts/model/train/pre_lone_ions.py $S --name ions_notree --layers 8 --heads 8 --pair-pooling --super-node --no-tree-feature

# PubChem salts, then the real ILs, per variant
python scripts/model/train/pre_pairs.py --start ions --name pairs_A --exchange none
python scripts/model/train/pre_pairs.py --start ions --name pairs_B --exchange vector --exchange-pool super
python scripts/model/train/pre_pairs.py --start ions --name pairs_C --exchange atoms
python scripts/model/train/pre_pairs.py --start ions_notree --name pairs_D --exchange vector --exchange-pool super

for V in A B C D; do for SEED in 0 1 2; do
  python scripts/model/train/il_finetune.py $S --start pairs_$V --name il_${V}_s$SEED --seed $SEED
done; done
```

Each run writes to `data/model/<name>_<key>/`. Seeds differ only in the IL
stage: 2 pretraining runs, 4 pair runs, 12 IL runs.

## Inference experiments

No retraining. Both are run on every IL-stage checkpoint.

### 1. Generate both ions from scratch

```bash
python scripts/evaluation/generation.py $S --name il_A_s0 --draws 1000
```

The same 1,000 size pairs, seed and sampler settings for every variant.
Invalid draws count.

### 2. Swap the partner on held-out salts

```bash
python scripts/evaluation/denoising.py $S --name il_A_s0
```

One ion of each held-out salt is partly hidden (25%, 50%, 75% of its labels)
and scored three times on the same hidden labels: with its true partner in
view, with a substitute of the same sign and size, and with the partner
hidden. Both directions. Variant A is the built-in check: its three scores
must be identical.

## What the article reports

Per variant, mean and spread over the three seeds.

| Number | From | What it shows |
|---|---|---|
| Atom cross-entropy and bond F1 against the share hidden, partner hidden | experiment 2 | how well the model fills in an ion on its own |
| The same with the true partner in view | experiment 2 | how well it does with the partner |
| Partner benefit: swapped minus true atom cross-entropy, with its standard error, per sign | experiment 2 | whether the model uses the partner's identity; exactly 0 for A |
| Valid pairs out of 1,000 draws | experiment 1 | whether what it generates are salts |
| Distinct valid pairs | experiment 1 | variety |
| New polyatomic cations and anions | experiment 1 | whether it invents ions or recombines known ones |

Figures: the curves against the share hidden, one line per variant; the
partner benefit against the share hidden, per sign; the similarity of new
generated ions to their nearest training ion beside the real held-out ions.

In the supplement: bond precision and recall, bond type accuracy, the failure
reasons of invalid draws, the five-way novelty split, validity with the three
sampler rules, and the validation loss curves of the IL stage.
