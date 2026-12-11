# Experiments for the article

What is trained, what is compared, and which numbers are reported. Written
2026-12-08. The results are in `docs/experiment_results.md`;
`docs/model_results.md` holds the earlier pilot runs, which used the NIST and
CEMP ILs and are not comparable.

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

Backbone: 8 layers, 8 heads, atom width 256, pair width 128, pair pooling and
the super node: 6,273,578 parameters. Heads at adapter width 16: 399,620 for A,
B and D, and 268,932 for C, whose attention is narrower than the projection
the vector exchange uses.

The backbone trains in both pretraining stages and is frozen on the real ILs,
where only the heads train.

| Stage | Settings beyond the defaults |
|---|---|
| Single ions | the backbone flags above |
| PubChem salts | `--no-freeze-backbone --pairs 200000 --batch-size 128 --steps 20000 --eval-every 1000` |
| Real ILs | `--freeze-backbone --lr 1e-4` (the heads train at ten times that) |

The pair stage is given 200,000 of the 200,737 filtered PubChem salts. Its
batch is halved and its steps doubled against the defaults so that it fits a
24 GB GPU.

On Sherlock everything is submitted by one script:

```bash
bash jobs/launch_ablations.sh
```

It submits 2 pretraining jobs (`ions`, `ions_notree`), then for each variant
and seed a pair job and an IL job (`pairs_B_s0`, `il_B_s0`, ...), each waiting
on the one before it. Seeds 0 and 1 run as soon as their backbone is done.
Seed 2 waits until every seed-0 and seed-1 IL job has ended, so it only uses
time that is left; its job ids are in `logs/ablations_seed2.txt`. The seed
changes from the pair stage on. Each pretraining job ends with the generation
evaluation of its backbone, and each IL job with both evaluations, so a
finished run folder `data/runs/<name>_<key>/` holds everything measured on it.

## Inference experiments

No retraining. Both are run on every IL-stage checkpoint.

### 1. Generate both ions from scratch

```bash
python scripts/evaluation/generation.py --source ilgen --name il_A_s0 --draws 5000
```

The same 5,000 size pairs, seed and sampler settings for every variant.
Invalid draws count.

### 2. Swap the partner on held-out salts

```bash
python scripts/evaluation/denoising.py --source ilgen --name il_A_s0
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
| Valid pairs out of 5,000 draws | experiment 1 | whether what it generates are salts |
| Distinct valid pairs | experiment 1 | variety |
| New polyatomic cations and anions | experiment 1 | whether it invents ions or recombines known ones |

Figures: the curves against the share hidden, one line per variant; the
partner benefit against the share hidden, per sign; the similarity of new
generated ions to their nearest training ion beside the real held-out ions.

In the supplement: bond precision and recall, bond type accuracy, the failure
reasons of invalid draws, the five-way novelty split, validity with the three
sampler rules, and the validation loss curves of the IL stage.
