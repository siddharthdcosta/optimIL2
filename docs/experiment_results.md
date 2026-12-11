# Results of the article experiments

Results of the runs planned in `docs/experiments.md`, measured on Sherlock on
2026-12-09 and 2026-12-10. Every number comes from the JSON files in the run
folders `data/runs/<name>_<key>/` (`result.json`, `eval/generation.json`,
`eval/denoising.json`). `docs/model_results.md` holds the earlier pilot runs on
the NIST and CEMP ILs, which are not comparable.

Values written `a ± b` are the mean and the standard deviation over three
seeds (0, 1, 2). The seed changes from the pair stage on.

## What was run

| Variant | What crosses between the ions | Trained head parameters |
|---|---|---|
| A | nothing | 399,620 |
| B | the partner's super node, added to every atom | 399,620 |
| C | every atom attends over the partner's atoms | 268,932 |
| D | as B, without the spanning-tree feature from pretraining on | 399,620 |

All 26 jobs completed: 2 single-ion pretraining runs (`ions` for A–C,
`ions_notree` for D; 60,000 steps, 12.5 h and 11.2 h on a 32 GB V100), 12 pair
runs on PubChem salts (20,000 steps; 0.4 to 4.1 h depending on the GPU), and
12 runs on the ILGen ILs with the backbone frozen (6,000 steps), each followed
by both evaluations. A pair run is given 200,000 of the 200,737 filtered
PubChem salts and holds out the salts of 5% of their cations, which leaves
about 190,000 to train on (189,921 to 190,295, by seed). The single-ion runs
train on 1,215,692 PubChem ions.

Data: 6,041 ILGen training salts and 798 held-out salts. The held-out salts
contain 278 cations and 51 anions that no training salt has.

## Validation loss

Lower is better. The pair-stage loss is on PubChem salts whose cations were
held out; the IL-stage loss is on the 798 held-out ILs.

| Variant | Pair stage | IL stage |
|---|---|---|
| A | 0.5603 ± 0.0004 | 0.5454 ± 0.0003 |
| B | 0.5404 ± 0.0007 | 0.5335 ± 0.0003 |
| C | 0.5518 ± 0.0012 | 0.5646 ± 0.0024 |
| D | 0.5376 ± 0.0006 | 0.5301 ± 0.0008 |

The single-ion backbones reached 0.6112 (`ions`) and 0.6095 (`ions_notree`).

- B is 0.012 below A on the ILs: about 2%, and 40 times the spread between seeds.
- C is better than A on PubChem salts and worse than A on the ILs.
- D is 0.003 below B. Removing the tree feature did not hurt.

## Experiment 2: filling in a partly hidden ion of a held-out IL

One ion of each held-out salt has 25%, 50% or 75% of its labels hidden; the
partner is in view. Atom cross-entropy is in nats per hidden atom label. Bond
F1 counts a hidden pair of atoms as positive when it holds a bond.

### Cations

| Variant | Atom CE, 25% | Atom CE, 50% | Atom CE, 75% | Bond F1, 25% | Bond F1, 50% | Bond F1, 75% |
|---|---|---|---|---|---|---|
| A | 0.210 ± 0.001 | 0.421 ± 0.001 | 0.613 ± 0.000 | 0.693 ± 0.001 | 0.310 ± 0.004 | 0.041 ± 0.001 |
| B | 0.203 ± 0.001 | 0.410 ± 0.002 | 0.597 ± 0.000 | 0.692 ± 0.002 | 0.314 ± 0.002 | 0.048 ± 0.002 |
| C | 0.236 ± 0.001 | 0.442 ± 0.003 | 0.612 ± 0.002 | 0.636 ± 0.005 | 0.256 ± 0.005 | 0.028 ± 0.004 |
| D | 0.202 ± 0.002 | 0.406 ± 0.002 | 0.595 ± 0.001 | 0.694 ± 0.003 | 0.312 ± 0.003 | 0.045 ± 0.003 |

### Anions

| Variant | Atom CE, 25% | Atom CE, 50% | Atom CE, 75% | Bond F1, 25% | Bond F1, 50% | Bond F1, 75% |
|---|---|---|---|---|---|---|
| A | 0.154 ± 0.001 | 0.438 ± 0.003 | 0.939 ± 0.001 | 0.888 ± 0.001 | 0.645 ± 0.002 | 0.268 ± 0.001 |
| B | 0.150 ± 0.003 | 0.429 ± 0.002 | 0.920 ± 0.003 | 0.886 ± 0.001 | 0.643 ± 0.001 | 0.268 ± 0.001 |
| C | 0.193 ± 0.009 | 0.509 ± 0.010 | 1.014 ± 0.005 | 0.868 ± 0.007 | 0.605 ± 0.008 | 0.239 ± 0.003 |
| D | 0.139 ± 0.002 | 0.413 ± 0.003 | 0.911 ± 0.003 | 0.891 ± 0.001 | 0.651 ± 0.001 | 0.268 ± 0.002 |

Bond F1 falls steeply with the share hidden because recall does: at 75%
hidden, precision on cation bonds is still about 0.61 while recall is about
0.02. The model rarely commits to a bond when most of the ion is unknown.

### What the partner is worth

The same hidden labels are scored three times: with the true partner, with a
substitute of the same sign, size and frequency, and with the partner hidden.
The table gives the increase in atom cross-entropy over the true partner. The
bracket is the standard error over the scored salts (757 for cations, 779 for
anions), averaged over the seeds; it is the uncertainty that matters for
whether the effect is zero.

| Variant, ion | Share hidden | Atom CE with true partner | Wrong partner costs | No partner costs |
|---|---|---|---|---|
| B, cation | 25% | 0.203 | +0.022 (0.005) | +0.006 (0.002) |
| B, cation | 50% | 0.410 | +0.034 (0.006) | +0.008 (0.002) |
| B, cation | 75% | 0.597 | +0.042 (0.007) | +0.009 (0.003) |
| B, anion | 25% | 0.150 | +0.017 (0.008) | +0.005 (0.003) |
| B, anion | 50% | 0.429 | +0.030 (0.010) | +0.014 (0.006) |
| B, anion | 75% | 0.920 | +0.045 (0.014) | +0.023 (0.009) |
| C, cation | 25% | 0.236 | +0.012 (0.004) | +0.004 (0.002) |
| C, cation | 50% | 0.442 | +0.021 (0.005) | +0.006 (0.002) |
| C, cation | 75% | 0.612 | +0.022 (0.005) | +0.006 (0.002) |
| C, anion | 25% | 0.193 | +0.006 (0.003) | +0.002 (0.002) |
| C, anion | 50% | 0.509 | +0.013 (0.004) | +0.007 (0.003) |
| C, anion | 75% | 1.014 | +0.018 (0.006) | +0.011 (0.004) |
| D, cation | 25% | 0.202 | +0.024 (0.005) | +0.008 (0.002) |
| D, cation | 50% | 0.406 | +0.034 (0.007) | +0.007 (0.002) |
| D, cation | 75% | 0.595 | +0.043 (0.008) | +0.010 (0.002) |
| D, anion | 25% | 0.139 | +0.023 (0.009) | +0.007 (0.004) |
| D, anion | 50% | 0.413 | +0.036 (0.011) | +0.016 (0.006) |
| D, anion | 75% | 0.911 | +0.052 (0.016) | +0.026 (0.009) |

- Variant A scores exactly 0 in every cell, as it must: nothing crosses
  between its ions. This is the check that the comparison is fair.
- The effect is not noise: the cost of a wrong partner is 2 to 6 standard
  errors from zero in every cell of B and D and grows with the share hidden.
- The true partner is worth little. Seeing it instead of nothing improves atom
  prediction by 2% to 3%. A wrong partner costs 2 to 5 times as much as no
  partner, so much of the measured effect is the model being misled by a
  mismatched partner.
- Per label, the effect is in atom types: bond cross-entropy changes by
  about 0.002 or less in every cell. Per ion the many bond labels add up
  (see "The model's benefit in the same unit").
- C uses the partner about half as much as B.

Not yet measured: how predictable one ion of an IL is from the other in the
data itself. If IL collections are close to a grid of cations crossed with
anions, a small benefit is the most any model could show.

## Experiment 1: generating both ions from nothing

5,000 draws per checkpoint, same sizes, seed and sampler settings throughout,
64 sampler steps, all three sampler rules off. Invalid draws count. A pair is
valid when both ions are one connected piece with allowed valences and the
right charge; this says nothing about stability or melting point.

| Model | Valid pairs | Distinct valid pairs | New polyatomic cations | New polyatomic anions |
|---|---|---|---|---|
| `ions` (backbone only) | 3,937 | 3,937 | 3,921 | 3,091 |
| `ions_notree` (backbone only) | 3,843 | 3,843 | 3,832 | 3,090 |
| A | 3,479 ± 42 | 3,456 ± 41 | 2,899 ± 50 | 1,240 ± 25 |
| B | 3,297 ± 48 | 3,283 ± 48 | 2,755 ± 48 | 1,132 ± 44 |
| C | 3,161 ± 93 | 3,156 ± 94 | 2,843 ± 74 | 1,396 ± 75 |
| D | 3,361 ± 47 | 3,342 ± 52 | 2,777 ± 39 | 1,131 ± 14 |

"New" means absent from the IL training salts.

### How the distinct valid pairs are new

| Variant | Training pair | Known ions, new pairing | New cation only | New anion only | Both new |
|---|---|---|---|---|---|
| A | 80 ± 4 | 176 ± 16 | 1,845 ± 34 | 196 ± 9 | 1,159 ± 26 |
| B | 80 ± 2 | 127 ± 10 | 1,844 ± 26 | 206 ± 6 | 1,026 ± 30 |
| C | 28 ± 5 | 74 ± 5 | 1,534 ± 48 | 134 ± 11 | 1,387 ± 66 |
| D | 82 ± 3 | 160 ± 7 | 1,857 ± 36 | 218 ± 11 | 1,026 ± 5 |

### How close the new ions are to known IL ions

Median Tanimoto similarity of each new ion to its nearest training ion of the
same sign, beside the same number for the real held-out ions.

| Model | New cations | New anions | Held-out cations found, per seed (of 278) | Held-out salts found, per seed (of 798) |
|---|---|---|---|---|
| Real held-out ions | 0.74 | 0.48 | | |
| `ions` (backbone only) | 0.22 | 0.21 | 1 | 0 |
| A | 0.34 | 0.32 | 29, 24, 26 | 14, 5, 9 |
| B | 0.34 | 0.33 | 19, 23, 27 | 10, 7, 6 |
| C | 0.30 | 0.30 | 14, 13, 13 | 2, 0, 0 |
| D | 0.35 | 0.33 | 23, 23, 31 | 12, 10, 10 |

At most 3 of the 51 held-out anions were found by any run.

Of the new ions, some exist in PubChem: about 445 to 500 of the new cations
(16% to 18%) and 264 to 356 of the new anions (23% to 25%), depending on the
variant.

### Why draws fail

Invalid ions per 5,000 draws, by reason.

| Variant | Cation: several pieces | Cation: valence | Cation: charge | Anion: several pieces | Anion: valence | Anion: charge |
|---|---|---|---|---|---|---|
| A | 490 ± 19 | 173 ± 14 | 32 ± 5 | 425 ± 27 | 469 ± 18 | 56 ± 6 |
| B | 571 ± 29 | 192 ± 18 | 47 ± 2 | 476 ± 38 | 505 ± 30 | 76 ± 0 |
| C | 456 ± 60 | 296 ± 67 | 63 ± 3 | 462 ± 47 | 671 ± 36 | 87 ± 9 |
| D | 632 ± 49 | 171 ± 13 | 56 ± 8 | 515 ± 4 | 351 ± 25 | 76 ± 10 |

These are the failures the three sampler rules exist to prevent. The next
section runs them on these checkpoints.

### Reading

- Training on ILs moves the model toward ILs. The backbone alone generates
  generic charged molecules (similarity 0.22, one held-out cation found);
  after the IL stage similarity is 0.34 and 13 to 31 held-out cations, which
  the model never saw, are produced.
- The output is almost all new and does not repeat: over 99% of valid pairs
  are distinct and about 2% are training salts.
- The new ions are much further from known IL ions than real unseen IL ions
  are (0.34 against 0.74 for cations). This is the main limitation.
- Exchange does not help generation. A has the most valid pairs; C has the
  fewest and finds the fewest held-out cations and salts.

## Validity with the three sampler rules

The same twelve checkpoints, drawn with the charge, connection and valence
rules on (`--constrain --connect --valence`; 1,000 draws, 64 steps — the
no-rules column above is 5,000 draws, so compare shares, not counts).
Under the rules only one failure remains possible, an ion in pieces.

| Variant | Valid cations | Valid anions | Valid pairs | No-rules pairs |
|---|---|---|---|---|
| A | 100.0 ± 0.1 | 97.4 ± 0.3 | 97.4 ± 0.4 | 69.6 ± 0.8 |
| B | 100.0 ± 0.1 | 97.5 ± 0.4 | 97.5 ± 0.4 | 65.9 ± 1.0 |
| C | 100.0 ± 0.0 | 96.5 ± 1.4 | 96.5 ± 1.4 | 63.2 ± 1.9 |
| D | 99.9 ± 0.1 | 97.8 ± 0.4 | 97.7 ± 0.4 | 67.2 ± 0.9 |

- Every variant reaches the pilot's 96–98% valid pairs, and every cation is
  valid without exception.
- The exchange no longer costs validity once the rules are on: A and B are
  level (97.4 against 97.5), as the pilot found. Without rules B trails A
  by 3.7 points.
- What is left is anions in pieces, 2–4%: the perfluorinated-anion failure
  the pilot describes. A hidden atom counts as able to carry any valence
  until it is revealed, so the connection rule's free-valence count stays
  too generous for exactly these.

## The partner information the data affords

Measured on the ILGen catalogue with `investigate/partner_information.py`
(summary at `data/investigate/partner_information/summary.json` under the
article data root). This is the context for the exchange results: how much
one ion of an IL can tell a model about the other, in the data itself.

- Entropy of the training anions 3.87 nats (384 of them), of the cations
  7.19 (2,650). The ceiling on partner information is therefore 3.87 nats
  per salt.
- The mutual information of the training pairs is 2.36 nats: what
  memorising the catalogue's recorded pairings earns, most of which does
  not transfer to a new cation.
- 20.9% of training pairs have a single-atom anion; the partner has almost
  nothing structural to say about those.
- What transfers to unseen cations. Naming the anion of a held-out pair
  costs 4.11 nats knowing only the anion's popularity among training
  pairs; scoring the anions of the 10 most similar training cations cuts
  that to 3.65 — 0.46 nats recovered. For the 594 of 741 scored pairs
  whose cation has no fingerprint-identical training cation, the recovery
  is 0.30 nats (1.10 with a twin). This is what a simple predictor finds,
  not all there is: it is no ceiling on what a model could use.

### The model's benefit in the same unit

The partner benefit of experiment 2 is in nats per hidden atom label; the
numbers of this section are in nats per ion. To set them side by side, each
per-label difference is multiplied by the hidden labels per ion: the hidden
atoms counted in the same reports, and for bonds the share hidden times the
mean number of atom pairs of the held-out ions (cations: 12.9 heavy atoms and
92.7 pairs; anions: 9.0 and 58.0; 17% of the held-out anions are a single
atom). Variant B, mean of the three seeds, in nats per ion. The values are
good to a few percent: the differences rest on the 757 and 779 salts that
have a substitute, the label counts on all 798.

| Share hidden | True partner against none, cation | anion | Wrong partner against true, cation | anion |
|---|---|---|---|---|
| 25% | 0.02 | 0.01 | 0.12 | 0.04 |
| 50% | 0.07 | 0.08 | 0.30 | 0.17 |
| 75% | 0.12 | 0.19 | 0.53 | 0.36 |

- The comparable pair is the anion with its true partner against none:
  0.19 nats for an anion that is three quarters hidden, beside the 0.30 to
  0.46 nats the neighbour predictor recovers about an anion of which it sees
  nothing. That is the same order of magnitude, with the model's the smaller,
  and not the same condition: the model also sees a quarter of the anion.
  Nothing here shows that the data caps the benefit.
- A wrong partner costs several times what the true one is worth. That cost
  is not bounded by what the partner says about the ion: a model can be
  misled by more than it can learn.
- Per ion the bonds are not negligible. No bond label moves by much more
  than 0.002, but an ion has many of them, and at 75% hidden they carry a
  sixth to a quarter of B's differences (0.03 of the 0.12 and 0.03 of the
  0.19 for the true partner; 0.12 of the 0.53 and 0.06 of the 0.36 for a
  wrong one).
- There is no data-side number for the other direction, naming the cation
  from the anion.

## Summary

| Question | Answer |
|---|---|
| Does partner information help (B against A)? | Yes, slightly: IL validation loss 0.5335 against 0.5454, and a measurable cost when the partner is swapped. It costs about 180 valid pairs in 5,000 without the sampler rules; with the rules on, the validity gap closes (97.5 against 97.4). |
| Does atom-level access help beyond one summary (C against B)? | No. C is worse than B and than A on every IL measure. Its heads are smaller, so the comparison is not matched in size. |
| Does the spanning-tree feature help (B against D)? | No. D is equal or slightly better everywhere. |
| Does the model generate new ILs? | It generates valid, distinct, new salts and in 5,000 draws rediscovers 7% to 11% of the held-out cations (A, B and D; C about 5%), but its new ions are far less similar to known IL ions than real held-out ones are. |

## Not done

- The partner experiment on held-out PubChem salts: whether the exchange's
  benefit is an IL-specific effect or was already learned in the PubChem
  pair stage.
- `torch.compile` was tested for speed and left out: under mixed precision the
  compiled atom-level exchange trained to a worse and non-repeatable loss.
