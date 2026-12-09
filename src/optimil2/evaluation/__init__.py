"""How a trained model is judged. Everything that scores a checkpoint lives here.

    generation.py   what the sampler makes from nothing: valid ions and salts,
                    how many are distinct, how they are new, and how far the
                    new ions are from the training ions
    denoising.py    how well the network fills in hidden labels of real
                    held-out salts, and what seeing the true partner is worth
    report.py       where a report is saved

`scripts/evaluation/` mirrors the first two: one script each, one JSON report
each under data/model/<name>/eval/.

What stays elsewhere, on purpose:
- `model.train.validate` is the loss the training loop stops on. It is
  training's own measurement; the reports here quote it but do not own it.
- Whether one generated ion is valid is decided where graphs are decoded
  (`model.data.read_out`), so that sampling and evaluation cannot disagree.
- Similarity between ions is `data.similarity`, shared with the PubChem
  filter and the figures.
"""
