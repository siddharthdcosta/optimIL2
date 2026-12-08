"""The melting-point scorer: reads a finished salt and predicts its normal melting temperature.

It is a separate model. The generator never sees a melting point, in
training or in sampling; this scorer ranks salts after they are generated.

Decisions:
- The input is the two ions as molecules, not the generator's vectors. Only
  a few hundred salts have a measured melting point, too few to learn a
  representation from, so each ion is described by a Morgan fingerprint
  (counts of the atom environments in it) and ten RDKit descriptors.
- The cation and the anion are described separately and concatenated. The
  model then knows which features belong to which ion, and a salt whose
  cation it has seen with another anion shares half of its input.
- An ensemble of small networks, each trained on its own resample of the
  salts. Their mean is the prediction and their spread says how far the
  members disagree, which is the only warning available that a generated
  salt is unlike anything measured. The pilot used extremely randomised
  trees (33.6 to 35.6 K mean absolute error, reported in MODEL.plan.md);
  the container has no scikit-learn, and an ensemble of networks is the
  nearest equivalent that needs only PyTorch.
- Inputs and targets are standardised with statistics stored in the model,
  so a checkpoint predicts kelvin from raw features with nothing else.
"""

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, rdFingerprintGenerator, rdMolDescriptors
from torch import Tensor, nn

FINGERPRINT_SIZE = 1024
DESCRIPTORS = (
    lambda mol: mol.GetNumHeavyAtoms(),
    Descriptors.MolWt,
    rdMolDescriptors.CalcNumRotatableBonds,
    rdMolDescriptors.CalcNumRings,
    rdMolDescriptors.CalcNumAromaticRings,
    rdMolDescriptors.CalcTPSA,
    Crippen.MolLogP,
    rdMolDescriptors.CalcNumHBD,
    rdMolDescriptors.CalcNumHBA,
    rdMolDescriptors.CalcFractionCSP3,
)
ION_FEATURES = FINGERPRINT_SIZE + len(DESCRIPTORS)
_morgan = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FINGERPRINT_SIZE)


def describe_ion(smiles: str) -> np.ndarray:
    """(ION_FEATURES,) one ion: log-scaled Morgan counts, then the descriptors. Raises ValueError if unparsable."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"cannot read {smiles!r}")
    counts = np.log1p(_morgan.GetCountFingerprintAsNumPy(mol).astype(np.float32))
    return np.concatenate([counts, np.array([f(mol) for f in DESCRIPTORS], dtype=np.float32)])


def describe_salts(pairs: list[tuple[str, str]]) -> Tensor:
    """(P, 2 x ION_FEATURES) the scorer's input for (cation SMILES, anion SMILES) pairs. Each ion is read once."""
    ions = {smiles: describe_ion(smiles) for pair in pairs for smiles in pair}
    return torch.from_numpy(np.stack([np.concatenate([ions[cation], ions[anion]]) for cation, anion in pairs]))
