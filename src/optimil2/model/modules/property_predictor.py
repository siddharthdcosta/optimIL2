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


class MeltingPredictor(nn.Module):
    """An ensemble of networks from salt features to melting temperature in kelvin."""

    def __init__(self, members: int = 8, hidden: int = 256, dropout: float = 0.2):
        super().__init__()
        inputs = 2 * ION_FEATURES
        self.members = nn.ModuleList(
            nn.Sequential(
                nn.Linear(inputs, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, 1),
            )
            for _ in range(members)
        )
        self.register_buffer("feature_mean", torch.zeros(inputs))
        self.register_buffer("feature_scale", torch.ones(inputs))
        self.register_buffer("target_mean", torch.zeros(()))
        self.register_buffer("target_scale", torch.ones(()))

    def standardise(self, features: Tensor, kelvin: Tensor) -> None:
        """Store the statistics of the training salts that inputs and targets are scaled by."""
        self.feature_mean.copy_(features.mean(0))
        self.feature_scale.copy_(features.std(0).clamp(min=1e-3))
        self.target_mean.copy_(kelvin.mean())
        self.target_scale.copy_(kelvin.std())

    def scaled(self, features: Tensor) -> Tensor:
        return (features - self.feature_mean) / self.feature_scale

    def forward(self, features: Tensor) -> Tensor:
        """(P, members) every member's prediction in kelvin."""
        inputs = self.scaled(features)
        return torch.cat([member(inputs) for member in self.members], 1) * self.target_scale + self.target_mean

    @torch.no_grad()
    def predict(self, features: Tensor) -> tuple[Tensor, Tensor]:
        """(mean, spread) over the members, in kelvin, with dropout off."""
        was_training = self.training
        self.eval()
        each = self(features)
        self.train(was_training)
        return each.mean(1), each.std(1)
