"""How similar two ions are: Tanimoto similarity of Morgan fingerprints.

The one definition of similarity in the project. The PubChem filter
(process/filtration.py), the evaluation of generated ions
(optimil2.evaluation) and the figures all measure it here, so their numbers
are comparable.

Decisions:
- Morgan fingerprints of radius 2 on 2,048 bits (`FINGERPRINT`), compared by
  Tanimoto. A fingerprint records which small atom neighbourhoods an ion
  contains, so two ions are similar when they share substructures.
- The similarity of an ion to a set is its similarity to the nearest member:
  the highest value over the set.
- A SMILES that RDKit cannot read has no fingerprint. It is reported as None,
  never as similarity 0, so that a caller has to decide what to do with it.
"""

from collections.abc import Iterable

from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator

FINGERPRINT = dict(radius=2, fpSize=2048)

_generator = rdFingerprintGenerator.GetMorganGenerator(**FINGERPRINT)


def fingerprint(smiles: str):
    """The fingerprint of one ion, or None if RDKit cannot read the SMILES."""
    with rdBase.BlockLogs():  # RDKit prints an error for every string it cannot parse
        mol = Chem.MolFromSmiles(smiles)
    return None if mol is None else _generator.GetFingerprint(mol)


def fingerprints(smiles: Iterable[str]) -> list:
    """The fingerprints of a reference set, leaving out what RDKit cannot read."""
    return [one for one in map(fingerprint, smiles) if one is not None]


def nearest(smiles: Iterable[str], reference: list) -> list[float | None]:
    """For each ion, its similarity to the nearest of the `reference` fingerprints; None if it cannot be read."""
    if not reference:
        raise ValueError("no reference fingerprints to compare with")
    prints = map(fingerprint, smiles)
    return [None if one is None else max(DataStructs.BulkTanimotoSimilarity(one, reference)) for one in prints]
