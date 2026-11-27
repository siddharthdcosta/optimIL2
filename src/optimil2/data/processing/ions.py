"""Say what kind of charge an ion carries.

A cation is "protonated" if removing H+ would leave a neutral molecule (a
hydrogen on the charged atom, or on a nitrogen in resonance with it).
Otherwise its charge is permanent, and the class names the charged atom:
quaternary ammonium, aromatic N+ (imidazolium, pyridinium), phosphonium...
Anions are grouped by the charged group: carboxylate, sulfonate, borate...

The classes are for counting and filtering, not chemistry-grade perception:
an ion with no single clear charged atom is "other".

`text_charge` reads a net charge from the SMILES text alone, for going
through all of PubChem without parsing every compound.
"""

import re

from rdkit import Chem

PROTONATED = "protonated"
OTHER = "other"

_CHARGE = re.compile(rb"([+-])(\d*)\]")


def text_charge(fragment: bytes) -> int:
    """Net formal charge of one SMILES fragment, read from its text without RDKit.

    Use it to rule compounds out before parsing them: RDKit can take minutes
    on a large cage molecule, and most of PubChem is not a salt.
    """
    total = 0
    for sign, digits in _CHARGE.findall(fragment):
        size = int(digits) if digits else 1
        total += size if sign == b"+" else -size
    return total


def charged_centres(mol: Chem.Mol, sign: int) -> list[Chem.Atom]:
    """Atoms that carry the ion's charge.

    An atom whose neighbour has the opposite charge is skipped: that is a
    charge-separated group (nitro, N-oxide), not the ion's charge.
    """
    centres = []
    for atom in mol.GetAtoms():
        if atom.GetFormalCharge() * sign <= 0:
            continue
        if any(neighbour.GetFormalCharge() * sign < 0 for neighbour in atom.GetNeighbors()):
            continue
        centres.append(atom)
    return centres


def _unsaturated(bond: Chem.Bond) -> bool:
    return bond.GetIsAromatic() or bond.GetBondType() == Chem.BondType.DOUBLE


def is_protonated(centre: Chem.Atom) -> bool:
    """True if removing H+ leaves a neutral molecule."""
    if centre.GetTotalNumHs() > 0:
        return True
    # N+=C-NH, as in a protonated amidine, guanidine or imidazole: the
    # hydrogen sits on the other nitrogen of the resonance pair.
    for bond in centre.GetBonds():
        if not _unsaturated(bond):
            continue
        carbon = bond.GetOtherAtom(centre)
        for other in carbon.GetNeighbors():
            if other.GetIdx() != centre.GetIdx() and other.GetSymbol() == "N" and other.GetTotalNumHs() > 0:
                return True
    return False


def cation_class(mol: Chem.Mol) -> str:
    centres = charged_centres(mol, +1)
    if len(centres) != 1:
        return OTHER  # no clear centre, or several (zwitterion-like)
    centre = centres[0]
    if is_protonated(centre):
        return PROTONATED
    symbol = centre.GetSymbol()
    if symbol == "N":
        if centre.GetIsAromatic():
            return "aromatic N+ (imidazolium, pyridinium...)"
        if any(_unsaturated(bond) for bond in centre.GetBonds()):
            return "iminium-type N+ (C=N+)"
        return "quaternary ammonium"
    if symbol == "P":
        return "phosphonium"
    if symbol == "S":
        return "sulfonium"
    return OTHER


def anion_class(mol: Chem.Mol) -> str:
    centres = charged_centres(mol, -1)
    if len(centres) != 1:
        return OTHER
    centre = centres[0]
    symbol = centre.GetSymbol()
    neighbours = centre.GetNeighbors()
    if symbol == "B":
        return "borate"
    if symbol == "N":
        if any(n.GetSymbol() == "S" for n in neighbours):
            return "sulfonyl imide or amide (N-)"
        return "other N- (azolide, cyanamide...)"
    if symbol == "O":
        if not neighbours:
            return OTHER
        attached = neighbours[0]
        if attached.GetSymbol() == "S":
            return "sulfonate or sulfate"
        if attached.GetSymbol() == "P":
            return "phosphate or phosphonate"
        if attached.GetSymbol() == "C":
            carbonyl = any(
                bond.GetBondType() == Chem.BondType.DOUBLE and bond.GetOtherAtom(attached).GetSymbol() == "O"
                for bond in attached.GetBonds()
            )
            return "carboxylate" if carbonyl else "phenolate, alkoxide or enolate"
        return OTHER
    if symbol == "S":
        return "thiolate or other S-"
    if symbol == "C":
        return "carbanion"
    if symbol == "P":
        return "fluorophosphate or other P-"
    if symbol in ("F", "Cl", "Br", "I") and mol.GetNumAtoms() == 1:
        return "halide"
    return OTHER
