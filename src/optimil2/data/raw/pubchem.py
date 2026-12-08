"""Fetch the complete PubChem compound ID and SMILES export."""

from pathlib import Path

from optimil2.data.raw.download import download_file, write_manifest
from optimil2.paths import RAW_PUBCHEM

CID_SMILES_URL = "https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/CID-SMILES.gz"
CID_SMILES = RAW_PUBCHEM / "CID-SMILES.gz"


def download_cid_smiles(dest: Path = CID_SMILES) -> Path:
    """Fetch PubChem's CID-SMILES.gz. Skipped if it is already there."""
    download_file(CID_SMILES_URL, dest)
    write_manifest(dest.parent, "PubChem (ftp.ncbi.nlm.nih.gov)", {dest.name: CID_SMILES_URL})
    return dest
