"""Fetch the complete PubChem compound ID and SMILES export."""

import json
from pathlib import Path

from optimil2.data.raw.download import download_file, write_manifest
from optimil2.paths import RAW_PUBCHEM

CID_SMILES_URL = "https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/CID-SMILES.gz"
CID_SMILES = RAW_PUBCHEM / "CID-SMILES.gz"


def download_cid_smiles(dest: Path = CID_SMILES) -> Path:
    """Fetch PubChem's CID-SMILES.gz. Skipped if it is already there."""
    manifest = dest.parent / "manifest.json"
    expected = None
    if manifest.is_file():
        expected = json.loads(manifest.read_text())["files"][dest.name]["sha256"]
    download_file(CID_SMILES_URL, dest, expected=expected)
    write_manifest(dest.parent, "PubChem (ftp.ncbi.nlm.nih.gov)", {dest.name: CID_SMILES_URL})
    return dest
