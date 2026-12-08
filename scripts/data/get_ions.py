"""Download the raw PubChem CID–SMILES snapshot."""
import argparse

from optimil2.data.raw.pubchem import download_cid_smiles

if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(download_cid_smiles())
