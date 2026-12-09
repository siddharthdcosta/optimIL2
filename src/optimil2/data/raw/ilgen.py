"""Download the ILGen collection of ionic liquids: an optional second source of real ILs.

The ILGen authors (Jelfs group, Imperial College) collected about 7,500 salts
that NIST ILThermo or the literature calls ionic liquids, as bare SMILES with
no measurement or citation per entry. It is larger than the NIST and CEMP
catalogue and has less evidence behind each entry, so it is kept apart from
it: its own folder at every stage (raw/ILGen, process/ILGen, build/ILGen).

Files are fetched at fixed commits and checked against pinned checksums. The
ILGen repos have no licence: keep these files and everything derived from
them local, and never commit or redistribute them.
"""
from pathlib import Path

from optimil2.data.raw.download import download_file, write_manifest
from optimil2.paths import RAW_ILGEN

OVERALL = "https://raw.githubusercontent.com/fate1997/ILGen-overall/4c79a0662db5cd0c11c8e27cb2b61f000c8dee1f/database/"
ION = "https://raw.githubusercontent.com/fate1997/ILGen-ion/c3af5752c403adad9d9a3c6499ae3cb8eac9f11f/database/"

COLLECTED = "collected_ils.csv"  # the ILs: one salt SMILES per row
IL_MELTING = "il_melting_points.csv"  # melting points of some of those ILs
SALT_MELTING = "general_melting_points.csv"  # melting points of organic salts in general

# name saved as -> (URL, SHA-256)
FILES = {
    COLLECTED: (OVERALL + "collected-ILs.csv", "3bd7a2c3b8cd72f228da23f9f265b628bad27afce5dd42e0e6bcaf52e376b9b2"),
    IL_MELTING: (OVERALL + "IL-melting-point.csv", "a90d95e659013aa24d1b90bc6d7e02edc9699c4b6179cc52e5dcdc0fb1060c41"),
    SALT_MELTING: (ION + "melting_point/general_MPT.csv", "e6f847a9a144fe4e4493638904cb8a027991474103847162030941ef5de88775"),
}


def download_ilgen(out: Path = RAW_ILGEN) -> Path:
    """Download the three files into out and return it. Files already present are checked, not refetched."""
    out.mkdir(parents=True, exist_ok=True)
    for name, (url, digest) in FILES.items():
        download_file(url, out / name, expected=digest)
    write_manifest(out, "ILGen (github.com/fate1997/ILGen-overall, ILGen-ion)", {name: url for name, (url, _) in FILES.items()})
    return out
