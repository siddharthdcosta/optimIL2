"""Download the experimental NIST and CEMP archives and CEMP's raw prediction workbook.

With --source ilgen, download the ILGen collection instead (data/raw/ILGen/).
"""
import argparse

from optimil2.data.build.il_molecules import add_source_argument
from optimil2.data.raw.cemp import download_cemp
from optimil2.data.raw.ilgen import download_ilgen
from optimil2.data.raw.ilthermo import download_ilthermo

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_source_argument(parser)
    parser.add_argument("--delay", type=float, default=0.1, help="seconds between NIST dataset requests")
    parser.add_argument("--limit", type=int, default=0, help="write a separate preview with N NIST sets per system size")
    parser.add_argument("--mixtures", action="store_true",
                        help="also archive every NIST mixture dataset (about 32,000 more requests; nothing downstream reads them)")
    args = parser.parse_args()
    if args.source == "ilgen":
        print(download_ilgen())
    else:
        download_cemp()
        print(download_ilthermo(delay=args.delay, limit=args.limit, mixtures=args.mixtures))
