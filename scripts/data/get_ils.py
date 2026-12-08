"""Download the experimental NIST and CEMP archives and CEMP's raw prediction workbook."""
import argparse

from optimil2.data.raw.cemp import download_cemp
from optimil2.data.raw.ilthermo import download_ilthermo

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delay", type=float, default=0.5, help="seconds between NIST dataset requests")
    parser.add_argument("--limit", type=int, default=0, help="write a separate preview with N NIST sets per system size")
    args = parser.parse_args()
    download_cemp()
    print(download_ilthermo(delay=args.delay, limit=args.limit))
