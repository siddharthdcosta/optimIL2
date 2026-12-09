"""Resolve experimental components and retain the pure-IL systems and observations.

With --source ilgen, process the ILGen collection instead (data/process/ILGen/).
"""
import argparse

from optimil2.data.build.il_molecules import add_source_argument
from optimil2.data.process.il_catalogue import process_ils
from optimil2.data.process.ilgen import process_ilgen

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_source_argument(parser)
    parser.add_argument("--preview", type=int, default=0, help="read a matching NIST preview into a separate preview data root")
    parser.add_argument("--melting-below-k", type=float, help="also write a view with a pure normal melting measurement below K")
    args = parser.parse_args()
    if args.source == "ilgen":
        print(process_ilgen(melting_below_k=args.melting_below_k))
    else:
        print(process_ils(melting_below_k=args.melting_below_k, preview=args.preview))
