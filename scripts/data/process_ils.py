"""Resolve experimental components and retain all measured systems and observations."""
import argparse

from optimil2.data.process.il_catalogue import process_ils

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", type=int, default=0, help="read a matching NIST preview into a separate preview data root")
    parser.add_argument("--melting-below-k", type=float, help="also write a view with a pure normal melting measurement below K")
    args = parser.parse_args()
    print(process_ils(melting_below_k=args.melting_below_k, preview=args.preview))
