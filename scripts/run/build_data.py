"""Download experimental ILs and PubChem, process them, and build the training datasets."""
import argparse
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "data"


def run(script, *args):
    print("[build_data]", script, *args, flush=True)
    subprocess.run([sys.executable, SCRIPTS / script, *args], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "il", "inventory", "ions"), default="all",
                        help="run the full build (default) or one Sherlock job's stages")
    parser.add_argument("--skip-download", action="store_true", help="rebuild from locally archived raw inputs")
    parser.add_argument("--strictness", nargs="+", choices=("0", "1", "2", "3"), default=["0", "1"],
                        help="PubChem filter levels to build (default: broad and counterion)")
    parser.add_argument("--processes", type=int, help="PubChem worker count (default: use the stage script's allocation)")
    args = parser.parse_args()
    if args.processes is not None and args.processes < 1:
        parser.error("--processes must be positive")
    workers = [] if args.processes is None else ["--processes", str(args.processes)]
    if args.stage in ("all", "il"):
        if not args.skip_download:
            run("get_ils.py")
        run("process_ils.py")
        run("build_graphs.py")
        run("build_strings.py")
    if args.stage in ("all", "inventory"):
        if not args.skip_download:
            run("get_ions.py")
        if args.stage == "inventory":
            run("filter_ions.py", "--inventory-only", *workers)
    if args.stage in ("all", "ions"):
        # filter_ions builds a missing inventory and reuses it across levels.
        for level in dict.fromkeys(args.strictness):
            run("filter_ions.py", "--strictness", level, *workers)
            run("build_ion_graphs.py", "--strictness", level, *workers)


if __name__ == "__main__":
    main()
