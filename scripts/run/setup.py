"""Prepare an active Python environment and the project folders for build_data.py."""
import argparse
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]


def clone_flowmol(repos):
    dest = repos / "FlowMol"
    if dest.exists():
        print(f"Using existing reference checkout {dest}")
        return
    with TemporaryDirectory(dir=repos) as temporary:
        checkout = Path(temporary) / "FlowMol"
        options = ["--depth=1", "--no-checkout"]
        help_text = subprocess.run(["git", "clone", "-h"], stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True).stdout
        if "--filter" in help_text:
            options.append("--filter=blob:none")
        subprocess.run(["git", "clone", *options, "https://github.com/Dunni3/FlowMol.git", checkout], check=True)
        subprocess.run(["git", "config", "core.sparseCheckout", "true"], cwd=checkout, check=True)
        (checkout / ".git/info/sparse-checkout").write_text("/*\n!/examples/*.ipynb\n!/images/\n")
        subprocess.run(["git", "checkout"], cwd=checkout, check=True)
        checkout.rename(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-install", action="store_true", help="use the already installed editable package and dependencies")
    parser.add_argument("--skip-opsin", action="store_true", help="omit the parser for PubChem-only work")
    parser.add_argument("--with-flowmol", action="store_true", help="also clone the optional FlowMol reference code")
    args = parser.parse_args()
    if not args.skip_install:
        subprocess.run([sys.executable, "-m", "pip", "install", "-e", str(ROOT)], check=True)
        # Start a fresh interpreter so the new editable install is on its import path.
        os.execv(sys.executable, [sys.executable, str(Path(__file__).resolve()), "--skip-install", *sys.argv[1:]])

    from optimil2.paths import BUILD_DATA, DATA, PROCESS_IL, PROCESS_PUBCHEM, RAW_IL, RAW_PUBCHEM, REPOS
    for folder in (RAW_IL, RAW_PUBCHEM, PROCESS_IL, PROCESS_PUBCHEM, BUILD_DATA, REPOS):
        folder.mkdir(parents=True, exist_ok=True)
    if not args.skip_opsin:
        from optimil2.data.process.opsin import DIGEST, JAR, URL
        from optimil2.data.raw.download import download_file
        download_file(URL, JAR, expected=DIGEST)
    if args.with_flowmol:
        clone_flowmol(REPOS)
    print(f"Setup complete for {DATA}")


if __name__ == "__main__":
    main()
