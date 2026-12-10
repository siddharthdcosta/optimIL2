"""Pack parts of the data folder into archives, and unpack them on another machine.

For handing over what is slow to recompute (trained runs, the PubChem build)
or cannot be rebuilt identically (PubChem changes its dump). One archive per
part, plus `manifest.json` with each archive's size and checksum. Paths inside
an archive are relative to the data folder, so an import lands every file where
the code looks for it, wherever `OPTIMIL2_DATA` points.

The `ilgen` part, and the runs trained on it, hold ILGen structures, which have
no licence: hand the archives over directly, never through a public link.
"""

import json
import shutil
import subprocess
import tarfile
import time
from pathlib import Path

from optimil2.data.raw.download import sha256_of
from optimil2.paths import DATA, ROOT

MANIFEST = "manifest.json"

# Part -> what it holds, as patterns relative to the data folder. Each match is
# one item: an import refuses to replace an item that is already there. Runs
# are items one by one, so imported runs can sit beside local ones.
PARTS = {
    "runs": ["runs/*"],
    "ilgen": ["raw/ILGen", "process/ILGen", "build/ILGen"],
    "pubchem": ["raw/pubchem", "process/pubchem", "build/pubchem"],
    "il": ["raw/IL", "process/IL", "build/IL"],
}

LEFTOVERS = (".lock", ".part")  # download and write locks, unfinished downloads


def items_of(part: str, data: Path = DATA) -> list[str]:
    """The items of a part that exist, as paths relative to the data folder."""
    return sorted(str(path.relative_to(data)) for pattern in PARTS[part] for path in data.glob(pattern))


def _without_leftovers(member: tarfile.TarInfo) -> tarfile.TarInfo | None:
    return None if member.name.endswith(LEFTOVERS) else member


def _git_commit() -> str | None:
    done = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    return done.stdout.strip() if done.returncode == 0 else None


def export_parts(parts: list[str], to: Path, data: Path = DATA, log=print) -> Path:
    """Write `<part>.tar.gz` for each part and the manifest into `to`. Returns the manifest's path."""
    to.mkdir(parents=True, exist_ok=True)
    manifest_path = to / MANIFEST
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"parts": {}}
    for part in parts:
        items = items_of(part, data)
        if not items:
            raise FileNotFoundError(f"nothing to export for '{part}': none of {PARTS[part]} exists in {data}")
        archive = to / f"{part}.tar.gz"
        started = time.time()
        # Level 1: the large files are weights and gzipped dumps, which barely compress.
        with tarfile.open(archive, "w:gz", compresslevel=1) as tar:
            for item in items:
                tar.add(data / item, arcname=item, filter=_without_leftovers)
        manifest["parts"][part] = {
            "file": archive.name,
            "bytes": archive.stat().st_size,
            "sha256": sha256_of(archive),
            "items": items,
        }
        log(f"[export] {part}: {len(items)} items, {archive.stat().st_size / 1e6:,.0f} MB, {time.time() - started:.0f} s")
    manifest["created"] = time.strftime("%Y-%m-%d %H:%M:%S %z")
    manifest["git_commit"] = _git_commit()
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest_path


def import_parts(source: Path, parts: list[str] | None = None, replace: bool = False, data: Path = DATA, log=print) -> None:
    """Check the archives in `source` against its manifest and unpack them into the data folder.

    Every archive is checked, and every item looked for, before anything is
    written. Items already in the data folder stop the import unless `replace`.
    """
    manifest_path = source / MANIFEST
    if not manifest_path.exists():
        raise FileNotFoundError(f"{manifest_path} not found: --from must be the folder that export_data.py wrote")
    recorded = json.loads(manifest_path.read_text())["parts"]
    parts = parts or list(recorded)
    if missing := [part for part in parts if part not in recorded]:
        raise ValueError(f"not in this export: {missing}. It holds {list(recorded)}")

    for part in parts:
        archive = source / recorded[part]["file"]
        if not archive.exists():
            raise FileNotFoundError(f"{archive} is listed in the manifest but missing")
        if archive.stat().st_size != recorded[part]["bytes"] or sha256_of(archive) != recorded[part]["sha256"]:
            raise ValueError(f"{archive} does not match its checksum: the transfer was cut short or the file changed")
    present = [item for part in parts for item in recorded[part]["items"] if (data / item).exists()]
    if present and not replace:
        shown = ", ".join(present[:5]) + (f" and {len(present) - 5} more" if len(present) > 5 else "")
        raise FileExistsError(f"already in {data}: {shown}. Pass --replace to overwrite them")

    for item in present:
        shutil.rmtree(data / item)
    data.mkdir(parents=True, exist_ok=True)
    for part in parts:
        started = time.time()
        with tarfile.open(source / recorded[part]["file"]) as tar:
            tar.extractall(data, filter="data")
        log(f"[import] {part}: {len(recorded[part]['items'])} items into {data}, {time.time() - started:.0f} s")
