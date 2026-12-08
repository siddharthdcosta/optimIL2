"""Archive source downloads with retry handling, checksums and URL manifests."""

import fcntl
import hashlib
import http.client
import json
import subprocess
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from tempfile import NamedTemporaryFile

CHUNK_BYTES = 1 << 20

# A generic client name. Never put a person, an email address or a project
# name in here: it is sent to servers outside Stanford on every request.
USER_AGENT = "optimil2-data-pipeline/0.1 (+python-urllib)"
RETRY_PAUSES = (2, 10, 30)  # seconds to wait before each retry


class FetchError(RuntimeError):
    """A request that failed after every retry."""


def fetch_bytes(url: str, timeout: float = 60, retries: int = len(RETRY_PAUSES)) -> bytes:
    """GET one NIST response with bounded retries for interrupted or transient requests."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
    last: Exception | None = None
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            last = error
            if error.code < 500 and error.code != 429:
                break  # a client error will not fix itself
        except (urllib.error.URLError, http.client.IncompleteRead, TimeoutError, ConnectionError) as error:
            last = error
        if attempt < retries:
            time.sleep(RETRY_PAUSES[min(attempt, len(RETRY_PAUSES) - 1)])
    raise FetchError(f"{url} failed: {last}")


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        while chunk := file.read(CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


@contextmanager
def download_lock(dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.with_suffix(dest.suffix + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def download_file(url: str, dest: Path, expected: str | None = None) -> bool:
    """Resume transfers and publish only complete downloads. Serialize writers per file."""
    with download_lock(dest):
        if dest.is_file():
            if expected and sha256_of(dest) != expected:
                raise FetchError(f"Checksum mismatch for {dest}")
            return False
        partial = dest.with_name(dest.name + ".part")
        # Use a byte range only against the same remote version.
        headers = subprocess.check_output(["curl", "--fail", "--silent", "--show-error", "--location",
                                           "--retry", "3", "--max-time", "120", "--head", url])
        # Validators are case-sensitive, including the opaque ETag. Preserve the value.
        last_header = headers.strip().split(b"\r\n\r\n")[-1]
        fields = [line.split(b":", 1) for line in last_header.splitlines() if b":" in line]
        metadata = {k.lower(): v.strip() for k, v in fields}
        validator = (metadata.get(b"etag") or metadata.get(b"last-modified") or b"").decode("latin-1")
        tag = partial.with_suffix(partial.suffix + ".version")
        if not validator or not tag.exists() or tag.read_text() != validator:
            partial.unlink(missing_ok=True)
        tag.write_text(validator or "")
        cmd = ["curl", "--fail", "--silent", "--show-error", "--location",
               "--retry", "3", "--connect-timeout", "30", "--speed-limit", "1",
               "--speed-time", "120", "--output", str(partial)]
        if validator and partial.exists():
            cmd += ["--continue-at", "-", "--header", "If-Range: " + validator]
        result = subprocess.run([*cmd, url])
        if result.returncode == 33 and "--continue-at" in cmd:
            # The origin ignored the requested range or changed since the HEAD request.
            subprocess.run([*cmd[:cmd.index("--continue-at")], url], check=True)
        else:
            result.check_returncode()
        if expected and sha256_of(partial) != expected:
            partial.unlink()
            raise FetchError(f"Checksum mismatch for {url}")
        if dest.name.endswith(".gz"):
            if subprocess.run(["gzip", "-t", str(partial)]).returncode:
                partial.unlink()
                raise FetchError(f"Invalid compressed download from {url}")
        partial.replace(dest)
        tag.unlink(missing_ok=True)
        return True


def write_manifest(folder: Path, source: str, files: dict[str, str], name: str = "manifest.json") -> None:
    """Record where each file in folder came from.

    files maps each file name to the URL it was downloaded from.
    """
    manifest = {
        "source": source,
        "written": date.today().isoformat(),
        "files": {
            name: {
                "url": url,
                "bytes": (folder / name).stat().st_size,
                "sha256": sha256_of(folder / name),
            }
            for name, url in files.items()
        },
    }
    path = folder / name
    if path.exists():
        previous = json.loads(path.read_text())
        if previous.get("files") == manifest["files"] and previous.get("source") == source:
            return
    with NamedTemporaryFile("w", dir=folder, delete=False) as stage:
        json.dump(manifest, stage, indent=2)
    Path(stage.name).replace(path)
