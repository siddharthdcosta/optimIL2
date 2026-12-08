"""Shared helpers for downloading raw data files.

`download_file` is for one large file fetched once. `fetch_json` is for APIs
queried many times (NIST ILThermo, PubChem's PUG REST), and carries the
retries, the pause between calls and the client name those need.
"""

import fcntl
import hashlib
import json
import subprocess
import time
import urllib.error
import urllib.request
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


def fetch_bytes(url: str, timeout: float = 60, retries: int = len(RETRY_PAUSES), accept_404: bool = False) -> bytes | None:
    """GET a URL, retrying on transient failures. None for a 404 when accept_404.

    404 is an ordinary answer for some lookups ("this name is not in PubChem"),
    which is why it can be opted into rather than raised.
    """
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
    last: Exception | None = None
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            if error.code == 404 and accept_404:
                return None
            last = error
            if error.code < 500 and error.code != 429:
                break  # a client error will not fix itself
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            last = error
        if attempt < retries:
            time.sleep(RETRY_PAUSES[min(attempt, len(RETRY_PAUSES) - 1)])
    raise FetchError(f"{url} failed: {last}")


def fetch_json(url: str, timeout: float = 60, retries: int = len(RETRY_PAUSES), accept_404: bool = False) -> dict | list | None:
    """GET a URL and parse the JSON. None for an accepted 404.

    Raises FetchError when the answer is not JSON at all, which is how a
    proxy challenge page or an HTML error page shows up.
    """
    raw = fetch_bytes(url, timeout=timeout, retries=retries, accept_404=accept_404)
    if raw is None:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError as error:
        raise FetchError(f"{url} did not return JSON ({error}); first bytes: {raw[:200]!r}") from error


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        while chunk := file.read(CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(url: str, dest: Path, expected: str | None = None) -> bool:
    """Resume transfers and publish only complete downloads. Serialize writers per file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.with_suffix(dest.suffix + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if dest.is_file():
            if expected and sha256_of(dest) != expected:
                raise FetchError(f"Checksum mismatch for {dest}")
            return False
        partial = dest.with_name(dest.name + ".part")
        # Use a byte range only against the same remote version.
        headers = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(headers, timeout=60) as head:
            validator = head.headers.get("ETag") or head.headers.get("Last-Modified")
        tag = partial.with_suffix(partial.suffix + ".version")
        if not validator or not tag.exists() or tag.read_text() != validator:
            partial.unlink(missing_ok=True)
        tag.write_text(validator or "")
        cmd = ["curl", "--fail", "--silent", "--show-error", "--location",
               "--retry", "3", "--connect-timeout", "30", "--speed-limit", "1",
               "--speed-time", "120", "--output", str(partial)]
        if validator and partial.exists():
            cmd += ["--continue-at", "-", "--header", "If-Range: " + validator]
        subprocess.run([*cmd, url], check=True)
        if expected and sha256_of(partial) != expected:
            partial.unlink()
            raise FetchError(f"Checksum mismatch for {url}")
        if dest.name.endswith(".gz"):
            subprocess.run(["gzip", "-t", str(partial)], check=True)
        partial.replace(dest)
        tag.unlink(missing_ok=True)
        return True


def write_manifest(folder: Path, source: str, files: dict[str, str]) -> None:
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
    with NamedTemporaryFile("w", dir=folder, delete=False) as stage:
        json.dump(manifest, stage, indent=2)
    Path(stage.name).replace(folder / "manifest.json")
