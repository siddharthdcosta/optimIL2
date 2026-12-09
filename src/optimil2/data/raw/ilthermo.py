"""Freeze the NIST indexes and individual experimental datasets in resumable SQLite archives.

By default the archive holds every pure-IL dataset, plus one mixture dataset
for each compound that NIST never measured pure. The mixture datasets are
fetched only for that compound's name and formula, which the structure check
needs; mixture measurements are not labels for anything in this project, and
they are 65% of the 51,000 datasets. Pass mixtures=True to archive them all.
"""
import json
import re
import sqlite3
import time
from contextlib import closing
from datetime import datetime
from pathlib import Path
from urllib.parse import urlencode

from optimil2.data.raw.download import FetchError, download_lock, fetch_bytes, sha256_of, write_manifest
from optimil2.paths import RAW_IL

BASE = "https://ilthermo.boulder.nist.gov/ILT2"


def search_url(ncmp):
    return BASE + "/ilsearch?" + urlencode(dict(cmp="", ncmp=ncmp, year="", auth="", keyw="", prp=""))


def release_id(status):
    match = re.search(r'Last update:</th>\s*<td>([^<]+)', status)
    if not match:
        raise FetchError("Missing ILThermo release date")
    return datetime.strptime(" ".join(match[1].split()), "%B %d, %Y").date().isoformat()


def select_sets(indexes, limit=0, mixtures=False):
    """Index rows to archive per system size (1, 2, 3), in index order.

    `indexes` maps the size to its index rows as dicts. With a limit, the
    first `limit` rows of each size (a preview). With mixtures, everything.
    Otherwise all pure rows, and a mixture row only when it holds a compound
    that no earlier selected row has. The downloader and the catalogue builder
    both call this, so they always agree on what the archive contains.
    """
    if limit:
        return {size: rows[:limit] for size, rows in indexes.items()}
    if mixtures:
        return {size: list(rows) for size, rows in indexes.items()}
    selected, seen = {}, set()
    for size in sorted(indexes):
        selected[size] = []
        for r in indexes[size]:
            compounds = {r[k] for k in ("cmp1", "cmp2", "cmp3") if r.get(k)}
            if size == 1 or compounds - seen:
                selected[size].append(r)
                seen |= compounds
    return selected


def response(db, url, delay=0):
    row = db.execute("SELECT body FROM responses WHERE url=?", (url,)).fetchone()
    if row:
        return json.loads(row[0])
    raw = fetch_bytes(url, timeout=180)
    obj = json.loads(raw)
    if isinstance(obj, dict) and obj.get("errors"):
        raise FetchError(f"API errors at {url}: {obj['errors']}")
    if "/ilset?" in url and (not obj.get("components") or "data" not in obj):
        raise FetchError(f"Incomplete dataset at {url}")
    with db:
        db.execute("INSERT OR IGNORE INTO responses VALUES (?,?)", (url, raw))
    if delay:
        time.sleep(delay)
    return obj


def discard_response(db, url):
    with db:
        db.execute("DELETE FROM responses WHERE url=?", (url,))


def download_ilthermo(out: Path = RAW_IL, delay=0.1, limit=0, mixtures=False):
    if delay < 0 or limit < 0:
        raise ValueError("delay and limit must be nonnegative")
    status = fetch_bytes(BASE + "/ilstats").decode()
    folder = out / "ilthermo" / release_id(status)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (f"preview_{limit}.sqlite" if limit else "ilthermo.sqlite")
    manifest = path.with_suffix(".manifest.json")
    with download_lock(path):
        if manifest.exists():
            expected = json.loads(manifest.read_text())["files"][path.name]["sha256"]
            if not path.is_file() or sha256_of(path) != expected:
                raise FetchError(f"Checksum mismatch for archived snapshot {path}")
            with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
                archived = dict(db.execute("SELECT key,value FROM metadata"))
            if archived["status"] != status:
                raise FetchError("ILThermo statistics changed within the same release")
            if mixtures and not limit and archived.get("scope") != "all":
                raise FetchError(f"{path} was archived without mixture datasets. Delete {manifest.name} "
                                 "and rerun with mixtures to add them; cached datasets are reused.")
            return path
        archive_release(path, status, delay, limit, mixtures)
        write_manifest(folder, "NIST ILThermo", {path.name: BASE}, manifest.name)
    return path


def archive_release(path, status, delay, limit, mixtures=False):
    scope = "all" if mixtures else "components"
    with closing(sqlite3.connect(path, timeout=120)) as db:
        db.execute("CREATE TABLE IF NOT EXISTS responses(url TEXT PRIMARY KEY, body BLOB NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        with db:
            db.execute("INSERT OR IGNORE INTO metadata VALUES ('status',?)", (status,))
        if db.execute("SELECT value FROM metadata WHERE key='status'").fetchone()[0] != status:
            raise FetchError("ILThermo statistics changed within the same release")
        if db.execute("SELECT 1 FROM metadata WHERE key='coverage'").fetchone():
            return
        response(db, BASE + "/ilprpls")
        indexes = {}
        for size in (1, 2, 3):
            index = response(db, search_url(size))
            rows = [dict(zip(index["header"], r)) for r in index["res"]]
            if len(rows) != index["cnt"] or len({r["setid"] for r in rows}) != len(rows):
                discard_response(db, search_url(size))
                raise FetchError(f"Incomplete {size}-component index")
            label = ("pure ionic liquids", "binary mixtures", "ternary mixtures")[size - 1]
            totals = re.search(rf"Data points \({label}\):\s*</th>\s*<td>([\d,]+)", status, re.I)
            indexed_points = sum(int(r["np"]) for r in rows)
            if not totals or indexed_points != int(totals[1].replace(",", "")):
                discard_response(db, search_url(size))
                raise FetchError(f"Incomplete {label} index: {indexed_points} points")
            indexes[size] = rows
        coverage, mismatches = {}, []
        for size, selected in select_sets(indexes, limit, mixtures).items():
            for r in selected:
                url = f"{BASE}/ilset?set={r['setid']}"
                record = response(db, url, delay)
                if len(record["data"]) != int(r["np"]) and len(record["components"]) == size:
                    # NIST's index is occasionally off for a dataset. Fetch it again: the same
                    # answer twice is the dataset's real content, so keep it and note it.
                    discard_response(db, url)
                    received, record = len(record["data"]), response(db, url, delay)
                    if len(record["data"]) == received:
                        mismatches.append(dict(setid=r["setid"], indexed=int(r["np"]), received=received))
                        print(f"[ilthermo] dataset {r['setid']}: index lists {r['np']} points, dataset has {received}; kept")
                        continue
                if len(record["data"]) != int(r["np"]) or len(record["components"]) != size:
                    discard_response(db, url)
                    raise FetchError(f"Dataset {r['setid']} disagrees with the index")
            coverage[size] = dict(indexed=len(indexes[size]), fetched=len(selected), points=sum(int(r["np"]) for r in selected))
        if fetch_bytes(BASE + "/ilstats").decode() != status:
            raise FetchError("Release changed during download")
        with db:
            db.execute("INSERT OR REPLACE INTO metadata VALUES ('scope',?)", (scope,))
            db.execute("INSERT OR REPLACE INTO metadata VALUES ('index_mismatches',?)", (json.dumps(mismatches),))
            db.execute("INSERT OR REPLACE INTO metadata VALUES ('coverage',?)", (json.dumps(coverage),))
