"""Regression checks for interrupted archives, structure conflicts and dataset publication."""
import json
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from optimil2.data.process import structures
from optimil2.data.publish import published_directory
from optimil2.data.raw import ilthermo


class DataPipelineTest(unittest.TestCase):
    def test_resume_preserves_cached_sets_and_checks_release_totals(self):
        scopes = ["pure ionic liquids", "binary mixtures", "ternary mixtures"]
        status = "<th>Last update:</th> <td>July 22, 2026</td>"
        status += "".join(f"<th>Data points ({label}): </th><td>1</td>" for label in scopes)
        responses = {ilthermo.BASE + "/ilstats": status.encode(), ilthermo.BASE + "/ilprpls": b"{}"}
        for size in (1, 2, 3):
            responses[ilthermo.search_url(size)] = json.dumps(
                {"header": ["setid", "np"], "res": [[str(size), 1]], "cnt": 1}
            ).encode()
            responses[f"{ilthermo.BASE}/ilset?set={size}"] = json.dumps(
                {"components": [{}] * size, "data": [[["1"]]]}
            ).encode()
        calls = []
        def fetch(url, **kwargs):
            calls.append(url)
            return responses[url]
        with TemporaryDirectory() as folder, patch.object(ilthermo, "fetch_bytes", side_effect=fetch):
            url = ilthermo.BASE + "/ilset?set=2"
            valid = responses.pop(url)
            with self.assertRaises(KeyError):
                ilthermo.download_ilthermo(Path(folder), delay=0)
            responses[url] = valid
            archive = ilthermo.download_ilthermo(Path(folder), delay=0)
            with closing(sqlite3.connect(archive)) as db:
                self.assertEqual(len(json.loads(dict(db.execute("SELECT * FROM metadata"))["coverage"])), 3)
            self.assertEqual(calls.count(ilthermo.BASE + "/ilset?set=1"), 1)
            responses[ilthermo.BASE + "/ilstats"] = status.replace("<td>1", "<td>9").encode()
            with self.assertRaises(ilthermo.FetchError):
                ilthermo.download_ilthermo(Path(folder), limit=1, delay=0)

    def test_structure_conflict_review_is_release_scoped(self):
        name = "1-butyl-2,3-dimethylimidazolium chloride"
        reference = "CCCC[n+]1ccn(C)c1C.[Cl-]"
        alternate = "CCCCn1c[n+](C)cc1C.[Cl-]"
        compound = structures.Compound(name, {"C9H17ClN2"}, {alternate})
        keys = [("nist", release, "AAkOrg") for release in ("2026-07-22", "future")]
        with patch.object(structures, "parse_names", return_value={name: ("SUCCESS", reference)}):
            result = list(structures.resolve(dict.fromkeys(keys, compound)))
        self.assertEqual([row[2] for row in result], ["reviewed", "disagreement"])
        self.assertEqual(result[1][3], ("", ""))
        self.assertIsNone(structures.candidate(reference, "C8H17ClN2"))
        self.assertIsNone(structures.candidate("CCN.O=N(=O)O", "C2H8N2O3"))

    def test_interrupted_rebuild_keeps_previous_generation(self):
        with TemporaryDirectory() as folder:
            out = Path(folder)
            with published_directory(out) as stage:
                (stage / "pairs.csv").write_text("previous")
            with self.assertRaises(RuntimeError), published_directory(out) as stage:
                (stage / "pairs.csv").write_text("incomplete")
                raise RuntimeError("interrupted")
            self.assertEqual((out / "pairs.csv").read_text(), "previous")
