"""Where an evaluation report is kept: the run's folder, as eval/<kind>[_<tag>].json.

One file per kind of evaluation and per sampler setting, next to the
checkpoint it describes, so a table of ablations is a loop over folders.
"""

import json
from pathlib import Path

from optimil2.model.config import find_run


def save_report(name: str, kind: str, tag: str, report: dict) -> Path:
    """Write `report` for the run `name` (config.find_run) and return the path. `tag` keeps several settings apart."""
    folder = find_run(name) / "eval"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{kind}{'_' + tag if tag else ''}.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    return path
