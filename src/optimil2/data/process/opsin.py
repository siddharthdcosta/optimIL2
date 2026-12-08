"""Run strict whole-name OPSIN in a single local JVM."""
import os
import subprocess
from pathlib import Path

from optimil2.data.raw.download import sha256_of
from optimil2.paths import REPOS

VERSION = "2.10.0"
FILE = f"opsin-cli-{VERSION}-jar-with-dependencies.jar"
URL = f"https://github.com/dan2097/opsin/releases/download/opsin-{VERSION}/{FILE}"
DIGEST = "300f6635384eb0971c5c9814cadd8de7f68c12d8e646650e1253a4056d8caf45"
JAR = Path(os.environ.get("OPTIMIL2_OPSIN_JAR", REPOS / "opsin" / FILE))


def parse_names(names):
    if not JAR.is_file() or sha256_of(JAR) != DIGEST:
        raise ValueError(f"Missing or incorrect OPSIN jar at {JAR}. Run scripts/setup/opsin.py.")
    if any("\n" in name or "\r" in name for name in names):
        raise ValueError("Unexpected newline in compound name")
    run = subprocess.run(["java", "-Xmx1g", "-cp", str(JAR), str(Path(__file__).with_name("ParseNames.java"))],
                         input="".join(n + "\n" for n in names), capture_output=True, encoding="utf-8")
    if run.returncode:
        raise RuntimeError(f"OPSIN failed: {run.stderr[-2000:]}")
    return {name: line.split("\t", 1) for name, line in zip(names, run.stdout.splitlines(), strict=True)}
