"""Publish a set of output files together through an atomic current-directory link."""
import fcntl
import os
import shutil
from contextlib import contextmanager
from pathlib import Path
from tempfile import mkdtemp


@contextmanager
def published_directory(folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".write.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        stage = Path(mkdtemp(prefix=".run-", dir=folder))
        link = folder / "current"
        previous = link.resolve() if link.is_symlink() else None
        try:
            yield stage
            for file in stage.iterdir():
                alias = folder / file.name
                target = Path("current") / file.name
                if alias.is_symlink() and Path(os.readlink(alias)) == target:
                    continue
                temp = stage / ".next"
                temp.symlink_to(target)
                temp.replace(alias)
            temp = folder / ".next-current"
            temp.unlink(missing_ok=True)
            temp.symlink_to(stage.name, target_is_directory=True)
            temp.replace(link)
        except BaseException:
            shutil.rmtree(stage)
            raise
        if previous and previous.parent == folder.resolve() and previous.name.startswith(".run-"):
            for file in previous.iterdir():
                alias = folder / file.name
                if not (stage / file.name).exists() and alias.is_symlink() and os.readlink(alias) == "current/" + file.name:
                    alias.unlink()
            shutil.rmtree(previous)
