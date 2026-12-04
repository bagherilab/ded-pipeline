"""Pack the Python environment into one file so Slurm jobs start in seconds.

On a cluster file system such as Hyak's GPFS every file read is slow: a job that imports
scikit-learn, scipy and pandas straight from the environment spends minutes before its
first line of work. ::

    python -m inverse_design.gui.pack_env            # packs the active environment

writes ``<env>.tar.zst`` next to the environment (for ``/gscratch/lab/me/ded_env``:
``/gscratch/lab/me/ded_env.tar.zst``). The exported Slurm scripts look for that file
after ``source env.sh``: each node unpacks it once to its local disk (``$TMPDIR``, else
``/tmp``) and runs Python from there; later jobs on the same node reuse the copy. Without
the file, or if unpacking fails, the jobs use the environment as before.

Run it again after installing or upgrading packages; ``run.sh --dry-run`` warns when the
packed copy is older than the environment. Code installed in editable mode
(``pip install -e``) stays where it is, so ``git pull`` needs no new pack.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

ARCHIVE_SUFFIX = ".tar.zst"
META_SUFFIX = ".json"


def archive_path(env: Path) -> Path:
    return Path(str(Path(env)) + ARCHIVE_SUFFIX)


def _meta_path(env: Path) -> Path:
    return Path(str(archive_path(env)) + META_SUFFIX)


def active_env() -> Optional[Path]:
    """The activated environment: ``$CONDA_PREFIX``, ``$VIRTUAL_ENV`` or ``sys.prefix``."""
    for value in (os.environ.get("CONDA_PREFIX"), os.environ.get("VIRTUAL_ENV"), sys.prefix):
        if value and Path(value).is_dir():
            return Path(value)
    return None


def fingerprint(env: Path) -> str:
    """Changes whenever a package is installed, upgraded or removed.

    Reads only directory listings (the installed-package records of pip and conda), so it
    is fast even on a slow file system.
    """
    env = Path(env)
    entries: list[str] = []
    meta = env / "conda-meta"
    if meta.is_dir():
        entries += sorted(f"conda:{p.name}" for p in meta.glob("*.json"))
    for site in sorted(env.glob("lib/python*/site-packages")):
        for p in sorted(site.iterdir()):
            if p.name.endswith((".dist-info", ".egg-info", ".pth")):
                entries.append(f"pip:{p.name}:{p.stat().st_mtime_ns}")
    return hashlib.sha256("\n".join(entries).encode()).hexdigest()[:16]


def status(env: Path) -> str:
    """``none`` (no pack), ``current``, or ``stale`` (packages changed since packing)."""
    meta = _meta_path(env)
    if not archive_path(env).is_file() or not meta.is_file():
        return "none"
    try:
        packed = json.loads(meta.read_text()).get("fingerprint")
    except (OSError, ValueError):
        return "stale"
    return "current" if packed == fingerprint(env) else "stale"


def pack(env: Path, level: int = 3) -> Path:
    """Write ``<env>.tar.zst`` (and its fingerprint) atomically; return its path."""
    env = Path(env).resolve()
    if not env.is_dir():
        raise FileNotFoundError(f"{env} is not a directory")
    for tool in ("tar", "zstd"):
        if shutil.which(tool) is None:
            raise RuntimeError(f"{tool} not found on PATH")
    out = archive_path(env)
    tmp = out.with_name(out.name + ".partial")
    tar = subprocess.Popen(
        ["tar", "-C", str(env.parent), "-cf", "-", env.name], stdout=subprocess.PIPE
    )
    zstd = subprocess.run(
        ["zstd", "-q", "-f", "-T0", f"-{level}", "-o", str(tmp)], stdin=tar.stdout, check=False
    )
    assert tar.stdout is not None
    tar.stdout.close()
    if tar.wait() != 0 or zstd.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"packing {env} failed (tar {tar.returncode}, zstd {zstd.returncode})")
    tmp.replace(out)
    meta = {
        "env": str(env),
        "fingerprint": fingerprint(env),
        "packed": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    _meta_path(env).write_text(json.dumps(meta, indent=1) + "\n")
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m inverse_design.gui.pack_env",
        description="Pack the Python environment into <env>.tar.zst for fast Slurm job starts.",
    )
    p.add_argument(
        "--env", type=Path, default=None, help="environment folder (default: the active one)"
    )
    p.add_argument("--level", type=int, default=3, help="zstd compression level (default 3)")
    args = p.parse_args(argv)
    env = args.env or active_env()
    if env is None or not Path(env).is_dir():
        print(
            f"error: {env} is not a directory; activate the environment or pass --env",
            file=sys.stderr,
        )
        return 2
    print(f"Packing {env} (reads every file once: minutes on a cluster file system) ...")
    start = time.time()
    try:
        out = pack(env, args.level)
    except (FileNotFoundError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    size = out.stat().st_size / 1e6
    print(f"Wrote {out} ({size:.0f} MB) in {time.time() - start:.0f} s.")
    print("Slurm jobs of exported run directories now unpack it to node-local disk and start")
    print("Python from there. Run this again after installing or upgrading packages.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
