"""Start a Python process for model-written code, locked down as far as the system allows."""

import json
import os
import shutil
import sys
from pathlib import Path

import numpy

# Keeps API keys away from generated code, and gives every bot one CPU core.
ENV = {
    "PATH": os.defpath,
    "OPENBLAS_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
}
LIBRARIES = str(Path(numpy.__file__).resolve().parent.parent)  # put on sys.path to use NumPy


def _profile(files: tuple[str, ...]) -> str:
    extra = " ".join(
        f"(literal {json.dumps(os.path.realpath(f), ensure_ascii=False)})" for f in files
    )
    python = os.path.realpath(sys.base_prefix)
    return f"""(version 1)
(allow default)
(deny network*)
(deny process-fork)
(deny signal)
(allow signal (target self))
(deny mach-lookup)
(deny file-write* (require-not (literal "/dev/null")))
(deny file-read-data (subpath "/Users") (subpath "/Volumes") (subpath "/private/tmp"))
(allow file-read-data (subpath "{python}") (subpath "{LIBRARIES}") {extra})"""


def sandboxed() -> bool:
    return sys.platform == "darwin" and shutil.which("sandbox-exec") is not None


def python_command(files: tuple[str, ...] = ()) -> list[str]:
    """The start of a command line; add `-c code` or `-`. `files` may be read despite the sandbox."""
    command = [os.path.realpath(sys.executable), "-I", "-B"]
    return ["sandbox-exec", "-p", _profile(files), *command] if sandboxed() else command
