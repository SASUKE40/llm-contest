"""The folder with the algorithms that models submitted. Its rules are in submissions/README.md."""

import ast
import datetime
import re
import tomllib
from pathlib import Path

from .config import ConfigError, Model
from .workshop import Submission, Version

FOLDER = Path("submissions")
NAME = re.compile(r"[a-z0-9][a-z0-9.-]*")
KINDS = ("rl", "program")
MAX_BYTES = 20_000_000


def kind_of(code: str) -> str:
    """Whether a file holds a learner or a hand-written program."""
    names = {n.name for n in ast.parse(code).body if isinstance(n, ast.FunctionDef | ast.ClassDef)}
    if "Bot" not in names:
        raise ValueError("defines no class Bot")
    learner = {"init_params", "train"} & names
    if len(learner) == 1:
        raise ValueError("a learner needs both init_params() and train()")
    return "rl" if learner else "program"


def problems(path: Path) -> list[str]:
    """What is wrong with a submission, without running it."""
    found = []
    if not NAME.fullmatch(path.stem):
        found.append("the name may only have small letters, digits, dots and dashes")
    if path.stem.startswith("house-"):
        found.append("names with house- belong to the house bots")
    kind = None
    try:
        kind = kind_of(path.read_text())
    except (OSError, ValueError, SyntaxError) as e:
        found.append(f"{path.name}: {e}")
    about, data = path.with_suffix(".toml"), {}
    try:
        data = tomllib.loads(about.read_text())
    except FileNotFoundError:
        found.append(f"{about.name} is missing")
    except (OSError, ValueError) as e:
        found.append(f"{about.name}: {e}")
    else:
        found += [
            f"{about.name}: {k} is missing" for k in ("model", "kind", "date") if k not in data
        ]
        if kind and data.get("kind", kind) != kind:
            found.append(f"{about.name}: kind should be {kind!r}")
    params = path.with_suffix(".params")
    if params.exists():
        if kind == "program":
            found.append(f"{params.name}: only learners have parameters")
        elif "run" not in data:
            found.append(f"{params.name}: leave it out, the contest trains every learner itself")
        if params.stat().st_size > MAX_BYTES:
            found.append(f"{params.name}: larger than {MAX_BYTES // 1_000_000} MB")
    return found


def find(game: str, folder: Path = FOLDER) -> list[Path]:
    return sorted((folder / game).glob("*.py"))


def entries(game: str, rl: bool, folder: Path = FOLDER) -> list[Path]:
    """Each contestant's latest submission of one kind. Any mistake in the folder is an error."""
    paths = find(game, folder)
    if wrong := {p: problems(p) for p in paths if problems(p)}:
        lines = [f"{p}: {problem}" for p, found in wrong.items() for problem in found]
        raise ConfigError("fix these submissions first:\n  " + "\n  ".join(lines))
    chosen = [p for p in paths if (kind_of(p.read_text()) == "rl") == rl]
    if not chosen:
        kind = "learners" if rl else "hand-written programs"
        raise ConfigError(f"{folder / game} has no {kind}")
    latest = {}
    for p in sorted(chosen, key=lambda p: version_of(p)[1]):
        latest[version_of(p)[0]] = p
    return sorted(latest.values())


def version_of(path: Path) -> tuple[str, int]:
    """opus-5.6-v2 is the second submission of opus-5.6."""
    name, number = re.fullmatch(r"(.+?)(?:-v(\d+))?", path.stem).groups()
    return name, int(number or 1)


def submit(entry: Submission, model: Model, game: str, run: Path, folder: Path = FOLDER) -> Path:
    """Copy the version that a model competed with. Earlier submissions are never overwritten."""
    version: Version = entry.versions[entry.best]
    name = re.sub(r"[^a-z0-9.-]+", "-", entry.name.lower()).strip("-.") or "model"
    (folder / game).mkdir(parents=True, exist_ok=True)
    number, path = 1, folder / game / f"{name}.py"
    while path.exists():
        number += 1
        path = folder / game / f"{name}-v{number}.py"
    about = {
        "model": model.model or " ".join(model.command),
        "kind": "rl" if version.bot.learner else "program",
        "date": datetime.date.today().isoformat(),
        "run": run.name,
        "version": entry.best + 1,
        "practice_score": version.score,
        "untrained_score": version.untrained,
    }
    path.write_text(version.bot.code)
    if version.bot.params is not None:
        path.with_suffix(".params").write_text(version.bot.params)
    lines = [f"{k} = {_toml(v)}\n" for k, v in about.items() if v is not None]
    path.with_suffix(".toml").write_text("".join(lines))
    return path


def _toml(value) -> str:
    if isinstance(value, float):
        return f"{value:.3f}"
    if isinstance(value, int):
        return str(value)
    return '"' + str(value).replace("\\", "\\\\").replace('"', '\\"') + '"'
