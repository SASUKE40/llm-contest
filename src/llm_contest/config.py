"""Load contestants and tasks from TOML."""

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

PROVIDERS = ("anthropic", "openai", "command")
GRADERS = ("exact", "number", "python")


class ConfigError(Exception):
    pass


@dataclass(frozen=True)
class Model:
    name: str
    provider: str
    model: str = ""
    options: dict = field(default_factory=dict)
    base_url: str | None = None
    api_key_env: str | None = None
    command: tuple[str, ...] = ()
    input_price: float | None = None
    output_price: float | None = None


@dataclass(frozen=True)
class Task:
    id: str
    prompt: str
    grader: str
    reference: str  # a known-good response, used by `llm-contest check`
    answer: str = ""
    tolerance: float = 0.0
    tests: str = ""


def _build(cls, data: dict, where: str):
    try:
        return cls(**data)
    except TypeError as e:
        raise ConfigError(f"{where}: {str(e).replace(cls.__name__ + '.__init__() ', '')}") from None


def _read(path: Path) -> dict:
    try:
        return tomllib.loads(path.read_text())
    except (OSError, tomllib.TOMLDecodeError) as e:
        raise ConfigError(f"{path}: {e}") from None


def load_models(path: Path) -> list[Model]:
    models = []
    for entry in _read(path).get("model", []):
        where = f"{path}: model {entry.get('name', '?')!r}"
        m = _build(Model, {**entry, "command": tuple(entry.get("command", ()))}, where)
        if m.provider not in PROVIDERS:
            raise ConfigError(f"{where}: provider must be one of {', '.join(PROVIDERS)}")
        if m.provider == "command" and not m.command:
            raise ConfigError(f"{where}: needs a command")
        if m.provider != "command" and not m.model:
            raise ConfigError(f"{where}: needs a model")
        models.append(m)
    if not models:
        raise ConfigError(f"{path}: no [[model]] entries")
    if len({m.name for m in models}) != len(models):
        raise ConfigError(f"{path}: model names must be unique")
    return models


def load_tasks(folder: Path) -> list[Task]:
    tasks = []
    for path in sorted(folder.glob("*.toml")):
        t = _build(Task, {"id": path.stem, **_read(path)}, str(path))
        if t.grader not in GRADERS:
            raise ConfigError(f"{path}: grader must be one of {', '.join(GRADERS)}")
        needed = "tests" if t.grader == "python" else "answer"
        if not getattr(t, needed):
            raise ConfigError(f"{path}: the {t.grader} grader needs {needed!r}")
        tasks.append(t)
    if not tasks:
        raise ConfigError(f"{folder}: no .toml tasks found")
    if len({t.id for t in tasks}) != len(tasks):
        raise ConfigError(f"{folder}: task ids must be unique")
    return tasks
