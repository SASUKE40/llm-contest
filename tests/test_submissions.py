import sys
import tomllib
from pathlib import Path

import pytest

from llm_contest import cli
from llm_contest.bots import Entrant
from llm_contest.config import ConfigError, Model
from llm_contest.submissions import entries, find, kind_of, problems, submit
from llm_contest.workshop import Submission, Version

PROGRAM = "class Bot:\n def __init__(s, i): pass\n def tick(s, v): pass\n"
LEARNER = (
    "def init_params(): return 0\ndef train(env, params): return 1\n"
    "class Bot:\n def __init__(s, i, p): pass\n def tick(s, v): pass\n"
)
ABOUT = 'model = "m"\nkind = "{}"\ndate = "2026-12-21"\n'


def put(folder, name, code, kind, game="tanks"):
    path = folder / game / f"{name}.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(code)
    path.with_suffix(".toml").write_text(ABOUT.format(kind))
    return path


def test_the_bundled_submissions_are_fine():
    root = Path(__file__).parent.parent / "submissions"
    assert not [problems(p) for game in ("tees", "tanks") for p in find(game, root) if problems(p)]


def test_kinds():
    assert kind_of(PROGRAM) == "program" and kind_of(LEARNER) == "rl"
    with pytest.raises(ValueError, match="no class Bot"):
        kind_of("x = 1")
    with pytest.raises(ValueError, match="both"):
        kind_of(PROGRAM + "def train(env, params): pass")


def test_problems_are_named(tmp_path):
    assert problems(put(tmp_path, "good-1.0", PROGRAM, "program")) == []
    assert "kind should be" in problems(put(tmp_path, "a", LEARNER, "program"))[0]
    assert "small letters" in problems(put(tmp_path, "Bad Name", PROGRAM, "program"))[0]
    assert "house bots" in problems(put(tmp_path, "house-x", PROGRAM, "program"))[0]
    broken = put(tmp_path, "b", "class Bot(", "program")
    assert "b.py" in problems(broken)[0]
    path = put(tmp_path, "c", PROGRAM, "program")
    path.with_suffix(".params").write_text("x")
    path.with_suffix(".toml").write_text('kind = "program"')
    text = "\n".join(problems(path))
    assert "model is missing" in text and "date is missing" in text and "only learners" in text
    path.with_suffix(".toml").unlink()
    assert "c.toml is missing" in problems(path)[0]


def test_a_contest_takes_its_own_kind(tmp_path):
    put(tmp_path, "p", PROGRAM, "program")
    learner = put(tmp_path, "l", LEARNER, "rl")
    assert entries("tanks", True, tmp_path) == [learner]
    with pytest.raises(ConfigError, match="no learners"):
        entries("tees", True, tmp_path)
    put(tmp_path, "z", "x = 1", "program")
    with pytest.raises(ConfigError, match="no class Bot"):
        entries("tanks", True, tmp_path)


def test_only_the_latest_version_of_each_model_competes(tmp_path):
    for name in ("a-1.0", "a-1.0-v2", "a-1.0-v10", "b"):
        put(tmp_path, name, LEARNER, "rl")
    put(tmp_path, "a-1.0-v11", PROGRAM, "program")
    assert [p.stem for p in entries("tanks", True, tmp_path)] == ["a-1.0-v10", "b"]
    assert [p.stem for p in entries("tanks", False, tmp_path)] == ["a-1.0-v11"]


def test_agents_leave_parameters_out(tmp_path):
    path = put(tmp_path, "a", LEARNER, "rl")
    path.with_suffix(".params").write_text("x")
    assert "leave it out" in problems(path)[0]


def test_submitting_keeps_earlier_versions(tmp_path):
    bot = Entrant("Opus 5.6", LEARNER, learner=True, params="abc")
    entry = Submission("Opus 5.6", [Version(bot, 0.61, "", untrained=0.1)])
    model = Model("Opus 5.6", "anthropic", 'an "odd" id')
    first = submit(entry, model, "tees", Path("results/run-1"), tmp_path)
    second = submit(entry, model, "tees", Path("results/run-2"), tmp_path)
    assert [first.name, second.name] == ["opus-5.6.py", "opus-5.6-v2.py"]
    assert problems(first) == problems(second) == []
    assert first.with_suffix(".params").read_text() == "abc"
    about = tomllib.loads(first.with_suffix(".toml").read_text())
    assert about["model"] == 'an "odd" id' and about["run"] == "run-1" and about["version"] == 1
    assert about["practice_score"] == 0.61


def test_from_model_to_submission_to_contest(tmp_path, monkeypatch, capsys):
    def run(*argv):
        monkeypatch.setattr(sys, "argv", ["llm-contest", *map(str, argv)])
        with pytest.raises(SystemExit) as done:
            cli.main()
        return done.value.code, capsys.readouterr().out

    monkeypatch.chdir(tmp_path)
    (tmp_path / "answer.txt").write_text(f"```python\n{PROGRAM}```\n")
    (tmp_path / "contest.toml").write_text(
        '[[model]]\nname = "idler"\nprovider = "command"\ncommand = ["cat", "answer.txt"]\n'
    )
    contest = ["tanks", "--allow-code", "--rounds", 1]
    code, out = run("rules", "tanks")
    assert code == 0 and "class Bot" in out and "init_params" not in out
    assert "init_params" in run("rules", "tanks", "--rl")[1]
    code, out = run(*contest, "--revisions", 0, "--submit")
    assert code == 0 and "Submitted submissions/tanks/idler.py" in out
    assert run("submissions", "--allow-code") == (0, "ok  submissions/tanks/idler.py\n")
    code, out = run(*contest, "--submitted")
    assert code == 0 and "| idler |" in out and "requests" not in out
    code, out = run("practice", "tanks", "submissions/tanks/idler.py", "--allow-code")
    assert code == 0 and "Practice score" in out
    put(tmp_path / "submissions", "crash", "class Bot: pass", "program")
    code, out = run("submissions", "--allow-code")
    assert code == 1 and "BAD submissions/tanks/crash.py" in out
