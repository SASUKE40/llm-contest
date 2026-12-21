import json
import sys
from itertools import permutations
from pathlib import Path

import pytest

from llm_contest import cli
from llm_contest.config import ConfigError, Task, load_models, load_tasks
from llm_contest.contest import Attempt, standings
from llm_contest.graders import grade

ROOT = Path(__file__).parent.parent


def task(grader, **kw):
    return Task(id="t", prompt="p", grader=grader, reference="", **kw)


def code(body):
    return f"```python\n{body}\n```"


@pytest.mark.parametrize("t", load_tasks(ROOT / "tasks"), ids=lambda t: t.id)
def test_bundled_task_accepts_its_reference_and_rejects_nonsense(t):
    assert grade(t, t.reference)[0]
    assert not grade(t, "ANSWER: nonsense\n" + code("pass"))[0]


def test_race_has_one_solution():
    fits = [
        p
        for p in permutations(["Ann", "Ben", "Cal", "Dee", "Eve"])
        if p.index("Cal") == p.index("Eve") + 1
        and p.index("Ann") < p.index("Dee")
        and p.index("Ben") in (1, 3)
        and p[-1] != "Dee"
    ]
    race = next(t for t in load_tasks(ROOT / "tasks") if t.id == "race")
    assert [" ".join(p) for p in fits] == [race.answer]


@pytest.mark.parametrize(
    "text, ok",
    [
        ("ANSWER: 1,000", True),
        ("**ANSWER:** 1000.", True),
        ("ANSWER: 7\nwait\nanswer: 1000", True),
        ("ANSWER: 1001", False),
        ("ANSWER: nan", False),
        ("it is 1000", False),
        ("", False),
    ],
)
def test_number(text, ok):
    assert grade(task("number", answer="1000"), text)[0] is ok


@pytest.mark.parametrize(
    "body, ok",
    [
        ("def f(): return 1", True),
        ("def f(): return 2", False),
        ("import os; os._exit(0)", False),
        ("import sys; sys.exit(0)", False),
        ("def f(:", False),
    ],
)
def test_python(body, ok):
    assert grade(task("python", tests="assert f() == 1"), code(body))[0] is ok


def test_python_times_out(monkeypatch):
    monkeypatch.setattr("llm_contest.graders.CODE_TIMEOUT", 0.5)
    ok, detail = grade(task("python", tests="f()"), code("while True: pass"))
    assert not ok and "timed out" in detail


def test_python_code_cannot_see_api_keys(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "secret")
    body = "import os\ndef f(): return os.environ.get('ANTHROPIC_API_KEY')"
    assert grade(task("python", tests="assert f() is None"), code(body))[0]


def test_ties_share_a_rank_and_errors_are_unranked():
    def rows(model, *statuses):
        return [Attempt(model, f"t{i}", 1, s, "", 1.0) for i, s in enumerate(statuses)]

    table = standings(
        rows("a", "pass", "fail")
        + rows("b", "fail", "pass")
        + rows("c", "fail", "fail")
        + rows("d", "pass", "error")
    )
    assert [(s.model, s.rank) for s in table] == [("a", 1), ("b", 1), ("c", 3), ("d", None)]


def test_config_mistakes_are_reported(tmp_path):
    path = tmp_path / "contest.toml"
    path.write_text('[[model]]\nname = "x"\nprovider = "openai"\nmodel = "m"\nmodle = 1\n')
    with pytest.raises(ConfigError, match="modle"):
        load_models(path)


def test_shipped_config_loads():
    assert load_models(ROOT / "contest.toml")


def test_run_end_to_end(tmp_path, monkeypatch, capsys):
    good = "import sys; sys.stdin.read(); print('ANSWER: 401')"
    config = tmp_path / "contest.toml"
    config.write_text(
        "".join(
            f'[[model]]\nname = "{name}"\nprovider = "command"\n'
            f"command = {json.dumps([sys.executable, '-c', script])}\n"
            for name, script in [
                ("good", good),
                ("wrong", "print('ANSWER: 5')"),
                ("broken", "raise SystemExit('boom')"),
            ]
        )
    )
    base = ["llm-contest", "run", "--config", str(config), "--tasks", str(ROOT / "tasks")]
    base += ["--out", str(tmp_path / "out")]

    monkeypatch.setattr(sys, "argv", base)
    with pytest.raises(SystemExit, match="--allow-code"):
        cli.main()

    monkeypatch.setattr(sys, "argv", [*base, "--task", "divisible", "--rounds", "2"])
    with pytest.raises(SystemExit) as done:
        cli.main()
    assert done.value.code == 1  # "broken" errored
    out = capsys.readouterr().out
    assert "| 1 | good | 2/2 | 0 |" in out
    assert "| 2 | wrong | 0/2 | 0 |" in out
    assert "| – | broken | 0/2 | 2 |" in out

    (log,) = (tmp_path / "out").glob("*/attempts.jsonl")
    assert len(log.read_text().splitlines()) == 6
