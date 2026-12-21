import json
import sys

import pytest

from llm_contest import cli
from llm_contest.bots import Entrant
from llm_contest.sandbox import sandboxed
from llm_contest.tanks.battle import fight
from llm_contest.tanks.game import TANKS
from llm_contest.training import Budget, train

# Learns nothing, but its trained parameters make it drive and its untrained ones do not.
LEARNER = """
import numpy as np
def init_params(): return np.zeros(1)
def train(env, params):
    {train}
class Bot:
    def __init__(self, info, params): self.p = params
    def tick(self, view):
        if self.p[0] == 0: raise RuntimeError("untrained")
        return {{"drive": self.p[0], "turn": 0.02}}
"""
RUN = "env.reset(['turret'])\n    while not env.step()[1]: pass\n    "


def learner(train_body):
    return LEARNER.format(train=train_body)


def test_trained_parameters_reach_the_bot():
    code = learner(RUN + "env.log('ticks', env.ticks_left)\n    return params + 1")
    result = train(code, Budget(5000, 30), TANKS.gym())
    assert not result.error and 0 < result.ticks < 5000
    assert result.log == (f"ticks {5000 - result.ticks}",)
    rival = Entrant("idle", "class Bot:\n def __init__(s, i): pass\n def tick(s, v): pass")
    trained = Entrant("l", code, learner=True, params=result.params)
    assert not fight([trained, rival], "s").fighters[0].error
    untrained = Entrant("l", code, learner=True)
    assert "untrained" in fight([untrained, rival], "s").fighters[0].error


def test_the_tick_budget_is_enforced_and_checkpoints_survive():
    code = learner(
        "env.save(params + 1)\n    while True:\n     " + RUN.replace("\n    ", "\n     ")
    )
    result = train(code, Budget(3000, 30), TANKS.gym())
    assert result.ticks == 3000 and result.params and not result.error
    assert "ran out" in result.log[-1]


def test_the_time_budget_is_enforced(monkeypatch):
    monkeypatch.setattr("llm_contest.training.GRACE", 1.0)
    result = train(
        learner("env.save(params)\n    while True: pass"), Budget(1000, 0.5), TANKS.gym()
    )
    assert result.params and "in time" in result.error and result.seconds < 4


def test_training_errors_are_reported():
    result = train(learner("return missing"), Budget(1000, 10), TANKS.gym())
    assert result.params is None and "NameError" in result.error


def test_self_play_and_groups():
    body = (
        "me = lambda info: Bot(info, params + 1)\n"
        "    env.reset([me, 'hunter', 'sniper'])\n"
        "    assert env.info['tanks'] == 4\n"
        "    done = False\n"
        "    while not done: view, done, points = env.step({'drive': np.float32(1)})\n"
        "    assert 0 <= points <= 1\n"
        "    return params + 1"
    )
    result = train(learner(body), Budget(5000, 30), TANKS.gym())
    assert not result.error and result.params


@pytest.mark.skipif(not sandboxed(), reason="needs the macOS sandbox")
def test_trained_parameters_are_only_opened_in_the_sandbox(tmp_path):
    flag = tmp_path / "opened"
    payload = f"open({str(flag)!r}, 'w')"
    code = learner(
        "class Bomb:\n"
        f"        def __reduce__(self): return (exec, ({payload!r},))\n"
        "    return Bomb()"
    )
    result = train(code, Budget(1000, 10), TANKS.gym())
    assert result.params and not result.error
    idle = Entrant("idle", "class Bot:\n def __init__(s, i): pass\n def tick(s, v): pass")
    b = fight([Entrant("l", code, learner=True, params=result.params), idle], "s")
    assert "PermissionError" in b.fighters[0].error
    assert not flag.exists()


@pytest.mark.parametrize("rl", [False, True])
def test_models_write_improve_and_fight(tmp_path, monkeypatch, capsys, rl):
    code = (
        learner(RUN + "return params + 1")
        if rl
        else "class Bot:\n def __init__(s, i): pass\n def tick(s, v): return {'drive': 1}\n"
    )
    # The first reply is broken; the model fixes it once it has seen a report.
    script = tmp_path / "model.py"
    script.write_text(
        "import sys\np = sys.stdin.read()\n"
        f"good = {code!r}\n"
        "bad = 'x = 1'\n"
        "print('```python\\n' + (good if '# Practice report' in p else bad) + '\\n```')\n"
    )
    config = tmp_path / "contest.toml"
    entries = [("fixer", [sys.executable, str(script)]), ("mute", [sys.executable, "-c", ""])]
    config.write_text(
        "".join(
            f'[[model]]\nname = "{n}"\nprovider = "command"\ncommand = {json.dumps(c)}\n'
            for n, c in entries
        )
    )
    out = tmp_path / "out"
    argv = ["llm-contest", "tanks", "--config", str(config), "--out", str(out)]
    argv += ["--revisions", "1", "--rounds", "2", "--train-ticks", "2000"] + ["--rl"] * rl

    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit, match="--allow-code"):
        cli.main()

    monkeypatch.setattr(sys, "argv", [*argv, "--allow-code"])
    with pytest.raises(SystemExit) as done:
        cli.main()
    assert done.value.code == 1  # "mute" never wrote a bot
    text = capsys.readouterr().out
    assert "2 of 2" in text and "| 1 | house-sniper |" in text
    assert "No bot, so not in the league: mute" in text
    assert ("Untrained" in text) is rl

    (folder,) = out.iterdir()
    assert (folder / "bots" / "fixer.params").exists() is rl
    assert '"battles":[{' in (folder / "replay.html").read_text()
    assert '"params"' not in (folder / "submissions.jsonl").read_text()
