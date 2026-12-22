import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from llm_contest import bots
from llm_contest.bots import Entrant
from llm_contest.sandbox import ENV, python_command, sandboxed
from llm_contest.tanks.battle import fight

IDLE = Entrant("idle", "class Bot:\n def __init__(s, i): pass\n def tick(s, v): pass")


def bot(tick="pass", init="pass", top=""):
    body = f"{top}\nclass Bot:\n def __init__(s, info):\n  {init}\n def tick(s, view):\n  {tick}\n"
    return Entrant("bad", body)


@pytest.mark.parametrize(
    "entrant, error",
    [
        (bot("1 / 0"), "ZeroDivisionError"),
        (bot("return {'drive': float('nan')}"), "finite"),
        (bot("return {'dirve': 1}"), "dirve"),
        (bot("return object()"), "TypeError"),
        (bot("raise SystemExit"), "SystemExit"),
        (bot("import os; os._exit(0)"), "stopped"),
        (bot("import os; os.write(1, b'junk\\n')"), "invalid data"),
        (bot("import os; os.write(1, b'x' * 300000)"), "too long"),
        (bot(init="info['nope']"), "KeyError"),
        (bot(top="x ="), "SyntaxError"),
        (Entrant("bad", "x = 1"), "Bot"),
    ],
)
def test_a_broken_bot_loses_and_says_why(entrant, error):
    b = fight([entrant, IDLE], "s")
    bad, idle = b.fighters
    assert (bad.points, idle.points) == (0.0, 1.0)
    assert error in bad.error and bad.cause == "error" and not idle.error


def test_a_slow_bot_loses(monkeypatch):
    monkeypatch.setattr(bots, "TICK_LIMIT", 0.3)
    start = time.monotonic()
    b = fight([bot("while True: pass"), IDLE], "s")
    assert "no reply" in b.fighters[0].error and b.fighters[1].points == 1
    assert time.monotonic() - start < 5


def test_total_thinking_time_is_limited(monkeypatch):
    monkeypatch.setattr(bots, "BATTLE_LIMIT", 0.2)
    b = fight([bot("import time; time.sleep(0.02)"), IDLE], "s")
    assert "thinking time" in b.fighters[0].error


def test_printing_and_numpy_are_fine():
    noisy = bot("print('x' * 1000); return {'drive': np.float32(0.5)}", top="import numpy as np")
    b = fight([noisy, IDLE], "s")
    assert not b.fighters[0].error


def test_battles_are_repeatable():
    rng = bot("return {'drive': random.uniform(-1, 1), 'turn': 1, 'fire': 1}", top="import random")
    assert fight([rng, IDLE], "s", record=True) == fight([rng, IDLE], "s", record=True)


def test_generated_code_gets_no_environment(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "secret")
    code = "import os; print('ANTHROPIC_API_KEY' in os.environ)"
    done = subprocess.run(
        [*python_command(), "-c", code], capture_output=True, text=True, env=ENV, cwd="/", check=True
    )
    assert done.stdout.strip() == "False"


@pytest.mark.skipif(not sandboxed(), reason="needs the macOS sandbox")
@pytest.mark.parametrize(
    "code",
    [
        f"open({str(Path(__file__).resolve())!r}).read()",
        f"import os; os.listdir({str(Path.home())!r})",
        "open('/tmp/llm-contest-test', 'w')",
        "import socket; socket.create_connection(('127.0.0.1', 9), 1)",
        "import os; os.fork()",
        "import subprocess; subprocess.run(['/usr/bin/true'])",
        "import os; os.kill(VICTIM, 15)",
    ],
)
def test_sandbox_blocks(code):
    victim = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        done = subprocess.run(
            [*python_command(), "-c", code.replace("VICTIM", str(victim.pid))],
            capture_output=True,
            text=True,
            env=ENV,
            cwd="/",
            check=False,
        )
        assert done.returncode and "Operation not permitted" in done.stderr
        assert victim.poll() is None
    finally:
        victim.kill()
        victim.wait()
    assert not os.path.exists("/tmp/llm-contest-test")


def test_a_recording_includes_the_end():
    for seed in "abcd":
        b = fight([bot("return {'fire': 3}"), IDLE], seed, record=True)
        tick, _, tanks, _ = b.frames[-1]
        assert tick == b.ticks
        assert [bool(t) for t in tanks] == [not f.cause for f in b.fighters]
