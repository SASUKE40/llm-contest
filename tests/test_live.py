import json
import sys
import urllib.request
from dataclasses import replace

import pytest

from llm_contest import cli, live
from llm_contest.bots import Entrant
from llm_contest.live import Live
from llm_contest.tanks.game import TANKS

IDLE = "class Bot:\n def __init__(s, i): pass\n def tick(s, v): pass"
FAST = replace(TANKS, frame_rate=5000)


def events(url):
    """What the page receives."""
    with urllib.request.urlopen(url + "events", timeout=20) as stream:
        name = None
        for line in stream:
            key, _, value = line.decode().rstrip("\n").partition(": ")
            if key == "event":
                name = value
            elif key == "data":
                yield name, json.loads(value)


@pytest.fixture
def show(monkeypatch):
    monkeypatch.setattr(live, "PAUSE", 0.05)
    monkeypatch.setattr(live, "MIN_SHOWN", 0.05)
    made = []

    def start(game=FAST):
        made.append(Live(game))
        return made[-1]

    yield start
    for one in made:
        one.close()


def test_matches_arrive_frame_by_frame(show):
    seen, frames = [], 0
    for name, data in events(show().url):
        seen.append(name)
        if name == "start":
            battle = data["battles"][0]
            frames = len(battle["frames"])
            assert battle["live"] and len(battle["tanks"]) == 3
        elif name == "frame":
            frames += 1
        elif name == "end":
            assert sum(data["points"]) == pytest.approx(1.5) and "frames" not in data
            break
    assert seen[0] == "start" and frames > 50


def test_the_latest_version_plays_and_old_matches_are_cut_short(show):
    # At normal speed a match takes much longer than this test.
    stage, versions = show(TANKS), 0
    for name, data in events(stage.url):
        if name == "start":
            tanks = data["battles"][0]["tanks"]
            if versions:
                assert tanks == ["me", "house-sniper"]
            if versions == 3:
                break
            versions += 1
            stage.show(Entrant("me", IDLE), f"me: version {versions}")
        elif name == "status":
            assert len(data["lines"]) <= 1  # a newer note about the same bot replaces the old one


def test_a_broken_bot_does_not_stop_the_show(show):
    stage = show()
    stage.show(Entrant("me", "x ="))
    starts = 0
    for name, _ in events(stage.url):
        starts += name == "start"
        if starts == 3:
            break


def test_the_page(show):
    stage = show()
    with urllib.request.urlopen(stage.url, timeout=20) as reply:
        page = reply.read().decode()
    assert (
        "let DATA = {" in page and "EventSource" in page and page.endswith("</script>\n</html>\n")
    )
    assert stage.url.startswith("http://127.0.0.1:")


def test_a_contest_can_be_watched(tmp_path, monkeypatch, capsys):
    bot = tmp_path / "learner.py"
    bot.write_text(
        "def init_params(): return 0\n"
        "def train(env, params):\n"
        "    env.reset(['turret'])\n    while not env.step()[1]: pass\n"
        "    return 1\n"
        "class Bot:\n def __init__(s, i, p): pass\n def tick(s, v): pass\n"
    )
    stages, statuses = [], []

    class Spy(Live):
        def __init__(self, *args):
            super().__init__(*args)
            stages.append(self)

        def show(self, bot, note=""):
            super().show(bot, note)
            statuses.append((bot.params is not None, note))

    monkeypatch.setattr(cli, "Live", Spy)
    monkeypatch.setattr(cli, "keep_showing", lambda: None)
    argv = ["llm-contest", "tanks", "--rl", "--allow-code", "--no-models", "--bot", str(bot)]
    argv += ["--train-ticks", "3000", "--rounds", "1", "--out", str(tmp_path / "out")]
    monkeypatch.setattr(sys, "argv", [*argv, "--watch", "--no-open", "--port", "0"])
    with pytest.raises(SystemExit) as done:
        cli.main()
    assert done.value.code == 0 and "Watch live at http://127.0.0.1:" in capsys.readouterr().out
    assert statuses[0] == (False, "learner: a new program")
    assert statuses[1][0] and "of 3,000 ticks" in statuses[1][1]
    assert statuses[-1] == (True, "learner: the final version")
    assert "| Rank | Tank |" in stages[0]._status["table"]
