import json
import math
import re
import sys
import time
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from llm_contest import bots, cli
from llm_contest.bots import Entrant
from llm_contest.config import ConfigError
from llm_contest.sandbox import sandboxed
from llm_contest.tees import battle, game
from llm_contest.tees.game import TEES
from llm_contest.training import Budget, train

pytest.importorskip("teeunit.lockstep", reason="needs teeunit; see the README")

from llm_contest.tees import match as m
from llm_contest.tees.battle import engine_files, fight, fight_all
from llm_contest.tees.house import house_bots
from llm_contest.tees.match import Match, parse

IDLE = Entrant("idle", "class Bot:\n def __init__(s, i): pass\n def tick(s, v): pass")
HOUSE = {b.name.removeprefix("house-"): b for b in house_bots()}


def bot(tick="pass", init="pass", top=""):
    body = f"{top}\nclass Bot:\n def __init__(s, info):\n  {init}\n def tick(s, view):\n  {tick}\n"
    return Entrant("bad", body)


def match(players=2, seed="s", **options):
    return Match(players, seed, engine_files(), **options)


def test_the_prompt_uses_the_real_numbers():
    assert (game.TURNS, game.HOLD, game.MAX_TEES) == (m.TURNS, m.HOLD, m.MAX_TEES)
    assert game.MAPS == m.MAPS
    for text in (game.RULES, game.ENV, game.INTRO, game.RL_INTRO, TEES.speed):
        assert "@" not in text and "{{" not in text


@pytest.mark.parametrize("name", m.MAPS)
def test_a_match_is_as_the_prompt_says(name):
    e = match(3, map=name)
    info, view = e.info(1), e.view(1)
    assert info["id"] == 1 and info["map_name"] == name and info["turns"] == 600
    assert all(info["map"][int(p["y"] // 32)][int(p["x"] // 32)] == " " for p in info["pickups"])
    assert {p["kind"] for p in info["pickups"]} <= {
        "health",
        "armor",
        "shotgun",
        "grenade",
        "laser",
    }
    tee = {"id", "x", "y", "vx", "vy", "aim", "move", "weapon", "hook", "hook_x", "hook_y"}
    tee |= {"hooked", "grounded", "air_jump", "since_shot"}
    assert set(view["me"]) == tee | {"health", "armor", "ammo", "weapons"}
    assert view["me"]["health"] == 10 and view["me"]["weapons"] == [1, 2]
    keys = {"turn", "me", "others", "shots", "lasers", "pickups", "hits", "scores"}
    assert set(view) == keys and set(view["scores"][0]) == {"score", "kills", "deaths"}
    for documented in tee | keys | {"clear", "health", "armor", "ammo", "weapons", *info}:
        assert f'"{documented}"' in game.RULES
    json.dumps([info, view])


def test_aiming_only_needs_a_direction():
    small, large = parse({"aim_x": 0.5, "aim_y": -0.5}), parse({"aim_x": 9e9, "aim_y": -9e9})
    assert small == large
    assert math.atan2(small["aim_y"], small["aim_x"]) == pytest.approx(-math.pi / 4)


@pytest.mark.parametrize(
    "bad", [1, [], {"aim": 1}, {"move": "1"}, {"fire": None}, {"aim_x": math.nan}, {"jump": 1e999}]
)
def test_bad_actions_are_refused(bad):
    with pytest.raises(ValueError):
        parse(bad)


def test_the_dead_come_back_soon():
    e, program = match(seed="deaths"), {}
    exec(HOUSE["fighter"].code, program)  # noqa: S102 - our own bot
    fighter = program["Bot"](e.info(0))
    gone = [0]
    while not e.over:
        gone[-1] += e.view(1)["me"] is None
        if gone[-1] and e.view(1)["me"]:
            gone.append(0)
        e.step({0: parse(fighter.tick(e.view(0)))})
    waits = [g for g in gone[:-1] if g]
    assert len(waits) >= 2 and set(waits) <= {5, 6}


def test_points():
    e = match(4)
    e.engine.scores = lambda: [m_score(s) for s in (3, 1, 1, -2)]
    assert e.points() == [1.0, 0.5, 0.5, 0.0]
    assert e.points({0}) == pytest.approx([0.0, 5 / 6, 5 / 6, 1 / 3])
    del e.engine.scores


def m_score(score):
    from teeunit.lockstep import Score

    return Score(score, 0, 0)


@pytest.mark.parametrize(
    "entrant, error",
    [
        (bot("1 / 0"), "ZeroDivisionError"),
        (bot("return {'move': float('nan')}"), "finite"),
        (bot("return {'mvoe': 1}"), "mvoe"),
        (bot("import os; os._exit(0)"), "stopped"),
        (bot(init="info['nope']"), "KeyError"),
        (bot(top="x ="), "SyntaxError"),
    ],
)
def test_a_broken_bot_loses_and_says_why(entrant, error):
    b = fight([entrant, IDLE], "s")
    bad, idle = b.fighters
    assert (bad.points, idle.points) == (0.0, 1.0)
    assert error in bad.error and not idle.error and b.turns < 5


def test_a_slow_bot_loses(monkeypatch):
    monkeypatch.setattr(bots, "BATTLE_LIMIT", 0.2)
    b = fight([bot("import time; time.sleep(0.02)"), IDLE], "s")
    assert "thinking time" in b.fighters[0].error and b.fighters[1].points == 1


def test_house_bots_get_better_and_matches_repeat():
    dummy, hunter, fighter = HOUSE["dummy"], HOUSE["hunter"], HOUSE["fighter"]
    pairs = [(dummy, hunter), (dummy, fighter), (hunter, fighter)]
    card = [([*pair], f"h{i}", i == 0) for pair in pairs for i in range(8)]
    done = []
    battles = fight_all(card, 4, lambda n, total: done.append((n, total)))
    assert done[-1] == (24, 24)
    assert not any(f.error for b in battles for f in b.fighters)
    assert len({b.map for b in battles}) > 2
    for k in range(3):
        assert sum(b.fighters[1].points for b in battles[8 * k : 8 * k + 8]) >= 6
    assert battles[:3] == fight_all(card[:3], 3)  # in new processes
    assert battles[0].frames and not battles[1].frames


def test_everyone_at_once():
    b = fight([HOUSE["fighter"], *[HOUSE["hunter"]] * 7], "all", record=True)
    assert not any(f.error for f in b.fighters) and sum(f.kills for f in b.fighters) > 5
    assert len(b.frames) == 601 and b.frames[-1][4] == [f.score for f in b.fighters]


LEARNER = """
import numpy as np
def init_params(): return np.zeros(1)
def train(env, params):
    {}
class Bot:
    def __init__(self, info, params): self.p = params
    def tick(self, view):
        if self.p[0] == 0: raise RuntimeError("untrained")
        return {{"move": self.p[0], "jump": np.bool_(True), "fire": np.int64(1)}}
"""


def test_training_in_the_real_game():
    code = LEARNER.format(
        "me = lambda info: Bot(info, params + 1)\n"
        "    env.reset([me, 'hunter', 'fighter'], map='dm3', turns=50)\n"
        "    assert env.info['players'] == 4 and env.info['map_name'] == 'dm3'\n"
        "    done = False\n"
        "    while not done: view, done, points = env.step({'move': np.float32(1)})\n"
        "    assert 0 <= points <= 1 and view['turn'] == 50\n"
        "    env.reset(['dummy'])\n"
        "    while not env.step()[1]: pass\n"
        "    env.log('left', env.ticks_left)\n"
        "    return params + 1"
    )
    result = train(code, Budget(5000, 30), TEES.gym())
    assert not result.error and result.ticks == 650 and result.log == ("left 4350",)
    trained = Entrant("l", code, learner=True, params=result.params)
    assert not fight([trained, IDLE], "s").fighters[0].error
    assert "untrained" in fight([Entrant("l", code, learner=True), IDLE], "s").fighters[0].error


def test_the_turn_budget_is_enforced():
    code = LEARNER.format(
        "env.save(params + 1)\n    while True:\n"
        "        env.reset(['dummy'])\n        while not env.step()[1]: pass"
    )
    result = train(code, Budget(1000, 30), TEES.gym())
    assert result.ticks == 1000 and result.params and "ran out" in result.log[-1]


@pytest.mark.skipif(not sandboxed(), reason="needs the macOS sandbox")
def test_training_can_read_only_the_game():
    library = engine_files()["library"]
    code = LEARNER.format(
        f"import os\n    open({library!r}, 'rb').read(4)\n"
        f"    for act in (lambda: os.listdir({str(Path.home())!r}),\n"
        f"                lambda: open({str(Path(__file__).resolve())!r}).read(),\n"
        f"                lambda: open({library!r}, 'ab')):\n"
        "        try: act()\n"
        "        except PermissionError: continue\n"
        "        raise AssertionError('not blocked')\n"
        "    return params + 1"
    )
    result = train(code, Budget(1000, 30), TEES.gym())
    assert not result.error and result.params


def test_without_teeunit_the_command_explains_itself(monkeypatch):
    engine_files.cache_clear()
    monkeypatch.setitem(sys.modules, "teeunit.lockstep", None)
    with pytest.raises(ConfigError, match="needs teeunit"):
        battle.engine_files()


@pytest.mark.parametrize("rl", [False, True])
def test_models_write_improve_and_fight(tmp_path, monkeypatch, capsys, rl):
    code = (
        LEARNER.format(
            "env.reset(turns=20)\n    while not env.step()[1]: pass\n    return params + 1"
        )
        if rl
        else "class Bot:\n def __init__(s, i): pass\n def tick(s, v): return {'move': 1}\n"
    )
    script = tmp_path / "model.py"
    script.write_text(
        "import sys\np = sys.stdin.read()\n"
        "assert 'Teeworlds' in p\n"
        f"good = {code!r}\n"
        "print('```python\\n' + (good if '# Practice report' in p else 'x = 1') + '\\n```')\n"
    )
    config = tmp_path / "contest.toml"
    command = json.dumps([sys.executable, str(script)])
    config.write_text(
        f'[[model]]\nname = "fixer</script>"\nprovider = "command"\ncommand = {command}\n'
    )
    out = tmp_path / "out"
    argv = ["llm-contest", "tees", "--config", str(config), "--out", str(out), "--allow-code"]
    argv += ["--revisions", "1", "--rounds", "2", "--train-ticks", "2000"] + ["--rl"] * rl
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as done:
        cli.main()
    assert done.value.code == 0
    text = capsys.readouterr().out
    assert "| Rank | Tee | Score | Duels | Melee | Kills / deaths |" in text
    assert "2 of 2" in text and "| 1 | house-fighter |" in text
    assert ("| Tee | Untrained | Trained | Turns |" in text) is rl
    (folder,) = out.iterdir()
    page = (folder / "replay.html").read_text()
    data = json.loads(re.search(r"let DATA = (.*);\n", page)[1])
    assert page.count("</script>") == 1
    assert set(data["maps"]) == {b["map"] for b in data["battles"]}
    assert '"frames"' not in (folder / "battles.jsonl").read_text()
    assert np.isfinite(data["battles"][0]["points"]).all()


def test_the_real_game_shows_the_same_kind_of_match():
    pytest.importorskip("teeunit.lockstep.live")
    from llm_contest.live import Live
    from llm_contest.tees.stage import Stage

    stage = Stage(8395)
    frames = []

    def on_frame(battle, frame):
        frames.append(frame)
        return len(frames) < 12

    start = time.monotonic()
    battle = stage.fight(TEES.house_bots(), "stage", on_frame=on_frame)
    assert not battle.finished and len(battle.walls) > 10
    assert time.monotonic() - start > 1.8  # warm-up and 11 turns at 10 per second
    assert all(len(tees) == 3 for tees, *_ in frames)

    live = Live(TEES, 0, stage)  # it plays its matches there, and closes it
    try:
        assert live._started.wait(20)
        assert live._match["battles"][0]["tees"] == [b.name for b in TEES.house_bots()]
    finally:
        live.close()


def test_the_real_game_can_show_the_whole_map():
    from llm_contest.tees.stage import Stage

    asked = []
    stage = object.__new__(Stage)  # without a server
    stage._server = SimpleNamespace(open_game=lambda **options: asked.append(options))
    stage.whole_map = False
    stage.open_window()
    stage.whole_map = True
    stage.open_window()
    assert asked == [{}, {"whole_map": True}]

    stage._server = SimpleNamespace(open_game=lambda: None)  # an older teeunit
    with pytest.raises(ConfigError, match="newer teeunit"):
        stage.open_window()


def test_a_match_on_another_official_map(tmp_path, monkeypatch, capsys):
    # Not the house bots: they need too long to find their way on a map this large.
    card = [([IDLE, replace(IDLE, name="other")], "elsewhere", True)]
    battle = replace(TEES, fight_all=partial(TEES.fight_all, map="ctf5")).fight_all(card)[0]
    assert battle.map == "ctf5" and battle.turns == 600 and len(battle.walls) > 20
    assert not any(f.error for f in battle.fighters)

    argv = ["llm-contest", "tees", "--allow-code", "--no-models", "--map", "nowhere"]
    argv += ["--bot", "examples/es_tee.py", "--out", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as done:
        cli.main()
    assert "unknown map 'nowhere'" in str(done.value.code) and not list(tmp_path.iterdir())


def test_capture_the_flag():
    seen = []
    four = [replace(IDLE, name=str(i)) for i in range(4)]
    done = fight(four, "flags", map="ctf5", ctf=True, on_frame=lambda b, f: seen.append(f) or True)
    assert done.finished and [f.points for f in done.fighters] == [0.5] * 4
    teams = seen[-1][5]
    assert teams["sides"] == [0, 1, 0, 1] and teams["scores"] == [0, 0]
    red, blue = teams["flags"]
    assert red[0] < blue[0] and red[2] == blue[2] == -1
    # Teammates are left out of a player's view, and the next deathmatch is an ordinary one.
    flags = Match(4, "flags", battle.with_map(engine_files(), "ctf5"), "ctf5", ctf=True)
    assert {t["id"] for i in (0, 2) for t in flags.view(i)["others"]} <= {1, 3}
    assert match(4).sides is None
