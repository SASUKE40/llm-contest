import json
import random
import sys

import pytest

from llm_contest import cli
from llm_contest.config import Model
from llm_contest.games import COLUMNS, ROWS, ConnectFour, IllegalMove
from llm_contest.players import Reply
from llm_contest.tournament import game_standings, play_match, run_tournament


def played(moves):
    g = ConnectFour()
    for m in moves:
        g.play(str(m))
    return g


@pytest.mark.parametrize(
    "moves, outcome",
    [
        ([1, 1, 2, 2, 3, 3, 4], (1.0, 0.0)),  # horizontal
        ([1, 2, 1, 2, 1, 2, 1], (1.0, 0.0)),  # vertical
        ([7, 1, 1, 2, 2, 3, 3, 4], (0.0, 1.0)),  # horizontal, second player
        ([1, 2, 2, 3, 3, 4, 3, 4, 4, 6, 4], (1.0, 0.0)),  # rising diagonal
        ([7, 6, 6, 5, 5, 4, 5, 4, 4, 2, 4], (1.0, 0.0)),  # falling diagonal
        ([1, 2, 1, 2, 1, 2, 7, 2], (0.0, 1.0)),  # vertical, second player
        ([1, 1, 2, 2, 3, 3], None),
    ],
)
def test_wins(moves, outcome):
    assert played(moves).outcome == outcome


def brute_force_winner(g):
    grid = {(c, r): p for c, col in enumerate(g.columns) for r, p in enumerate(col)}
    for (c, r), p in grid.items():
        for dc, dr in [(1, 0), (0, 1), (1, 1), (1, -1)]:
            if all(grid.get((c + i * dc, r + i * dr)) == p for i in range(4)):
                return p
    return None


def test_random_games_agree_with_a_full_board_search():
    rng, seen = random.Random(0), set()
    for _ in range(3000):
        g = ConnectFour()
        while g.outcome is None:
            assert brute_force_winner(g) is None
            g.play(str(rng.choice([c + 1 for c in range(COLUMNS) if len(g.columns[c]) < ROWS])))
        expected = {0: (1.0, 0.0), 1: (0.0, 1.0), None: (0.5, 0.5)}[brute_force_winner(g)]
        assert g.outcome == expected
        seen.add(g.outcome)
    assert len(seen) == 3  # wins for both sides and draws all came up


def test_illegal_moves_leave_the_board_alone():
    g = played([1] * 6)
    for bad in ["1", "0", "8", "-1", "x", "", "²"]:
        with pytest.raises(IllegalMove):
            g.play(bad)
    assert g.moves == [1] * 6


A, B, C = (Model(name=n, provider="command", command=("x",)) for n in "abc")


@pytest.fixture
def scripted(monkeypatch):
    """Answer each model's requests from a function of the prompt."""

    def install(**brains):
        def ask(model, prompt):
            return Reply(text=brains[model.name](prompt))

        monkeypatch.setattr("llm_contest.tournament.ask", ask)

    return install


def crash(prompt):
    raise RuntimeError("down")


def test_one_illegal_move_is_forgiven(scripted):
    scripted(
        a=lambda p: "ANSWER: 1" if "rejected" in p else "ANSWER: 9",
        b=lambda p: "ANSWER: 2",
    )
    match = play_match((A, B), "connect4", 1)
    assert match.points == (1.0, 0.0) and match.forfeited_by is None
    assert sum(bool(t.problem) for t in match.turns) == 4


def test_two_illegal_moves_forfeit(scripted):
    scripted(a=lambda p: "ANSWER: 1", b=lambda p: "I resign")
    match = play_match((A, B), "connect4", 1)
    assert match.points == (1.0, 0.0) and match.forfeited_by == "b"
    assert len(match.turns) == 3


def test_everyone_moves_first_and_errors_only_unrank_the_culprit(scripted):
    scripted(a=lambda p: "ANSWER: 1", b=lambda p: "ANSWER: 2", c=crash)
    matches = run_tournament([A, B, C], "connect4")
    assert len(matches) == 6 and sum(m.points is None for m in matches) == 4
    table = {s.model: s for s in game_standings(matches)}
    # a and b each win when they move first
    assert (table["a"].rank, table["a"].points, table["a"].played) == (1, 1.0, 2)
    assert (table["b"].rank, table["b"].wins, table["b"].losses) == (1, 1, 1)
    assert table["c"].rank is None and table["c"].errors == 4


def test_play_end_to_end(tmp_path, monkeypatch, capsys):
    # "stacker" always plays column 1; "mute" never gives a legal move
    config = tmp_path / "contest.toml"
    config.write_text(
        "".join(
            f'[[model]]\nname = "{n}"\nprovider = "command"\n'
            f"command = {json.dumps([sys.executable, '-c', s])}\n"
            for n, s in [("stacker", "print('ANSWER: 1')"), ("mute", "print('hm')")]
        )
    )
    argv = ["llm-contest", "play", "connect4", "--config", str(config), "--out", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as done:
        cli.main()
    assert done.value.code == 0
    out = capsys.readouterr().out
    assert "2 matches of connect4, up to 84 moves" in out
    assert "| 1 | stacker | 2/2 | 2 | 0 | 0 | 0 | 0 |" in out
    assert "| 2 | mute | 0/2 | 0 | 0 | 2 | 2 | 0 |" in out

    monkeypatch.setattr(sys, "argv", [*argv, "--model", "mute"])
    with pytest.raises(SystemExit, match="at least 2"):
        cli.main()
