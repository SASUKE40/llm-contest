import math

import pytest

from llm_contest.tanks import arena as a
from llm_contest.tanks.arena import Arena, Command, Shell, Wall


def open_field(*places):
    """An arena without walls and with tanks at the given places, facing right."""
    field = Arena(len(places), "test")
    field.walls = []
    for t, (x, y) in zip(field.tanks, places, strict=True):
        t.x, t.y, t.heading, t.gun = x, y, 0.0, 0.0
    return field


@pytest.mark.parametrize("count", [2, 3, 5, a.MAX_TANKS])
def test_maps_are_symmetric_and_leave_room_to_drive(count):
    for seed in range(40):
        field = Arena(count, str(seed))
        assert field.walls
        for i, w in enumerate(field.walls):
            twin = (a.WIDTH - w.x - w.w, a.HEIGHT - w.y - w.h)
            assert any(twin == pytest.approx((o.x, o.y)) for o in field.walls)
            assert a.GAP <= w.x and w.x + w.w <= a.WIDTH - a.GAP
            assert a.GAP <= w.y and w.y + w.h <= a.HEIGHT - a.GAP
            assert not any(w.near(o, a.GAP - 0.001) for o in field.walls[:i])
        assert all(field._free(t, t.x, t.y) for t in field.tanks)


def test_shell_hits_and_pays_back():
    field = open_field((100, 300), (300, 300))
    field.step({0: Command(fire=2)})
    assert field.tanks[0].energy == 98 and field.tanks[0].reload == 20
    while field.shells:
        field.step({})
    assert field.tanks[1].energy == 100 - a.shell_damage(2)
    assert field.tanks[0].energy == 98 + 4
    assert [e["type"] for e in field.view(field.tanks[0])["events"]] == ["hit"]
    assert field.view(field.tanks[0])["events"] == []


def test_fast_shells_do_not_skip_through_a_tank():
    for offset in range(20):
        field = open_field((100, 300), (300 + offset, 300 + 19.9))
        field.step({0: Command(fire=1)})
        while field.shells:
            field.step({})
        assert field.tanks[0].hits == 1


def test_reload_limits_the_rate_of_fire():
    field = open_field((100, 100), (900, 600))
    for _ in range(41):
        field.step({0: Command(fire=2)})
    assert field.tanks[0].shots == 3  # ticks 1, 21 and 41


def test_walls_block_sight_shells_and_tanks():
    field = open_field((100, 300), (500, 300))
    field.walls = [Wall(300, 200, 60, 200)]
    assert field.view(field.tanks[0])["enemies"] == []
    for _ in range(100):
        field.step({0: Command(drive=1, fire=1)})
    assert field.tanks[1].energy == 100
    assert field.tanks[0].x <= 300 - a.RADIUS


def test_tanks_never_overlap_or_leave_the_field():
    field = Arena(4, "crowd")
    for tick in range(600):
        field.step({i: Command(drive=1, turn=0.05 * math.sin(tick / 9 + i)) for i in range(4)})
        for i, t in enumerate(field.tanks):
            assert a.RADIUS <= t.x <= a.WIDTH - a.RADIUS
            assert a.RADIUS <= t.y <= a.HEIGHT - a.RADIUS
            assert all(w.distance(t.x, t.y) >= a.RADIUS for w in field.walls)
            for o in field.tanks[:i]:
                assert math.hypot(t.x - o.x, t.y - o.y) >= 2 * a.RADIUS


def test_zone_ends_every_battle():
    field = Arena(2, "idle")
    while not field.over:
        field.step({})
    assert field.tick < a.MAX_TICKS
    assert {t.cause for t in field.tanks} == {"zone"}


def test_own_shell_is_harmless_and_others_are_visible():
    field = open_field((100, 100), (800, 100))
    field.shells = [Shell(0, 200, 100, math.pi, 1)]
    assert len(field.view(field.tanks[1])["shells"]) == 1
    assert field.view(field.tanks[0])["shells"] == []
    for _ in range(20):
        field.step({})
    assert field.tanks[0].energy == 100


@pytest.mark.parametrize(
    "bad", [1, [], {"speed": 1}, {"drive": "1"}, {"drive": None}, {"fire": math.nan}, {"turn": 1e999}]
)
def test_bad_commands_are_refused(bad):
    with pytest.raises(ValueError):
        Command.parse(bad)
