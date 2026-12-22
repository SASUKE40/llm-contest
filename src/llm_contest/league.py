"""Fight the finished bots against each other and rank them."""

from collections.abc import Callable
from dataclasses import dataclass
from itertools import combinations

from .bots import Entrant
from .game import Card, Game
from .workshop import Submission


@dataclass(frozen=True)
class Standing:
    rank: int
    name: str
    score: float  # average of duels and melee, 0 to 100
    duels: float
    melee: float | None
    stat: str
    crashes: int


def schedule(entrants: list[Entrant], rounds: int, seed: str) -> Card:
    """`rounds` duels per pair, plus as many battles with everyone if there are three or more.

    Duels swap seats every round, and in a melee the seats rotate. One duel per pair and the first few
    melees are recorded for the replay page.
    """
    card = [
        (list(pair)[:: 1 if i % 2 else -1], f"{seed}-duel-{i}", i == 0)
        for pair in combinations(entrants, 2)
        for i in range(rounds)
    ]
    if len(entrants) > 2:
        for i in range(rounds):
            turn = i % len(entrants)
            card.append((entrants[turn:] + entrants[:turn], f"{seed}-melee-{i}", i < 3))
    return card


def run_league(
    entrants: list[Entrant],
    rounds: int,
    seed: str,
    game: Game,
    jobs: int = 4,
    on_done: Callable[[int, int], None] | None = None,
) -> list:
    if not 2 <= len(entrants) <= game.max_players:
        raise ValueError(f"a league needs 2 to {game.max_players} {game.piece}s")
    return game.fight_all(schedule(entrants, rounds, seed), jobs, on_done)


def replay(battles: list, game: Game) -> str:
    """A web page with the recorded battles, the largest first."""
    recorded = sorted((b for b in battles if b.frames), key=lambda b: -len(b.fighters))
    return game.replay_page(game.page_data(recorded))


def league_standings(battles: list, game: Game) -> list[Standing]:
    rows = []
    for name in dict.fromkeys(f.name for b in battles for f in b.fighters):
        mine = [(len(b.fighters), f) for b in battles for f in b.fighters if f.name == name]
        duels = [f.points for n, f in mine if n == 2]
        melee = [f.points for n, f in mine if n > 2]
        parts = [100 * sum(p) / len(p) for p in (duels, melee) if p]
        rows.append(
            {
                "name": name,
                "score": round(sum(parts) / len(parts), 6),
                "duels": parts[0],
                "melee": parts[1] if melee else None,
                "stat": game.show_stat([f for _, f in mine]),
                "crashes": sum(bool(f.error) for _, f in mine),
            }
        )
    table = [Standing(rank=1 + sum(o["score"] > r["score"] for o in rows), **r) for r in rows]
    return sorted(table, key=lambda s: (s.rank, s.name))


def league_markdown(battles: list, submissions: list[Submission], game: Game) -> str:
    def show(value, form="{:.1f}"):
        return "–" if value is None else form.format(value)

    piece, unit = game.piece.capitalize(), game.unit.capitalize()
    subs = {s.name: s for s in submissions}
    table = league_standings(battles, game)
    lines = [
        f"| Rank | {piece} | Score | Duels | Melee | {game.stat} | Crashes | Version | Cost |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in table:
        sub = subs.get(s.name)
        version = f"{sub.best + 1} of {len(sub.versions)}" if sub else "–"
        lines.append(
            f"| {s.rank} | {s.name} | {s.score:.1f} | {show(s.duels)} | {show(s.melee)} "
            f"| {s.stat} | {s.crashes} | {version} "
            f"| {show(sub.cost if sub else None, '${:.4f}')} |"
        )

    names = [s.name for s in table]
    lines += ["", "Duel points won by the row against the column:", ""]
    lines += [f"| | {' | '.join(names)} |", "|---|" + "---:|" * len(names)]
    for row in names:
        cells = []
        for column in names:
            points = [
                f.points
                for b in battles
                if len(b.fighters) == 2 and {f.name for f in b.fighters} == {row, column}
                for f in b.fighters
                if f.name == row
            ]
            cells.append(f"{sum(points):g}/{len(points)}" if points else "–")
        lines.append(f"| {row} | {' | '.join(cells)} |")

    learners = [(s.name, s.versions[s.best]) for s in submissions if s.versions]
    learners = [(name, v) for name, v in learners if v.training]
    if learners:
        lines += [
            "",
            "Practice score (0 to 1) against the house bots, before and after training:",
            "",
            f"| {piece} | Untrained | Trained | {unit} | Training time |",
            "|---|---:|---:|---:|---:|",
        ]
        lines += [
            f"| {name} | {v.untrained:.2f} | {v.score:.2f} | {v.training.ticks:,} "
            f"| {v.training.seconds:.0f}s |"
            for name, v in learners
        ]

    problems = [(s.name, p) for s in submissions for p in s.problems]
    if problems:
        lines += ["", "Problems while writing the bots:", ""]
        lines += [f"- {name}: {' '.join(p.split())}" for name, p in problems]
    return "\n".join(lines) + "\n"
