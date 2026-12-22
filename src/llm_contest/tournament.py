"""Play every contestant against every other and rank them by results."""

import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from itertools import permutations

from .config import Model
from .games import GAMES, IllegalMove
from .graders import final_answer
from .players import ask, cost_of

TRIES = 2  # an illegal move gets one more chance, then forfeits the match


@dataclass(frozen=True)
class Turn:
    model: str
    move: str | None
    problem: str  # why the move was rejected, or "" if it was played
    seconds: float
    input_tokens: int | None
    output_tokens: int | None
    cost: float | None
    response: str


@dataclass
class Match:
    game: str
    players: tuple[str, ...]  # in seat order
    round: int
    points: tuple[float, ...] | None = None  # None when an error voided the match
    ending: str = ""
    forfeited_by: str | None = None
    error_by: str | None = None
    board: str = ""
    turns: list[Turn] = field(default_factory=list)


@dataclass(frozen=True)
class GameStanding:
    rank: int | None  # None when the model's own errors voided a match, or it finished none
    model: str
    points: float
    played: int
    wins: int
    draws: int
    losses: int
    forfeits: int
    errors: int
    cost: float | None


def schedule(models: list[Model], game: str, rounds: int) -> list[tuple[tuple[Model, ...], int]]:
    """Every seating order of every group, so nobody gains from always moving first."""
    seats = GAMES[game].seats
    return [(p, r) for r in range(1, rounds + 1) for p in permutations(models, seats)]


def play_match(players: tuple[Model, ...], game: str, round_: int) -> Match:
    state = GAMES[game]()
    match = Match(game, tuple(p.name for p in players), round_)
    while state.outcome is None and match.forfeited_by is None:
        model, problem = players[state.turn], ""
        for _ in range(TRIES):
            prompt = state.prompt()
            if problem:
                prompt += f"\n\nYour previous reply was rejected: {problem}. Try again."
            start = time.monotonic()
            try:
                reply = ask(model, prompt)
            except Exception as e:  # noqa: BLE001 - one failure must not end the tournament
                match.error_by = model.name
                match.ending = f"void: {model.name}: {type(e).__name__}: {e}"[:500]
                match.board = state.board()
                return match
            seconds = time.monotonic() - start
            move = final_answer(reply.text)
            try:
                if move is None:
                    raise IllegalMove("no ANSWER line")
                state.play(move)
                problem = ""
            except IllegalMove as e:
                problem = f"{e} ({reply.note})" if reply.note else str(e)
            match.turns.append(
                Turn(
                    model.name,
                    move,
                    problem,
                    seconds,
                    reply.input_tokens,
                    reply.output_tokens,
                    cost_of(model, reply),
                    reply.text,
                )
            )
            if not problem:
                break
        else:
            match.forfeited_by = model.name

    match.board = state.board()
    if match.forfeited_by:
        others = len(players) - 1
        match.points = tuple(0.0 if p is model else 1.0 / others for p in players)
        match.ending = f"{model.name} forfeits: {problem}"
    else:
        match.points = state.outcome
        best = max(match.points)
        winners = [p.name for p, pts in zip(players, match.points, strict=True) if pts == best]
        match.ending = f"{winners[0]} wins" if len(winners) == 1 else "draw"
    return match


def run_tournament(
    models: list[Model],
    game: str,
    rounds: int = 1,
    jobs: int = 4,
    on_done: Callable[[Match], None] = lambda m: None,
) -> list[Match]:
    with ThreadPoolExecutor(jobs) as pool:
        futures = [pool.submit(play_match, p, game, r) for p, r in schedule(models, game, rounds)]
        matches = []
        for future in as_completed(futures):
            matches.append(future.result())
            on_done(matches[-1])
    return sorted(matches, key=lambda m: (m.players, m.round))


def game_standings(matches: list[Match]) -> list[GameStanding]:
    """Rank by points per finished match. Equal results share a rank."""
    rows = []
    for name in sorted({p for m in matches for p in m.players}):
        mine = [m for m in matches if name in m.players]
        scores = [(m.points[m.players.index(name)], max(m.points)) for m in mine if m.points]
        shared = [m.points.count(max(m.points)) > 1 for m in mine if m.points]
        draws = sum(p == best and tie for (p, best), tie in zip(scores, shared, strict=True))
        wins = sum(p == best and not tie for (p, best), tie in zip(scores, shared, strict=True))
        costs = [t.cost for m in mine for t in m.turns if t.model == name]
        rows.append(
            {
                "model": name,
                "points": sum(p for p, _ in scores),
                "played": len(scores),
                "wins": wins,
                "draws": draws,
                "losses": len(scores) - wins - draws,
                "forfeits": sum(m.forfeited_by == name for m in mine),
                "errors": sum(m.error_by == name for m in mine),
                "cost": sum(costs) if costs and None not in costs else None,
            }
        )

    def rate(r):
        return r["points"] / r["played"] if r["played"] else 0.0

    ranked = [r for r in rows if r["played"] and not r["errors"]]
    table = [
        GameStanding(
            rank=1 + sum(rate(o) > rate(r) for o in ranked) if r in ranked else None, **r
        )
        for r in rows
    ]
    return sorted(table, key=lambda s: (s.rank is None, s.rank or 0, s.model))


def game_markdown(matches: list[Match]) -> str:
    lines = [
        "| Rank | Model | Points | Won | Drawn | Lost | Forfeits | Errors | Cost |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in game_standings(matches):
        lines.append(
            f"| {s.rank or '–'} | {s.model} | {s.points:g}/{s.played} | {s.wins} | {s.draws} "
            f"| {s.losses} | {s.forfeits} | {s.errors} "
            f"| {'–' if s.cost is None else f'${s.cost:.4f}'} |"
        )
    lines += ["", "| Match (first to move on the left) | Round | Moves | Result |", "|---|---:|---:|---|"]
    for m in matches:
        moves = sum(not t.problem for t in m.turns)
        ending = m.ending.replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {' vs '.join(m.players)} | {m.round} | {moves} | {ending} |")
    return "\n".join(lines) + "\n"
