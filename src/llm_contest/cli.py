import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from .bots import Entrant
from .config import ConfigError, load_models, load_tasks
from .contest import run, to_markdown
from .game import Game
from .games import GAMES
from .graders import grade
from .league import league_markdown, run_league
from .sandbox import sandboxed
from .tanks.game import TANKS
from .tees.battle import engine_files
from .tees.game import TEES
from .tournament import game_markdown, run_tournament, schedule
from .training import Budget
from .workshop import Submission, Version, build, develop


def positive(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return n


def not_negative(value: str) -> int:
    return 0 if value == "0" else positive(value)


def pick(items, wanted, key, kind):
    if not wanted:
        return items
    unknown = set(wanted) - {key(i) for i in items}
    if unknown:
        raise ConfigError(f"unknown {kind}: {', '.join(sorted(unknown))}")
    return [i for i in items if key(i) in wanted]


def cmd_check(args) -> int:
    """Grade each task's own reference response, to catch broken tasks."""
    bad = 0
    for task in load_tasks(args.tasks):
        ok, detail = grade(task, task.reference)
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'}  {task.id}: {detail}")
    return 1 if bad else 0


def new_folder(parent: Path) -> Path:
    out = parent / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True)
    return out


def cmd_play(args) -> int:
    """Play models against each other."""
    models = pick(load_models(args.config), args.model, lambda m: m.name, "model")
    game = GAMES[args.game]
    if len(models) < game.seats:
        raise ConfigError(f"{args.game} needs at least {game.seats} models")
    total = len(schedule(models, args.game, args.rounds))
    print(
        f"{len(models)} models, {total} matches of {args.game}, "
        f"up to {total * game.max_moves} moves (one request each, plus retries)"
    )

    out = new_folder(args.out)
    with (out / "matches.jsonl").open("w") as log:

        def on_done(m):
            log.write(json.dumps(asdict(m), ensure_ascii=False) + "\n")
            log.flush()
            print(f"{' vs '.join(m.players)}, round {m.round}: {m.ending}\n{m.board}\n")

        matches = run_tournament(models, args.game, args.rounds, args.jobs, on_done)

    board = game_markdown(matches)
    (out / "leaderboard.md").write_text(board)
    print(f"{board}\nSaved to {out}")
    return 1 if any(m.error_by for m in matches) else 0


def need_code_permission(args) -> None:
    if args.allow_code:
        return
    guard = (
        "in the macOS sandbox, without network, file writes or your home folder"
        if sandboxed()
        else "WITHOUT a sandbox, since this system has none that llm-contest supports"
    )
    raise ConfigError(f"this runs model-written code on your machine, {guard}; add --allow-code")


def enter_file(path: Path, budget: Budget | None, game: Game) -> Submission:
    """A bot from disk. A learner is used as trained if a .params file sits next to it."""
    try:
        code = path.read_text()
        saved = path.with_suffix(".params")
        params = saved.read_text() if saved.exists() else None
    except OSError as e:
        raise ConfigError(str(e)) from None
    if budget and params is None:
        print(f"{path.stem}: training", flush=True)
    if params is not None:
        version = Version(Entrant(path.stem, code, learner=True, params=params), None, "")
    elif budget:
        version = build(path.stem, code, budget, game)
        print(f"{path.stem}: scores {version.score:.2f}, {version.untrained:.2f} before training")
        if version.training.error:
            print(f"{path.stem}: training failed: {version.training.error}")
    else:
        version = Version(Entrant(path.stem, code), None, "")
    return Submission(path.stem, [version], cost=None)


def without_params(value):
    if isinstance(value, dict):
        return {k: without_params(v) for k, v in value.items() if k != "params"}
    return [without_params(v) for v in value] if isinstance(value, list | tuple) else value


def cmd_tanks(args) -> int:
    return bot_contest(args, TANKS)


def cmd_tees(args) -> int:
    engine_files()  # build the game first, so that a problem shows before anything is paid for
    return bot_contest(args, TEES)


def bot_contest(args, game: Game) -> int:
    """Models write programs that play a game, which then fight."""
    need_code_permission(args)
    budget = None
    if args.rl:
        minutes = args.train_minutes or game.budget.seconds / 60
        budget = Budget(args.train_ticks or game.budget.ticks, minutes * 60)
    models = []
    if not args.no_models:
        models = pick(load_models(args.config), args.model, lambda m: m.name, "model")
    baseline = next(b for b in game.house_bots() if b.name == game.baseline)
    names = [m.name for m in models] + [path.stem for path in args.bot] + [baseline.name]
    if len(set(names)) != len(names):
        raise ConfigError(f"every {game.piece} needs its own name")
    if not 2 <= len(names) <= game.max_players:
        raise ConfigError(
            f"enter 1 to {game.max_players - 1} {game.piece}s besides {baseline.name}"
        )

    out = new_folder(args.out)
    (out / "bots").mkdir()
    submissions = []
    if models:
        print(f"{len(models)} models write bots: {len(models) * (args.revisions + 1)} requests")
        with ThreadPoolExecutor(len(models)) as pool:
            submissions = list(
                pool.map(
                    lambda m: develop(
                        m, args.revisions, game, budget, lambda s: print(s, flush=True)
                    ),
                    models,
                )
            )
    if args.bot:
        with ThreadPoolExecutor(len(args.bot)) as pool:
            submissions += pool.map(lambda path: enter_file(path, budget, game), args.bot)
    with (out / "submissions.jsonl").open("w") as f:
        f.writelines(
            json.dumps(without_params(asdict(s)), ensure_ascii=False) + "\n" for s in submissions
        )

    missing = [s.name for s in submissions if s.best is None]
    entrants = [s.versions[s.best].bot for s in submissions if s.versions] + [baseline]
    for i, e in enumerate(entrants):
        slug = re.sub(r"[^\w.-]+", "-", e.name)
        path = out / "bots" / f"{slug}.py"
        if path.exists():
            path = path.with_stem(f"{path.stem}-{i}")
        path.write_text(e.code)
        if e.params is not None:
            path.with_suffix(".params").write_text(e.params)

    failed = 1 if missing or any(s.failed_requests for s in submissions) else 0
    if len(entrants) < 2:
        raise ConfigError(f"no bot was written; see {out / 'submissions.jsonl'}")

    def progress(done, total):
        if done % 10 == 0 or done == total:
            print(f"{done}/{total} battles", flush=True)

    battles = run_league(entrants, args.rounds, args.seed, game, args.jobs, progress)
    board = league_markdown(battles, submissions, game)
    if missing:
        board += f"\nNo bot, so not in the league: {', '.join(missing)}\n"
    (out / "leaderboard.md").write_text(board)
    (out / "replay.html").write_text(game.replay_page(battles))
    with (out / "battles.jsonl").open("w") as f:
        f.writelines(
            json.dumps({k: v for k, v in asdict(b).items() if k not in ("frames", "walls")}) + "\n"
            for b in battles
        )
    print(f"\n{board}\nSaved to {out}; open replay.html there to watch the battles")
    return failed


def cmd_run(args) -> int:
    models = pick(load_models(args.config), args.model, lambda m: m.name, "model")
    tasks = pick(load_tasks(args.tasks), args.task, lambda t: t.id, "task")
    if any(t.grader == "python" for t in tasks):
        need_code_permission(args)
    total = len(models) * len(tasks) * args.rounds
    print(f"{len(models)} models x {len(tasks)} tasks x {args.rounds} rounds = {total} requests")

    out = new_folder(args.out)
    with (out / "attempts.jsonl").open("w") as log:

        def on_done(a):
            log.write(json.dumps(asdict(a), ensure_ascii=False) + "\n")
            log.flush()
            print(f"{a.status:5}  {a.model}  {a.task}  {a.seconds:.1f}s  {a.detail}")

        attempts = run(models, tasks, args.rounds, args.jobs, on_done)

    board = to_markdown(attempts)
    (out / "leaderboard.md").write_text(board)
    print(f"\n{board}\nSaved to {out}")
    return 1 if any(a.status == "error" for a in attempts) else 0


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="llm-contest", description="Models compete on tasks and in games."
    )
    commands = parser.add_subparsers(required=True)

    p = commands.add_parser("run", help="give every model the same tasks")
    p.add_argument("--config", type=Path, default=Path("contest.toml"))
    p.add_argument("--tasks", type=Path, default=Path("tasks"))
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--model", action="append", help="only this model (repeatable)")
    p.add_argument("--task", action="append", help="only this task (repeatable)")
    p.add_argument("--rounds", type=positive, default=1, help="attempts per task")
    p.add_argument("--jobs", type=positive, default=4, help="requests at a time")
    p.add_argument("--allow-code", action="store_true", help="run model-written code locally")
    p.set_defaults(func=cmd_run)

    for name, func, text in (
        ("tanks", cmd_tanks, "models write tank programs that fight each other"),
        ("tees", cmd_tees, "models write programs that play Teeworlds against each other"),
    ):
        p = commands.add_parser(name, help=text)
        p.add_argument("--config", type=Path, default=Path("contest.toml"))
        p.add_argument("--out", type=Path, default=Path("results"))
        p.add_argument("--model", action="append", help="only this model (repeatable)")
        p.add_argument("--no-models", action="store_true", help="only fight the --bot files")
        p.add_argument("--bot", type=Path, action="append", default=[], help="enter a bot file")
        p.add_argument(
            "--rl", action="store_true", help="bots must learn by reinforcement learning"
        )
        p.add_argument("--train-ticks", type=positive, help="with --rl: simulated ticks")
        p.add_argument("--train-minutes", type=positive, help="with --rl: time limit")
        p.add_argument("--revisions", type=not_negative, default=2, help="chances to improve a bot")
        p.add_argument("--rounds", type=positive, default=10, help="duels per pair, and melees")
        p.add_argument("--seed", default="league", help="changes the maps")
        p.add_argument("--jobs", type=positive, default=4, help="battles at a time")
        p.add_argument("--allow-code", action="store_true", help="run model-written code locally")
        p.set_defaults(func=func)

    p = commands.add_parser("play", help="play models against each other")
    p.add_argument("game", choices=sorted(GAMES))
    p.add_argument("--config", type=Path, default=Path("contest.toml"))
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--model", action="append", help="only this model (repeatable)")
    p.add_argument("--rounds", type=positive, default=1, help="matches per seating order")
    p.add_argument("--jobs", type=positive, default=4, help="matches at a time")
    p.set_defaults(func=cmd_play)

    p = commands.add_parser("check", help="check that every task's reference passes its grader")
    p.add_argument("--tasks", type=Path, default=Path("tasks"))
    p.set_defaults(func=cmd_check)

    args = parser.parse_args()
    try:
        sys.exit(args.func(args))
    except ConfigError as e:
        sys.exit(f"error: {e}")
