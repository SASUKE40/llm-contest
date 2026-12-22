import argparse
import json
import re
import sys
import threading
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from datetime import datetime
from functools import partial
from pathlib import Path

from .bots import Entrant
from .config import ConfigError, load_models, load_tasks
from .contest import run, to_markdown
from .game import Game
from .games import GAMES
from .graders import grade
from .league import league_markdown, replay, run_league
from .live import Live
from .sandbox import sandboxed
from .submissions import entries, find, kind_of, problems, submit
from .tanks.game import TANKS
from .tees.battle import engine_files, with_map
from .tees.game import TEES
from .tees.stage import Stage
from .tournament import game_markdown, run_tournament, schedule
from .training import Budget
from .workshop import Submission, Version, build, develop, no_show, rules

GAMES_WITH_BOTS = {"tees": TEES, "tanks": TANKS}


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


def enter_file(
    path: Path, budget: Budget | None, game: Game, show=no_show, learner=False
) -> Submission:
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
        version = build(path.stem, code, budget, game, show)
        print(f"{path.stem}: scores {version.score:.2f}, {version.untrained:.2f} before training")
        if version.training.error:
            print(f"{path.stem}: training failed: {version.training.error}")
    else:
        version = Version(Entrant(path.stem, code, learner=learner), None, "")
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


def folder_of(game: Game) -> str:
    return f"{game.piece}s"


def on_map(args, game: Game) -> Game:
    """The game with every match on the map that the user chose, if any."""
    if args.map is None:
        return game
    if game is not TEES:
        raise ConfigError("--map is only for tees")
    with_map(engine_files(), args.map)  # an unknown map shows before anything is paid for
    return replace(
        game,
        fight=partial(game.fight, map=args.map),
        fight_all=partial(game.fight_all, map=args.map),
    )


def go_live(args, game: Game) -> Live:
    arena, stage = on_map(args, game), None
    ctf = getattr(args, "ctf", False)  # only for watching
    if ctf:
        arena = replace(arena, fight=partial(arena.fight, ctf=True))
    if args.real:
        if game is not TEES:
            raise ConfigError("--real is only for tees")
        stage = Stage(args.game_port, args.map, ctf, args.whole_map)
    elif args.whole_map:
        raise ConfigError("--whole-map is only for --real; the browser shows the whole map anyway")
    try:
        live = Live(arena, args.port, stage, not args.no_house)
    except OSError as e:
        raise ConfigError(f"cannot open port {args.port} for the live view: {e}") from None
    print(f"Watch live at {live.url}", flush=True)
    if stage:
        print(f"or in Teeworlds 0.7: connect {stage.address}", flush=True)
    if not args.no_open:
        if stage:
            stage.open_window()
        else:
            webbrowser.open(live.url)
    return live


def keep_showing() -> None:
    print("The live view goes on. Press Ctrl-C to stop.", flush=True)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        print()


def cmd_watch(args) -> int:
    """Endless real-time matches between saved bots, or the house bots."""
    game = GAMES_WITH_BOTS[args.game]
    if args.bot:
        need_code_permission(args)
    if args.ctf:
        args.map = args.map or "ctf5"
        if game is not TEES or not args.map.startswith("ctf"):
            raise ConfigError("--ctf is only for tees, on one of the maps ctf1 to ctf8")
    if args.game == "tees":
        engine_files()
    names = [path.stem for path in args.bot] + [game.baseline] * (not args.no_house)
    if len(set(names)) != len(names) or len(names) > game.max_players:
        most = game.max_players - (not args.no_house)
        raise ConfigError(f"give up to {most} bots with different names")
    if args.no_house and len(names) < 2:
        raise ConfigError("--no-house needs at least 2 bots")
    bots = [enter_file(path, None, game).versions[0].bot for path in args.bot]
    live = go_live(args, game)
    try:
        for bot in bots:
            live.show(bot)
        keep_showing()
    finally:
        live.close()
    return 0


def bot_contest(args, game: Game) -> int:
    """Models write programs that play a game, which then fight."""
    need_code_permission(args)
    if args.submitted:
        args.bot += entries(folder_of(game), args.rl)
        args.no_models = args.no_models or not args.model  # these are the models' bots
    if not (args.watch or args.real):
        return run_contest(args, game)
    live = go_live(args, game)
    try:
        failed = run_contest(args, game, live)
        keep_showing()
        return failed
    finally:
        live.close()


def run_contest(args, game: Game, live: Live | None = None) -> int:
    show = live.show if live else no_show
    arena = on_map(args, game)  # for the league; learners train and practise on the usual maps
    budget = None
    if args.rl:
        minutes = args.train_minutes or game.budget.seconds / 60
        budget = Budget(args.train_ticks or game.budget.ticks, minutes * 60)
    models = []
    if not args.no_models:
        models = pick(load_models(args.config), args.model, lambda m: m.name, "model")
    house = [b for b in game.house_bots() if b.name == game.baseline and not args.no_house]
    names = [m.name for m in models] + [path.stem for path in args.bot] + [b.name for b in house]
    if len(set(names)) != len(names):
        raise ConfigError(f"every {game.piece} needs its own name")
    if not 2 <= len(names) <= game.max_players:
        least, besides = (1, f" besides {game.baseline}") if house else (2, "")
        raise ConfigError(
            f"enter {least} to {game.max_players - len(house)} {game.piece}s{besides}"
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
                        m, args.revisions, game, budget, lambda s: print(s, flush=True), show
                    ),
                    models,
                )
            )
    if args.bot:
        with ThreadPoolExecutor(len(args.bot)) as pool:
            submissions += pool.map(lambda path: enter_file(path, budget, game, show), args.bot)
    with (out / "submissions.jsonl").open("w") as f:
        f.writelines(
            json.dumps(without_params(asdict(s)), ensure_ascii=False) + "\n" for s in submissions
        )

    missing = [s.name for s in submissions if s.best is None]
    entrants = [s.versions[s.best].bot for s in submissions if s.versions] + house
    for i, e in enumerate(entrants):
        slug = re.sub(r"[^\w.-]+", "-", e.name)
        path = out / "bots" / f"{slug}.py"
        if path.exists():
            path = path.with_stem(f"{path.stem}-{i}")
        path.write_text(e.code)
        if e.params is not None:
            path.with_suffix(".params").write_text(e.params)

        if e not in house:
            show(e, f"{e.name}: the final version")

    if args.submit:
        by_name = {m.name: m for m in models}
        for s in submissions:
            if s.name in by_name and s.best is not None:
                print(f"Submitted {submit(s, by_name[s.name], folder_of(game), out)}")

    failed = 1 if missing or any(s.failed_requests for s in submissions) else 0
    if len(entrants) < 2:
        raise ConfigError(f"not enough bots were written; see {out / 'submissions.jsonl'}")

    def progress(done, total):
        if done % 10 == 0 or done == total:
            print(f"{done}/{total} battles", flush=True)

    battles = run_league(entrants, args.rounds, args.seed, arena, args.jobs, progress)
    board = league_markdown(battles, submissions, game)
    if missing:
        board += f"\nNo bot, so not in the league: {', '.join(missing)}\n"
    (out / "leaderboard.md").write_text(board)
    if live:
        live.say("The league is over. The matches go on for fun.")
        live.table(board)
    (out / "replay.html").write_text(replay(battles, game))
    with (out / "battles.jsonl").open("w") as f:
        f.writelines(
            json.dumps(
                {k: v for k, v in asdict(b).items() if k not in ("frames", "walls", "finished")}
            )
            + "\n"
            for b in battles
        )
    print(f"\n{board}\nSaved to {out}; open replay.html there to watch the battles")
    return failed


def cmd_rules(args) -> int:
    """What the models are told, for agents that write their bot themselves."""
    game = GAMES_WITH_BOTS[args.game]
    print("\n".join(rules(game, game.budget if args.rl else None)))
    return 0


def cmd_practice(args) -> int:
    """The practice that models get between revisions, for one file."""
    need_code_permission(args)
    game = GAMES_WITH_BOTS[args.game]
    try:
        code = args.file.read_text()
        learner = kind_of(code) == "rl"
    except (OSError, ValueError, SyntaxError) as e:
        raise ConfigError(f"{args.file}: {e}") from None
    budget = None
    if learner:
        minutes = args.train_minutes or game.budget.seconds / 60
        budget = Budget(args.train_ticks or game.budget.ticks, minutes * 60)
        print(f"Training for up to {minutes:g} min", flush=True)
    version = build(args.file.stem, code, budget, game)
    print(version.report)
    failed = "Your program failed in" in version.report or (learner and version.training.error)
    return 1 if failed else 0


def cmd_submissions(args) -> int:
    """Check the submitted algorithms, and with --allow-code try each of them."""
    bad = 0
    for game in (TANKS, TEES):
        for path in find(folder_of(game)):
            wrong = problems(path)
            if not wrong and args.allow_code:
                bot = enter_file(path, None, game, learner=kind_of(path.read_text()) == "rl")
                baseline = next(b for b in game.house_bots() if b.name == game.baseline)
                card = [([bot.versions[0].bot, baseline], "submission", False)]
                fighter = game.fight_all(card)[0].fighters[0]
                wrong = [fighter.error] if fighter.error else []
            bad += bool(wrong)
            print(f"{'BAD' if wrong else 'ok '} {path}")
            for problem in wrong:
                print(f"    {problem}")
    if not args.allow_code:
        print("Only looked at the files. Add --allow-code to let each one play a match.")
    return 1 if bad else 0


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


def live_options(parser) -> None:
    parser.add_argument(
        "--map", help="tees: play the live matches and the league on this official map, like ctf5"
    )
    parser.add_argument(
        "--no-house", action="store_true", help="leave out the house bot; contestants only"
    )
    parser.add_argument("--port", type=int, default=8750, help="for the live view")
    parser.add_argument("--no-open", action="store_true", help="only print where to watch")
    parser.add_argument(
        "--real", action="store_true", help="tees: show live matches in the real Teeworlds game"
    )
    parser.add_argument(
        "--whole-map",
        action="store_true",
        help="tees: with --real, show the whole map at once instead of following a player",
    )
    parser.add_argument("--game-port", type=int, default=8303, help="for the Teeworlds server")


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
        p.add_argument("--no-models", action="store_true", help="only fight bots from files")
        p.add_argument("--bot", type=Path, action="append", default=[], help="enter a bot file")
        p.add_argument(
            "--submitted", action="store_true", help="fight the bots in submissions/, not new ones"
        )
        p.add_argument(
            "--submit", action="store_true", help="copy the models' final bots to submissions/"
        )
        p.add_argument(
            "--rl", action="store_true", help="bots must learn by reinforcement learning"
        )
        p.add_argument("--train-ticks", type=positive, help="with --rl: simulated ticks")
        p.add_argument("--train-minutes", type=positive, help="with --rl: time limit")
        p.add_argument("--revisions", type=not_negative, default=2, help="chances to improve a bot")
        p.add_argument("--rounds", type=positive, default=10, help="duels per pair, and melees")
        p.add_argument("--seed", default="league", help="changes the maps")
        p.add_argument("--watch", action="store_true", help="show live matches in the browser")
        live_options(p)
        p.add_argument("--jobs", type=positive, default=4, help="battles at a time")
        p.add_argument("--allow-code", action="store_true", help="run model-written code locally")
        p.set_defaults(func=func)

    p = commands.add_parser("watch", help="show live matches between bots in the browser")
    p.add_argument("game", choices=("tees", "tanks"), nargs="?", default="tees")
    p.add_argument("--bot", type=Path, action="append", default=[], help="a bot file (repeatable)")
    p.add_argument("--allow-code", action="store_true", help="run the bot files locally")
    p.add_argument(
        "--ctf", action="store_true", help="tees: two teams play capture the flag (on ctf5)"
    )
    live_options(p)
    p.set_defaults(func=cmd_watch)

    p = commands.add_parser("rules", help="print the rules for writing a bot")
    p.add_argument("game", choices=GAMES_WITH_BOTS)
    p.add_argument("--rl", action="store_true", help="for bots that learn")
    p.set_defaults(func=cmd_rules)

    p = commands.add_parser("practice", help="train a bot file and test it against house bots")
    p.add_argument("game", choices=GAMES_WITH_BOTS)
    p.add_argument("file", type=Path)
    p.add_argument("--train-ticks", type=positive, help="learners: simulated ticks")
    p.add_argument("--train-minutes", type=positive, help="learners: time limit")
    p.add_argument("--allow-code", action="store_true", help="run the bot file locally")
    p.set_defaults(func=cmd_practice)

    p = commands.add_parser("submissions", help="check the bots in submissions/")
    p.add_argument("--allow-code", action="store_true", help="also let each one play a match")
    p.set_defaults(func=cmd_submissions)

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
