"""Have a model write a bot, watch it practise, and improve it."""

import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace

from .bots import Entrant
from .config import Model
from .game import Game
from .graders import last_code_block
from .players import ask, cost_of
from .training import Budget, Training, train

PROGRAM = """
# Your program

Reply with one ```python block that defines this class:

```
class Bot:
    def __init__(self, info): ...
    def tick(self, view): ...
```
"""

RL_PROGRAM = """
# Your program

Reply with one ```python block that defines all of this:

```
def init_params(): ...           # returns untrained parameters
def train(env, params): ...      # returns trained parameters; may only learn by using env
class Bot:
    def __init__(self, info, params): ...
    def tick(self, view): ...
```

Parameters can be anything that pickle handles without your own classes, such as dicts of NumPy arrays.

`train` runs once, on a budget of {ticks:,} simulated {unit} and {seconds:g} s, whichever runs out first. The
simulator alone manages very roughly {speed}. `env` drives one {piece} through battles
with the real rules:

{env}- env.ticks_left and env.seconds_left are what remains of the budget. When it runs out, reset and step
  raise env's TrainingOver exception, which ends training. Let it through.
- env.save(params) keeps a checkpoint. The last one saved, or the returned parameters, are used. Save now
  and then so that running out of budget loses nothing.
- env.log(...) adds a line to the training log you will be shown. Log your learning curve.

The point is to learn, not to hand-code. Observations, features, action spaces, reward shaping,
curricula and the algorithm are yours to choose, but decisions must come from the parameters. The
leaderboard shows how your {piece} scores with untrained parameters next to its trained score.
"""

FIRST = """
After this you get {revisions} chance(s) to improve your program using reports from practice duels
against three simple house bots. Your version with the best practice score enters the contest.

{advice} Then write the complete program."""


NEXT = """
# Your current program (version {version})

```python
{code}
```

# Practice report

{report}

Your best practice score so far is {best:.2f} (version {best_version}).

Improve the program. Your version with the best practice score enters the contest, where the rivals
will be stronger than the house bots. Reply with the complete new program in one ```python block."""


@dataclass
class Version:
    bot: Entrant
    score: float | None  # average points per practice duel; None if it did not practise
    report: str
    untrained: float | None = None  # the same with initial parameters, for learners
    training: Training | None = None


@dataclass
class Submission:
    """Everything one model produced."""

    name: str
    versions: list[Version] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)  # failed requests and empty replies
    failed_requests: int = 0
    cost: float | None = 0.0
    seconds: float = 0.0

    @property
    def best(self) -> int | None:
        """Index of the version that competes; a later one wins a tie."""
        order = range(len(self.versions))
        return max(order, key=lambda i: (self.versions[i].score or 0.0, i), default=None)


def no_show(bot: Entrant, note: str = "") -> None:
    """Used when nobody is watching."""


def practise(bot: Entrant, game: Game) -> tuple[float, str]:
    card = [
        ([bot, rival], f"practice-{i}", True)
        for rival in game.house_bots()
        for i in range(game.practice_rounds)
    ]
    battles = game.fight_all(card)
    score = sum(b.fighters[0].points for b in battles) / len(battles)
    return score, _report(battles, score, game)


def build(name: str, code: str, budget: Budget | None, game: Game, show=no_show) -> Version:
    """Train the program if there is a training budget, then test it."""
    show(Entrant(name, code, learner=budget is not None), f"{name}: a new program")
    if budget is None:
        bot = Entrant(name, code)
        return Version(bot, *practise(bot, game))

    def on_checkpoint(params: str, left: int) -> None:
        done = f"{budget.ticks - left:,} of {budget.ticks:,} {game.unit}"
        show(Entrant(name, code, learner=True, params=params), f"{name}: trained {done}")

    result = train(code, budget, game.gym(), on_checkpoint)
    bot = Entrant(name, code, learner=True, params=result.params)
    untrained, _ = practise(replace(bot, params=None), game)
    lines = [
        f"Training used {result.ticks:,} of {budget.ticks:,} {game.unit} in {result.seconds:.0f} s."
    ]
    if result.error:
        lines.append(f"Training failed:\n{result.error}")
    if result.params is None:
        lines.append("No parameters were returned or saved, so the untrained ones were used.")
    if result.log:
        lines += ["Last lines of your training log:", *result.log]
    lines.append(f"\nPractice score with untrained parameters: {untrained:.2f}")
    score, report = practise(bot, game)
    return Version(bot, score, "\n".join([*lines, report]), untrained, result)


def _report(battles: list, score: float, game: Game) -> str:
    lines = [f"Practice score: {score:.2f} points per duel (1 = won them all)."]
    for name in dict.fromkeys(b.fighters[1].name for b in battles):
        lines.append(f"\nAgainst {name}:")
        lines += [f"- {b.seed}: {game.summary(b)}" for b in battles if b.fighters[1].name == name]
    errors = [b.fighters[0].error for b in battles if b.fighters[0].error]
    if errors:
        lines.append(f"\nYour program failed in {len(errors)} duels. The first error:\n{errors[0]}")
    lost = next((b for b in battles if b.fighters[0].points < 1 and not b.fighters[0].error), None)
    if lost:
        lines += ["", game.trace(lost)]
    return "\n".join(lines)


def rules(game: Game, budget: Budget | None) -> tuple[str, str]:
    """What an author has to know, and some advice. With a training budget it is about learners."""
    if budget is None:
        return game.intro + game.rules + PROGRAM, game.advice
    program = RL_PROGRAM.format(
        ticks=budget.ticks,
        seconds=budget.seconds,
        unit=game.unit,
        speed=game.speed,
        piece=game.piece,
        env=game.env,
    )
    return game.rl_intro + game.rules + program, game.rl_advice


def develop(
    model: Model,
    revisions: int,
    game: Game,
    budget: Budget | None = None,
    say: Callable[[str], None] = lambda s: None,
    show: Callable[[Entrant, str], None] = no_show,
) -> Submission:
    """Ask for a program, then for improvements. With a training budget it must be a learner."""
    sub = Submission(model.name)
    text, advice = rules(game, budget)
    for i in range(revisions + 1):
        if sub.versions:
            last, best = sub.versions[-1], sub.best
            prompt = text + NEXT.format(
                version=len(sub.versions),
                code=last.bot.code,
                report=last.report,
                best=sub.versions[best].score,
                best_version=best + 1,
            )
        else:
            prompt = text + FIRST.format(revisions=revisions - i, advice=advice)
        start = time.monotonic()
        try:
            reply = ask(model, prompt)
        except Exception as e:  # noqa: BLE001 - one model failing must not end the contest
            sub.failed_requests += 1
            sub.problems.append(f"request {i + 1}: {type(e).__name__}: {e}"[:500])
            say(f"{model.name}: {sub.problems[-1]}")
            continue
        sub.seconds += time.monotonic() - start
        cost = cost_of(model, reply)
        sub.cost = None if cost is None or sub.cost is None else sub.cost + cost
        code = last_code_block(reply.text)
        if code is None:
            note = f" ({reply.note})" if reply.note else ""
            sub.problems.append(f"request {i + 1}: no code block in the reply{note}")
            say(f"{model.name}: {sub.problems[-1]}")
            continue
        if budget:
            say(f"{model.name}: training version {len(sub.versions) + 1}")
        version = build(model.name, code, budget, game, show)
        sub.versions.append(version)
        was = "" if version.untrained is None else f", {version.untrained:.2f} before training"
        say(f"{model.name}: version {len(sub.versions)} scores {version.score:.2f}{was}")
    return sub
