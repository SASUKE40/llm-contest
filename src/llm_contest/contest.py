"""Run every contestant on every task and rank them."""

import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from statistics import mean

from .config import Model, Task
from .graders import full_prompt, grade
from .players import ask, cost_of


@dataclass(frozen=True)
class Attempt:
    model: str
    task: str
    round: int
    status: str  # "pass", "fail" or "error" (the model never got to answer)
    detail: str
    seconds: float
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost: float | None = None
    response: str = ""


@dataclass(frozen=True)
class Standing:
    rank: int | None  # None when errors left the model with an incomplete run
    model: str
    passed: int
    total: int
    errors: int
    seconds: float | None
    cost: float | None


def attempt(model: Model, task: Task, round_: int) -> Attempt:
    start = time.monotonic()
    try:
        reply = ask(model, full_prompt(task))
    except Exception as e:  # noqa: BLE001 - one contestant failing must not end the contest
        detail = f"{type(e).__name__}: {e}"[:500]
        return Attempt(model.name, task.id, round_, "error", detail, time.monotonic() - start)
    seconds = time.monotonic() - start
    ok, detail = grade(task, reply.text)
    return Attempt(
        model.name,
        task.id,
        round_,
        "pass" if ok else "fail",
        f"{detail} ({reply.note})" if reply.note else detail,
        seconds,
        reply.input_tokens,
        reply.output_tokens,
        cost_of(model, reply),
        reply.text,
    )


def run(
    models: list[Model],
    tasks: list[Task],
    rounds: int = 1,
    jobs: int = 4,
    on_done: Callable[[Attempt], None] = lambda a: None,
) -> list[Attempt]:
    with ThreadPoolExecutor(jobs) as pool:
        futures = [
            pool.submit(attempt, m, t, r)
            for r in range(1, rounds + 1)
            for t in tasks
            for m in models
        ]
        attempts = []
        for future in as_completed(futures):
            attempts.append(future.result())
            on_done(attempts[-1])
    return sorted(attempts, key=lambda a: (a.model, a.task, a.round))


def standings(attempts: list[Attempt]) -> list[Standing]:
    """Rank by tasks passed; equal scores share a rank. Incomplete runs go last, unranked."""
    by_model: dict[str, list[Attempt]] = {}
    for a in attempts:
        by_model.setdefault(a.model, []).append(a)

    passed = {m: sum(a.status == "pass" for a in rows) for m, rows in by_model.items()}
    errors = {m: sum(a.status == "error" for a in rows) for m, rows in by_model.items()}
    complete = [passed[m] for m in by_model if not errors[m]]

    table = []
    for m, rows in by_model.items():
        answered = [a for a in rows if a.status != "error"]
        costs = [a.cost for a in answered]
        table.append(
            Standing(
                rank=None if errors[m] else 1 + sum(p > passed[m] for p in complete),
                model=m,
                passed=passed[m],
                total=len(rows),
                errors=errors[m],
                seconds=mean(a.seconds for a in answered) if answered else None,
                cost=sum(costs) if costs and None not in costs else None,
            )
        )
    return sorted(table, key=lambda s: (s.rank is None, s.rank or 0, -s.passed, s.model))


def to_markdown(attempts: list[Attempt]) -> str:
    table = standings(attempts)
    lines = [
        "| Rank | Model | Passed | Errors | Avg time | Cost |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for s in table:
        lines.append(
            f"| {s.rank or '–'} | {s.model} | {s.passed}/{s.total} | {s.errors} "
            f"| {'–' if s.seconds is None else f'{s.seconds:.1f}s'} "
            f"| {'–' if s.cost is None else f'${s.cost:.4f}'} |"
        )
    names = [s.model for s in table]
    lines += ["", f"| Task | {' | '.join(names)} |", "|---|" + ":---:|" * len(names)]
    for task in sorted({a.task for a in attempts}):
        cells = []
        for name in names:
            rows = [a for a in attempts if a.task == task and a.model == name]
            errored = sum(a.status == "error" for a in rows)
            cell = f"{sum(a.status == 'pass' for a in rows)}/{len(rows)}"
            cells.append(f"{cell} ({errored} err)" if errored else cell)
        lines.append(f"| {task} | {' | '.join(cells)} |")
    return "\n".join(lines) + "\n"
