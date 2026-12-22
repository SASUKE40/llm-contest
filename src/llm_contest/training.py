"""Run a contestant's learning algorithm on a fixed budget, in its own sandboxed process."""

import json
import os
import select
import subprocess
import time
from dataclasses import dataclass, field

from .bots import PRELUDE
from .sandbox import ENV, LIBRARIES, python_command

GRACE = 15.0  # seconds on top of the budget for starting up and handing over the result
MAX_BYTES = 200_000_000  # everything a learner may send, checkpoints included

# Trained parameters travel as pickles, which are unsafe to open. Only sandboxed processes do that;
# everywhere else they stay opaque text.
HOST = (
    PRELUDE
    + r"""
def package(name, source):
    # Under its real name, so that its own imports work.
    parent = name.rpartition(".")[0]
    if parent and parent not in sys.modules:
        package(parent, "")
    m = sys.modules[name] = types.ModuleType(name)
    m.__package__, m.__path__ = parent, []
    exec(compile(source, name + ".py", "exec"), m.__dict__)
    return m

env = params = None
try:
    setup = json.loads(requests.readline())
    sys.path.append(setup["libraries"])
    for name, source in setup["modules"].items():
        gym = package(name, source)
    house = {k: package("house." + k, v).Bot for k, v in setup["house"].items()}
    env = gym.Env(house, setup["ticks"], setup["seconds"], send, **setup["options"])
    bot = load(setup["code"], "training")
    try:
        env.save(bot.train(env, bot.init_params()))
    except sys.modules["llm_contest.env"].TrainingOver:
        env.log("(stopped: the training budget ran out before train() returned)")
    send({"done": True, "left": env.ticks_left, "log": list(env.lines)})
except BaseException:
    send({"error": traceback.format_exc()[-1500:],
          "left": env.ticks_left if env else setup["ticks"], "log": list(env.lines) if env else []})
"""
)


@dataclass(frozen=True)
class Budget:
    ticks: int = 1_000_000
    seconds: float = 300.0


@dataclass(frozen=True)
class Training:
    params: str | None  # None if nothing was returned or saved
    ticks: int
    seconds: float
    log: tuple[str, ...] = ()
    error: str = ""


@dataclass(frozen=True)
class Gym:
    """What a learner's process needs to simulate a game."""

    modules: dict[str, str]  # sources by module name, in loading order; the last one has Env
    house: dict[str, str]  # opponents to train against
    options: dict = field(default_factory=dict)  # further arguments for Env
    files: tuple[str, ...] = ()  # what the process may read besides Python itself


def train(code: str, budget: Budget, gym: Gym, on_checkpoint=None) -> Training:
    """`on_checkpoint(params, ticks_left)` is called whenever the learner saves."""
    setup = {
        "code": code,
        "libraries": LIBRARIES,
        "modules": gym.modules,
        "house": gym.house,
        "options": gym.options,
        "ticks": budget.ticks,
        "seconds": budget.seconds,
    }
    start = time.monotonic()
    process = subprocess.Popen(
        [*python_command(gym.files), "-c", HOST],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        env=ENV,
        cwd="/",
        bufsize=0,
    )
    params, final, error = None, {}, ""
    try:
        _write(process, json.dumps(setup).encode() + b"\n")
        for message in _messages(process, start + budget.seconds + GRACE):
            if isinstance(message.get("checkpoint"), str):
                params = message["checkpoint"]
                if on_checkpoint and isinstance(message.get("left"), int):
                    on_checkpoint(params, message["left"])
            elif "done" in message or "error" in message:
                final = message
                break
        if not final:
            error = "the training process stopped or did not finish in time"
    except ValueError as e:
        error = str(e)
    finally:
        process.kill()
        process.stdin.close()
        process.stdout.close()
        process.wait()
    left = final.get("left")
    used = budget.ticks - left if isinstance(left, int) else budget.ticks
    log = final.get("log")
    return Training(
        params=params,
        ticks=max(0, min(budget.ticks, used)),
        seconds=time.monotonic() - start,
        log=tuple(map(str, log)) if isinstance(log, list) else (),
        error=str(final.get("error", error)),
    )


def _write(process: subprocess.Popen, data: bytes) -> None:
    view = memoryview(data)
    try:
        while view:
            view = view[process.stdin.write(view) :]
    except OSError:
        pass  # it has died; reading reports that


def _messages(process: subprocess.Popen, deadline: float):
    parts, total = [], 0
    while (left := deadline - time.monotonic()) > 0:
        if not select.select([process.stdout], [], [], left)[0]:
            return
        chunk = os.read(process.stdout.fileno(), 1 << 20)
        if not chunk:
            return
        total += len(chunk)
        if total > MAX_BYTES:
            raise ValueError("the training process sent too much data")
        *lines, rest = chunk.split(b"\n")
        for line in lines:
            parts.append(line)
            try:
                message = json.loads(b"".join(parts))
            except (ValueError, RecursionError):
                raise ValueError("the training process sent invalid data") from None
            parts = []
            if isinstance(message, dict):
                yield message
        parts.append(rest)
