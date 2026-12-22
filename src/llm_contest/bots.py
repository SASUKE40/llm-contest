"""Run bots as separate, locked-down processes and ask them for their moves."""

import json
import os
import select
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass

from .sandbox import ENV, LIBRARIES, python_command

LOAD_LIMIT = 10.0  # seconds to start up, including Bot.__init__
TICK_LIMIT = 1.0
BATTLE_LIMIT = 10.0  # seconds of thinking per bot per battle
MAX_LINE = 100_000

# Runs inside a bot's process. Only this protocol may use the real stdout.
PRELUDE = r"""
import json, linecache, os, random, sys, traceback, types

class Null:
    def write(self, text): return len(text)
    def flush(self): pass

requests, replies = sys.stdin, os.fdopen(os.dup(1), "w")
sys.stdin, sys.stdout, sys.stderr = None, Null(), Null()

def send(message):
    replies.write(json.dumps(message, default=float) + "\n")
    replies.flush()

def load(code, seed):
    linecache.cache["bot.py"] = (0, None, code.splitlines(True), "bot.py")
    linecache.checkcache = lambda filename=None: None
    random.seed(seed)
    if "numpy" in code:
        import numpy
        numpy.random.seed(random.getrandbits(32))
    module = sys.modules["bot"] = types.ModuleType("bot")
    exec(compile(code, "bot.py", "exec"), module.__dict__)
    return module
"""

HOST = (
    PRELUDE
    + r"""
try:
    setup = json.loads(requests.readline())
    sys.path.append(setup["libraries"])
    module = load(setup["code"], setup["seed"])
    if setup["learner"]:
        if setup["params"] is None:
            params = module.init_params()
        else:
            import base64, pickle
            params = pickle.loads(base64.b64decode(setup["params"]))
        bot = module.Bot(setup["info"], params)
    else:
        bot = module.Bot(setup["info"])
    send({"ready": True})
    for line in requests:
        send({"command": bot.tick(json.loads(line))})
except BaseException:
    send({"error": traceback.format_exc()[-1500:]})
"""
)


@dataclass(frozen=True)
class Entrant:
    name: str
    code: str
    learner: bool = False  # its Bot takes parameters
    params: str | None = None  # trained ones; without them a learner starts untrained


class _Process:
    def __init__(self, entrant: Entrant, info: dict, seed: str):
        self.used = 0.0
        self._buffer = b""
        self._sent = 0.0
        self._process = subprocess.Popen(
            [*python_command(), "-c", HOST],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=ENV,
            cwd="/",
            bufsize=0,
        )
        self.send(
            {
                "code": entrant.code,
                "learner": entrant.learner,
                "params": entrant.params,
                "libraries": LIBRARIES,
                "info": info,
                "seed": seed,
            }
        )

    def fileno(self) -> int:
        return self._process.stdout.fileno()

    def send(self, message: dict) -> None:
        data = memoryview(json.dumps(message).encode() + b"\n")
        try:
            while data:
                data = data[self._process.stdin.write(data) :]
        except OSError:
            pass  # it has died; receive() reports that
        self._sent = time.monotonic()

    def receive(self) -> dict | None:
        """Read what has arrived. None means the message is not complete yet."""
        chunk = os.read(self.fileno(), 65536)
        self._buffer += chunk
        if b"\n" not in self._buffer:
            if chunk and len(self._buffer) < MAX_LINE:
                return None
            return {"error": "the bot's process stopped" if not chunk else "reply too long"}
        line, self._buffer = self._buffer.split(b"\n", 1)
        self.used += time.monotonic() - self._sent
        try:
            message = json.loads(line)
        except (ValueError, RecursionError):
            message = None
        return message if isinstance(message, dict) else {"error": "the bot sent invalid data"}

    def close(self) -> None:
        self._process.kill()
        self._process.stdin.close()
        self._process.stdout.close()
        self._process.wait()


def _collect(waiting: dict[int, _Process], limit: float) -> dict[int, dict]:
    """One reply from each bot; those that miss the limit get an error instead."""
    waiting, replies, end = dict(waiting), {}, time.monotonic() + limit
    while waiting:
        ready, _, _ = select.select(waiting.values(), [], [], max(0, end - time.monotonic()))
        if not ready:
            break
        for i, process in list(waiting.items()):
            if process in ready and (message := process.receive()) is not None:
                replies[i] = message
                del waiting[i]
    return replies | {i: {"error": f"no reply within {limit:g} s"} for i in waiting}


class Bots:
    """All bots of one battle. A bot that breaks a rule gets an error and is not asked again."""

    def __init__(
        self, entrants: list[Entrant], infos: list[dict], seed: str, load_limit: float = LOAD_LIMIT
    ):
        self.errors = [""] * len(entrants)
        self._processes: list[_Process] = []
        try:
            for i, (e, info) in enumerate(zip(entrants, infos, strict=True)):
                self._processes.append(_Process(e, info, f"{seed}-{i}"))
            for i, reply in _collect(dict(enumerate(self._processes)), load_limit).items():
                self._processes[i].used = 0.0
                if "ready" not in reply:
                    self.errors[i] = str(reply.get("error", "the bot sent invalid data"))
        except BaseException:
            self.close()
            raise

    def ask(self, views: dict[int, dict], parse: Callable) -> dict[int, object]:
        """Send each working bot its view and parse its answer, all at the same time."""
        active = {i: self._processes[i] for i in views if not self.errors[i]}
        for i, process in active.items():
            process.send(views[i])
        commands = {}
        for i, reply in _collect(active, TICK_LIMIT).items():
            try:
                if "error" in reply:
                    raise ValueError(reply["error"])
                if active[i].used > BATTLE_LIMIT:
                    raise ValueError(f"used more than {BATTLE_LIMIT:g} s of thinking time")
                commands[i] = parse(reply.get("command"))
            except ValueError as e:
                self.errors[i] = str(e) or "error"
        return commands

    def close(self) -> None:
        for process in self._processes:
            process.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
