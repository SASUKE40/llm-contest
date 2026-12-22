"""What every training environment has in common. Runs in the learner's own sandboxed process."""

import base64
import pickle
import random
import time
from collections import deque


class TrainingOver(Exception):
    """The training budget is used up."""


class BaseEnv:
    """Keeps the budget, the log and the checkpoints."""

    def __init__(self, house: dict[str, type], ticks: int, seconds: float, send):
        self._house, self._send = house, send
        self._end = time.monotonic() + seconds
        self._rivals = {}
        self._rng = random.Random("training")
        self.ticks_left = ticks
        self.lines = deque(maxlen=60)
        self.info = None

    @property
    def seconds_left(self) -> float:
        return max(0.0, self._end - time.monotonic())

    def log(self, *values) -> None:
        self.lines.append(" ".join(map(str, values))[:300])

    def save(self, params) -> None:
        text = base64.b64encode(pickle.dumps(params)).decode()
        self._send({"checkpoint": text, "left": self.ticks_left})

    def _check(self) -> None:
        if self.ticks_left <= 0 or self.seconds_left <= 0:
            raise TrainingOver

    def _make_rivals(self, opponents, infos) -> dict:
        return {
            info["id"]: (self._house[o] if isinstance(o, str) else o)(info)
            for o, info in zip(opponents, infos, strict=True)
        }


def plain(action):
    """The same action without NumPy numbers."""
    return {k: float(v) for k, v in action.items()} if isinstance(action, dict) else action
