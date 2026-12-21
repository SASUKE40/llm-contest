"""The Teeworlds training environment. Runs in the learner's own sandboxed process."""

from ..env import BaseEnv, plain
from .match import MAX_TEES, TURNS, Match, parse


class Env(BaseEnv):
    """Matches in which the learner plays tee 0. All of a contestant's training shares one."""

    def __init__(self, house, ticks, seconds, send, files):
        super().__init__(house, ticks, seconds, send)
        self._files, self._match = files, None

    def reset(self, opponents=("fighter",), seed=None, map=None, turns=TURNS):
        self._check()
        if not 1 <= len(opponents) < MAX_TEES:
            raise ValueError(f"reset() needs 1 to {MAX_TEES - 1} opponents")
        if not 1 <= turns <= TURNS:
            raise ValueError(f"a match can last 1 to {TURNS} turns")
        seed = self._rng.random() if seed is None else seed
        match = Match(len(opponents) + 1, f"train-{seed}", self._files, map, turns)
        self._rivals = self._make_rivals(
            opponents, [match.info(i + 1) for i in range(len(opponents))]
        )
        self._match, self.info = match, match.info(0)
        return match.view(0)

    def step(self, action=None):
        """Play one turn. Returns (view, done, points); points is None until done."""
        match = self._match
        if match is None:
            raise RuntimeError("call reset() before step(), and again after done")
        self._check()
        self.ticks_left -= 1
        actions = {0: parse(plain(action))}
        for i, rival in self._rivals.items():
            actions[i] = parse(plain(rival.tick(match.view(i))))
        match.step(actions)
        view, points = match.view(0), None
        if match.over:
            self._match, points = None, match.points()[0]
        return view, match.over, points
