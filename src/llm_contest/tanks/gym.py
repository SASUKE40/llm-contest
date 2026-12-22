"""The tank training environment. Its source is sent into the learner's own sandboxed process."""

from ..env import BaseEnv, plain
from .arena import MAX_TANKS, Arena, Command


class Env(BaseEnv):
    """Battles in which the learner drives tank 0. All of a contestant's training shares one."""

    _arena = None

    def reset(self, opponents=("sniper",), seed=None):
        self._check()
        if not 1 <= len(opponents) < MAX_TANKS:
            raise ValueError(f"reset() needs 1 to {MAX_TANKS - 1} opponents")
        seed = self._rng.random() if seed is None else seed
        self._arena = Arena(len(opponents) + 1, f"train-{seed}")
        self._rivals = self._make_rivals(
            opponents, [self._arena.info(t) for t in self._arena.tanks[1:]]
        )
        self.info = self._arena.info(self._arena.tanks[0])
        return self._arena.view(self._arena.tanks[0])

    def step(self, action=None):
        """Advance one tick. Returns (view, done, points); points is None until done."""
        arena = self._arena
        if arena is None:
            raise RuntimeError("call reset() before step(), and again after done")
        self._check()
        self.ticks_left -= 1
        commands = {0: Command.parse(plain(action))}
        for i, rival in self._rivals.items():
            if arena.tanks[i].alive:
                commands[i] = Command.parse(plain(rival.tick(arena.view(arena.tanks[i]))))
        arena.step(commands)
        me = arena.tanks[0]
        done = arena.over or not me.alive
        points = None
        if done:
            self._arena = None
            points = sum(
                0.5 if _lasted(t) == _lasted(me) else float(_lasted(t) < _lasted(me))
                for t in arena.tanks[1:]
            ) / len(self._rivals)
        return arena.view(me), done, points


def _lasted(tank) -> tuple:
    return (1, tank.energy) if tank.alive else (0, tank.died)
