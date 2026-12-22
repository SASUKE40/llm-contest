"""What the contest needs to know about a game that programs play."""

from collections.abc import Callable
from dataclasses import dataclass

from .bots import Entrant
from .training import Budget, Gym

# Who fights, the seed, and whether to record the battle for the replay page.
Card = list[tuple[list[Entrant], str, bool]]


@dataclass(frozen=True)
class Game:
    piece: str  # what a program controls
    unit: str  # what a call of Bot.tick is, in the plural
    max_players: int
    baseline: str  # the house bot that takes part in the league
    practice_rounds: int  # duels per house bot; more give a steadier score
    budget: Budget  # for training, unless the user sets another
    house_bots: Callable[[], tuple[Entrant, ...]]
    gym: Callable[[], Gym]

    # For the prompts
    intro: str
    rl_intro: str
    rules: str
    env: str
    speed: str  # how fast the simulator is
    advice: str
    rl_advice: str

    # Battles have seed, fighters, frames and finished; fighters have name, points and error.
    fight: Callable[..., object]  # (entrants, seed, on_frame=None), one battle in this process
    fight_all: Callable[..., list]  # (card, jobs=1, on_done=None), in the order of the card
    summary: Callable[[object], str]  # one line of the practice report, about the first fighter
    trace: Callable[[object], str]
    stat: str  # a column of the leaderboard
    show_stat: Callable[[list], str]  # its value for these fighters
    frame_rate: int  # frames per second at normal speed
    page_data: Callable[[list], dict]  # what the replay page draws
    replay_page: Callable[[dict], str]
