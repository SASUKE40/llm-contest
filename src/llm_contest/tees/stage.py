"""Show live matches in the real Teeworlds game."""

import subprocess

from ..config import ConfigError
from .battle import Battle, engine_files, fight, with_map


class Stage:
    """The bots play on a Teeworlds server of our own, where the game's window watches them."""

    frame_rate = float("inf")  # the server keeps the time

    def __init__(
        self, port: int, map: str | None = None, ctf: bool = False, whole_map: bool = False
    ):
        self.map, self.ctf, self.whole_map = map, ctf, whole_map
        maps = with_map(engine_files(), map)["maps"]
        try:
            from teeunit.lockstep.live import LiveServer
        except ImportError:
            raise ConfigError(
                "--real needs a newer teeunit, one with teeunit.lockstep.live"
            ) from None
        try:
            self._server = LiveServer(port)
        except (OSError, RuntimeError) as e:
            raise ConfigError(f"cannot start the Teeworlds server: {e}") from None
        self._files = {"library": str(self._server.library), "maps": maps}
        self._window: subprocess.Popen | None = None
        self.address = f"127.0.0.1:{port}"

    def open_window(self) -> None:
        """The window follows one player, or with `whole_map` shows all of the map at once."""
        try:
            if self.whole_map:
                self._window = self._server.open_game(whole_map=True)
            else:
                self._window = self._server.open_game()
        except TypeError:
            raise ConfigError(
                "--whole-map needs a newer teeunit, one whose open_game has whole_map"
            ) from None
        except (OSError, RuntimeError) as e:
            raise ConfigError(f"cannot open the Teeworlds game: {e}") from None

    def fight(self, entrants, seed: str, on_frame=None) -> Battle:
        self._server.dress([e.name for e in entrants])
        # Follow the first contestant, or the best house bot.
        star = next((i for i, e in enumerate(entrants) if not e.name.startswith("house-")), None)
        self._server.follow(len(entrants) - 1 if star is None else star)
        battle = fight(
            entrants, seed, files=self._files, on_frame=on_frame, map=self.map, ctf=self.ctf
        )
        if battle.finished:
            self._server.finish()
        return battle

    def rest(self, seconds: float) -> None:
        self._server.rest(seconds)

    def close(self) -> None:
        self._server.close()
        if self._window and self._window.poll() is None:
            self._window.terminate()
