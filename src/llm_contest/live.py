"""Show matches in the browser while they are being played."""

import json
import queue
import threading
import time
import traceback
from collections import deque
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .bots import Entrant
from .game import Game

PAUSE = 4.0  # seconds to look at the result


class Live:
    """A local web page with an endless series of real-time matches between the latest bots.

    Before there are contestants, the house bots play. After that every match is played to the end, and
    newer versions join the next one. Without `house`, contestants only meet each other. A stage also
    shows the matches elsewhere: it has its own fight(), frame_rate, rest() and close().
    """

    def __init__(self, game: Game, port: int = 0, stage=None, house: bool = True):
        self.stage = stage
        self.house = house
        if stage:
            game = replace(game, fight=stage.fight, frame_rate=stage.frame_rate)
        self.game = game
        self._bots: dict[str, Entrant] = {}
        self._changed = threading.Event()  # there is a new version of a bot
        self._closed = threading.Event()
        self._started = threading.Event()
        self._lock = threading.Lock()  # for everything below
        self._clients: set[queue.SimpleQueue] = set()
        self._match: dict | None = None  # what the page needs to draw the current match so far
        self._status = {"lines": deque(maxlen=6), "table": ""}
        self._due = 0.0

        self._server = ThreadingHTTPServer(("127.0.0.1", port), _handler(self))
        self._server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self._server.server_port}/"
        self._player = threading.Thread(target=self._play, daemon=True)
        self._player.start()
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def show(self, bot: Entrant, note: str = "") -> None:
        """Let this version of a bot play from now on."""
        self._bots = self._bots | {bot.name: bot}
        self._changed.set()
        if note:
            self.say(note, bot.name)

    def say(self, line: str, about: str = "") -> None:
        """Add a line below the match. It replaces the last one if that is about the same."""
        with self._lock:
            lines = self._status["lines"]
            if about and lines and lines[-1][0] == about:
                lines.pop()
            lines.append((about, line))
            self._send("status", self._status_data())

    def table(self, text: str) -> None:
        with self._lock:
            self._status["table"] = text
            self._send("status", self._status_data())

    def close(self) -> None:
        self._closed.set()
        self._player.join(5)
        self._server.shutdown()
        self._server.server_close()
        if self.stage:
            self.stage.close()

    # The matches

    def _play(self) -> None:
        number = 0
        while not self._closed.is_set():
            number += 1
            self._changed.clear()
            house = self.game.house_bots()
            bots = list(self._bots.values())
            if self.house and bots:
                bots += [b for b in house if b.name == self.game.baseline]
            # The house bots only fill the time until the contestants can play.
            filler = len(bots) < 2
            if filler:
                bots = house
            first = True

            def on_frame(battle, frame, filler=filler) -> bool:
                nonlocal first
                self._frame(battle, frame, first)
                first = False
                return not (filler and self._changed.is_set() or self._closed.is_set())

            try:
                battle = self.game.fight(list(bots), f"live-{number}", on_frame=on_frame)
            except Exception:  # noqa: BLE001 - the contest goes on without the live view
                self.say(f"The live match failed: {traceback.format_exc(limit=-1)}")
                self._rest()
                continue
            if battle.finished:
                result = self.game.page_data([battle])["battles"][0]
                del result["frames"]
                with self._lock:
                    self._match["battles"][0] |= result | {"live": False}
                    self._send("end", result)
                self._rest()

    def _rest(self) -> None:
        if self.stage:
            self.stage.rest(PAUSE)
        self._closed.wait(0.1 if self.stage else PAUSE)

    def _frame(self, battle, frame, first: bool) -> None:
        now = time.monotonic()
        if first:
            self._due = now
        self._due = max(self._due, now - 0.2)  # after a hiccup, do not race to catch up
        self._closed.wait(max(0.0, self._due - now))
        self._due += 1 / self.game.frame_rate
        with self._lock:
            if first:
                self._match = self.game.page_data([battle])
                self._match["battles"][0] |= {"frames": [frame], "live": True}
                self._send("start", self._match)
                self._started.set()
            else:
                self._match["battles"][0]["frames"].append(frame)
                self._send("frame", frame)

    # The page

    def _status_data(self) -> dict:
        lines = [line for _, line in self._status["lines"]]
        return {"lines": lines, "table": self._status["table"]}

    def _send(self, event: str, data) -> None:
        if self._clients:
            message = _event(event, data)
            for client in self._clients:
                client.put(message)

    def _join(self) -> queue.SimpleQueue:
        """A queue of all that happens from now on, beginning with the match so far."""
        client = queue.SimpleQueue()
        self._started.wait(30)
        with self._lock:
            if self._match:
                client.put(_event("start", self._match))
            client.put(_event("status", self._status_data()))
            self._clients.add(client)
        return client

    def _page(self) -> str:
        self._started.wait(30)
        with self._lock:
            page = self.game.replay_page(self._match)
        script = (Path(__file__).parent / "live.js").read_text()
        return page.replace("</html>", f"<script>\n{script}</script>\n</html>")


def _event(name: str, data) -> bytes:
    return f"event: {name}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n".encode()


def _handler(live: Live):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/":
                body = live._page().encode()
                self._head("text/html; charset=utf-8", len(body))
                self.wfile.write(body)
            elif self.path == "/events":
                self._head("text/event-stream")
                self._stream()
            else:
                self.send_error(404)

        def _head(self, kind: str, length: int | None = None) -> None:
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            if length is not None:
                self.send_header("Content-Length", str(length))
            self.end_headers()

        def _stream(self) -> None:
            client = live._join()
            try:
                while not live._closed.is_set():
                    try:
                        self.wfile.write(client.get(timeout=1))
                    except queue.Empty:
                        self.wfile.write(b": still here\n\n")
            except OSError:
                pass  # the page was closed
            finally:
                with live._lock:
                    live._clients.discard(client)

        def log_message(self, *_):
            pass

    return Handler
