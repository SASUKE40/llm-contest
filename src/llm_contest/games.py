"""Rules of the games. The code is the referee; models only name their move.

A game needs `seats`, `max_moves`, `turn` (whose move it is), `outcome` (None while playing, then
the points for each seat), `prompt()` for the player to move and `play(move)`.
"""

ROWS, COLUMNS = 6, 7
PIECES = "XO"


class IllegalMove(Exception):
    pass


class ConnectFour:
    seats = 2
    max_moves = ROWS * COLUMNS

    def __init__(self):
        self.columns: list[list[int]] = [[] for _ in range(COLUMNS)]  # bottom to top
        self.moves: list[int] = []
        self.outcome: tuple[float, ...] | None = None

    @property
    def turn(self) -> int:
        return len(self.moves) % 2

    def _at(self, column: int, row: int) -> int | None:
        if 0 <= column < COLUMNS and 0 <= row < len(self.columns[column]):
            return self.columns[column][row]
        return None

    def board(self) -> str:
        lines = []
        for row in reversed(range(ROWS)):
            cells = [self._at(c, row) for c in range(COLUMNS)]
            lines.append(" ".join("." if cell is None else PIECES[cell] for cell in cells))
        return "\n".join([" ".join(str(c + 1) for c in range(COLUMNS)), *lines])

    def prompt(self) -> str:
        me, other = PIECES[self.turn], PIECES[1 - self.turn]
        legal = [str(c + 1) for c in range(COLUMNS) if len(self.columns[c]) < ROWS]
        return f"""You are playing Connect Four as {me} against {other}. X moved first.

Players take turns dropping one piece into a column, where it falls to the lowest empty cell. The
first to get four of their own pieces in a row, horizontally, vertically or diagonally, wins. If
the board fills up first, the game is a draw.

The board, with column numbers on top and empty cells shown as dots:

{self.board()}

Columns played so far, in order: {" ".join(map(str, self.moves)) or "none"}
Columns you can play: {", ".join(legal)}

It is your move. End your response with a line of the form `ANSWER: <column number>`."""

    def play(self, move: str) -> None:
        if move not in [str(c + 1) for c in range(COLUMNS)]:
            raise IllegalMove(f"{move!r} is not a column number from 1 to {COLUMNS}")
        column, player = int(move) - 1, self.turn
        if len(self.columns[column]) == ROWS:
            raise IllegalMove(f"column {move} is full")
        self.columns[column].append(player)
        self.moves.append(int(move))
        if self._wins(column, len(self.columns[column]) - 1, player):
            self.outcome = (1.0, 0.0) if player == 0 else (0.0, 1.0)
        elif len(self.moves) == self.max_moves:
            self.outcome = (0.5, 0.5)

    def _wins(self, column: int, row: int, player: int) -> bool:
        for dc, dr in [(1, 0), (0, 1), (1, 1), (1, -1)]:
            length = 1
            for sign in (1, -1):
                c, r = column + sign * dc, row + sign * dr
                while self._at(c, r) == player:
                    length += 1
                    c, r = c + sign * dc, r + sign * dr
            if length >= 4:
                return True
        return False


GAMES = {"connect4": ConnectFour}
