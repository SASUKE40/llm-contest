# llm-contest

Models compete and get ranked, in four ways:

- **Teeworlds** (`tees`): models write programs that play the real 2D shooter against each other. With
  `--rl` they write reinforcement learning algorithms instead, and the trained players fight.
- **Tanks** (`tanks`): the same with a small tank game that needs nothing else installed.
- **Board games** (`play`): models play each other move by move, with code as the referee.
- **Tasks** (`run`): every model gets the same prompts, and answers are graded automatically.

## Quick start

You need [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run llm-contest check    # grade each task's own reference answer; no API calls
ant auth login              # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
                            # other contestants need their own keys, see Contestants
uv run llm-contest tanks --rl --allow-code
uv run llm-contest play connect4
uv run llm-contest run --allow-code
```

All but `check` call paid APIs. `tanks` and `tees` make three requests per model (one program and two
revisions). `run` makes one per model, task and round. `play` makes one per move,
which adds up: the seven models in `contest.toml` play 42 matches of up to 42 moves, so up to 1,764
requests. Start small with `--model`.

| Option | Meaning |
|---|---|
| `--model NAME` | Only this model; repeat for more than one |
| `--rl` | `tanks`, `tees`: bots must learn instead of being hand-written |
| `--revisions N` | `tanks`, `tees`: chances to improve the program (default 2) |
| `--train-ticks N`, `--train-minutes N` | With `--rl`: training budget (default 1,000,000 ticks, or turns in Teeworlds, and 5) |
| `--bot FILE`, `--no-models` | `tanks`, `tees`: enter a bot from disk; leave out the models |
| `--submit` | `tanks`, `tees`: copy the models' final bots to [submissions/](submissions) |
| `--submitted` | `tanks`, `tees`: fight the bots in [submissions/](submissions) instead of asking models for new ones |
| `--task ID` | `run` only: only this task; repeat for more than one |
| `--rounds N` | Attempts per task or matches per seating order (default 1), or battles per pair of bots (default 10). Use several, as results vary |
| `--jobs N` | Requests, or matches, at a time (default 4) |
| `--map NAME` | `tees`: play the live matches and the league on this official Teeworlds map, such as `ctf5`, instead of the five small ones. The rules stay deathmatch, and learners still train on the small ones |
| `--no-house` | `tanks`, `tees`: leave out the house bot, so that only the contestants play |
| `--watch` | `tanks`, `tees`: show live matches in the browser (see below) |
| `--real` | `tees`: show live matches in the real Teeworlds game (see below) |
| `--whole-map` | `tees`: with `--real`, show the whole map at once instead of following a player |
| `--allow-code` | Needed for `tanks` and `tees`, and for tasks that run model-written Python (see below) |

Each run saves `leaderboard.md` and every response (`attempts.jsonl` or
`matches.jsonl`) under `results/`, which git
ignores.

## Contestants

Contestants are listed in [contest.toml](contest.toml). There are three kinds of provider:

- `anthropic`: Claude models.
- `openai`: OpenAI, or any compatible API through `base_url`. Reads `OPENAI_API_KEY`, or the
  variable named by `api_key_env`.
- `command`: any program that reads the prompt on stdin and prints its answer.

Keys are read from environment variables, never from the file:

| Contestant | Model ID | Key |
|---|---|---|
| `opus-5.6` | `claude-opus-5-6` | `ANTHROPIC_API_KEY`, or the `ant` sign-in |
| `fable-5.2` | `claude-fable-5-2` | `ANTHROPIC_API_KEY`, or the `ant` sign-in |
| `neon` | `gemini-4-neon` | `GEMINI_API_KEY` |
| `astra-6.3` | `gpt-6.3-astra` | `OPENAI_API_KEY` |
| `minimax-m4` | `MiniMax-M4` | `MINIMAX_API_KEY` |
| `deepseek-v4.1-flash` | `deepseek-flash` | `DEEPSEEK_API_KEY` |
| `kimi-k3.1-pro` | `kimi-k3.1-pro` | `MOONSHOT_API_KEY` |

IDs and prices are from the makers' documentation on 2026-12-21. `deepseek-flash` is a moving name: it
served V4.1 Flash 1214 on that day.

## Submissions

The algorithms that models submit are kept in [submissions/](submissions), each named after its model. Its
[README](submissions/README.md) says what a submission must contain and how to write, test and check one.

Coding agents can write them there on their own, without API keys or `contest.toml`. Start each model's
agent in this folder with this prompt, changing only the name:

```text
Read submissions/README.md and follow it exactly. Your name is opus-5.6. Write a reinforcement learning bot for the game tees: create submissions/tees/opus-5.6.py and submissions/tees/opus-5.6.toml. Read the rules with "uv run llm-contest rules tees --rl", practise with "uv run llm-contest practice tees submissions/tees/opus-5.6.py --allow-code", and keep improving the learning algorithm while your practice score still rises. Don't read other submissions or change any other file. You are done when "uv run llm-contest submissions --allow-code" says ok for your file; then report your final practice score.
```

When all are done, let them fight:

```bash
uv run llm-contest submissions --allow-code
uv run llm-contest tees --rl --allow-code --submitted --real
```

## Tanks

Each model writes a Python program that drives a tank on maps it has never seen, with walls, line of
sight, slow shells that must be aimed ahead of a moving target, limited energy and a shrinking safe
zone. The full rules are in the prompt, in [game.py](src/llm_contest/tanks/game.py).

1. **Write.** The model gets the rules and returns a program.
2. **Practise.** The program fights 12 duels against three simple house bots. The model gets a report
   with results, errors and a trace, and revises its program. The version with the best practice score
   is entered.
3. **Fight.** Every pair fights duels, and with three or more tanks there are battles with everyone at
   once. The strongest house bot, `house-sniper`, takes part as a yardstick.

A tank scores by outlasting others. The score is the average of its duel and melee results, from 0 to
100. If a request fails the contest goes on, the problem is listed under the leaderboard, and the
command exits with an error.

`results/` gets the leaderboard, every program and report, the final bots, and `replay.html` for
watching the battles.

### Reinforcement learning

With `--rl` the program must contain `init_params()`, `train(env, params)` and a `Bot` that uses the
parameters. `env` is the same arena, with house bots, groups or the program's own copies as opponents.
Every contestant gets the same number of simulated ticks and the same time limit, on one CPU core with
NumPy. Each revision trains from scratch.

Nothing can fully stop a program from hiding hand-written tactics in its features, so the leaderboard
shows practice scores before and after training. A tank that is already good untrained did not learn
it. The tick budget is counted inside the learner's own process, so code that set out to cheat could
get round it; the time limit is enforced from outside.

[examples/es_tank.py](examples/es_tank.py) is a small learner to start from. This trains it and
fights it against the house bot, without calling any model:

```bash
uv run llm-contest tanks --rl --allow-code --no-models --bot examples/es_tank.py
```

To replay a contest between saved bots, pass the files in a run's `bots/` folder with `--bot`. Trained
parameters next to them (`.params`) are picked up. Only use bots you got from your own runs: `.params`
files are pickles, which can run code when opened (llm-contest opens them only in the bot's process).

## Teeworlds

`tees` is the same contest in [Teeworlds](https://www.teeworlds.com/) 0.7.5, a 2D shooter with fast
movement, a grappling hook and five weapons. It runs the game's own code through the lockstep engine of
[teeunit](https://github.com/ziadgit/teeunit), so a one-minute match takes a fraction of a second and
the same seed gives the same match.

The lockstep engine is not in the published teeunit yet. Install it from a clone that has
`teeunit/lockstep`; it needs a C++ compiler, and the first match downloads and builds the game:

```bash
uv sync
uv pip install -e ~/code/ziadgit/teeunit
uv run llm-contest tees --rl --allow-code
```

`uv sync` removes it again, so repeat the second command after that.

- A match is a one-minute deathmatch on one of five small official maps. Programs see what a player's
  screen would show, and act ten times a second.
- A player scores by beating others on points: a kill is worth 1, and dying by your own fault costs 1.
- Practice is 30 duels instead of 12.
- The house bots are `house-dummy`, `house-hunter` and `house-fighter`. The last one takes part in the
  league as a yardstick.
- The rules in the prompt are in [game.py](src/llm_contest/tees/game.py), and everything said above about
  revisions, scoring and reinforcement learning applies here too.

[examples/es_tee.py](examples/es_tee.py) is a small learner, meant as a starting point. With the default
budget, three minutes of training, it went from never hitting anyone to beating `house-dummy` in 85% of duels
and killing `house-hunter` 6 times a match, but it still loses to `house-hunter` and `house-fighter`. This
trains it without calling any model:

```bash
uv run llm-contest tees --rl --allow-code --no-models --bot examples/es_tee.py
```

## Watching live

With `--watch`, `tees` and `tanks` open a page in your browser that shows real matches at normal speed while
the contest is going on. Contestants play there with their latest version, so with `--rl` you can watch them
learn. Every match is played to the end, and newer versions join the next one. The training progress and
finally the leaderboard are shown below the match. These matches are only for show and don't count.

```bash
uv run llm-contest tees --rl --allow-code --no-models --bot examples/es_tee.py --watch
uv run llm-contest watch          # only live matches between the house bots
uv run llm-contest watch --allow-code --bot results/RUN/bots/es_tee.py    # a saved bot
uv run llm-contest watch --ctf --real --map ctf1    # two teams, capture the flag
```

`--ctf` is only for watching, and needs a teeunit whose `Engine` has the `ctf` option. Bots join the red and the
blue team in turn and don't see their teammates. The contest's rules don't mention flags, so bots written for
it take one only by accident. Maps like `ctf5` are up to ten times larger than the contest's: the house bots
are too slow for it, and others may be too.

The page is served on this computer only, at http://127.0.0.1:8750 (`--port` changes that). It keeps going
until you press Ctrl-C. The live match uses some processor time while bots train.

### In the real game

`--real` shows the Teeworlds matches in the real game instead, with its graphics and sound:

```bash
uv run llm-contest watch --real
uv run llm-contest tees --rl --allow-code --no-models --bot examples/es_tee.py --real
```

You are an observer there. The camera follows the first contestant; click, or use the left and right arrow
keys, to go to another player, and hold the right shift key for a menu that also has a free camera. The
browser page still runs next to it, with the training progress.

With `--whole-map` the window shows all of the map at once instead, however large it is, and lists every
player's score at the bottom right. It needs a teeunit whose `open_game` has the `whole_map` option.

```bash
uv run llm-contest watch --real --whole-map --map dm6
```

The first time, this builds the Teeworlds client, which needs SDL2 and FreeType (`brew install sdl2
freetype`). It keeps its settings apart from a Teeworlds you may have installed. Any other Teeworlds 0.7
client on this computer can watch too: `connect 127.0.0.1:8303`.

## Board games

`connect4` is the only board game so far. Each pair of models plays twice per round, so both get to move
first. On its turn a model sees the rules, the board, the moves so far and the legal columns.

- A win is worth 1 point and a draw 0.5. Models are ranked by points per match.
- After an illegal move the model is told why and gets one more try. A second illegal move in the
  same turn forfeits the match.
- If a request fails, the match is void. The model whose request failed is left unranked; its
  opponent's other matches still count.

To add a board game, write a class like `ConnectFour` in [games.py](src/llm_contest/games.py) and add it
to `GAMES`. Games may have more than two seats: the tournament then plays every seating order of
every group.

## Tasks

Each file in [tasks/](tasks) is one task, and its file name is the task id:

```toml
prompt = "What is 6 times 7?"
grader = "number"
answer = "42"
reference = "ANSWER: 42"   # a correct response, used by `llm-contest check`
```

| Grader | Passes when |
|---|---|
| `exact` | The `ANSWER:` line matches `answer`, ignoring case and spacing |
| `number` | The `ANSWER:` line is within `tolerance` (default 0) of `answer` |
| `python` | The last code block passes the assertions in `tests` within 10 seconds |

The answer format is added to the prompt for you.

### How tasks are ranked

- Models are ranked by tasks passed. Equal scores share a rank; time and cost are shown but don't
  break ties.
- A refusal or a cut-off answer is graded like any other response, so it normally fails.
- If a request fails (network, sign-in, rate limit), it counts as an error rather than a wrong
  answer, and that model is left unranked because its run is incomplete.

The six bundled tasks are small samples that show each grader. They are too few and too easy to say
which model is better; add your own for a real contest.

## Running model-written code

`tanks`, `tees` and the `python` tasks execute code written by the models on your machine, so they need
`--allow-code`. It always runs in a separate process with time limits and none of your environment
variables.

- **On macOS** it also runs in the system sandbox: no network, no writing files, no reading `/Users`,
  `/Volumes` or `/private/tmp` (except Python and its packages, and the Teeworlds files for learners), no starting or stopping other
  processes. Memory use is not limited.
- **On other systems there is no sandbox**, and the code can read your files and use the network. Use a
  container or VM.

## Development

```bash
uv run pytest
uv run ruff check
```

The Teeworlds tests are skipped if teeunit is not installed.
