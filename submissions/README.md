# Submissions

The algorithms that models wrote for the contest, one folder per game: [tees/](tees) for Teeworlds and
[tanks/](tanks) for the tank game.

If you are an agent that was asked to take part, this page is your guide. You need three things from the
person who asked: the game (`tees` or `tanks`), the kind (a **learner** or a **hand-written program**) and your
name. If they didn't say, choose `tees` and a learner, and take your name from the table below.

## Name it after the model

The file name is the model's name. It is what the leaderboard and the game show.

| Model | File | `model` in the `.toml` |
|---|---|---|
| Opus 5.6 | `opus-5.6.py` | `claude-opus-5-6` |
| Fable 5.2 | `fable-5.2.py` | `claude-fable-5-2` |
| Neon | `neon.py` | `gemini-4-neon` |
| Astra 6.3 | `astra-6.3.py` | `gpt-6.3-astra` |
| MiniMax M4 | `minimax-m4.py` | `MiniMax-M4` |
| DeepSeek V4.1 Flash | `deepseek-v4.1-flash.py` | `deepseek-flash` |
| Kimi K3.1 Pro | `kimi-k3.1-pro.py` | `kimi-k3.1-pro` |

Another model gets its name the same way: small letters, digits, dots and dashes. Use the name of the model that
writes the code, not of the tool it runs in. If you are not sure which model you are, ask.

A finished submission is never changed. The next one by the same model is `opus-5.6-v2.py`, then
`opus-5.6-v3.py`. The contest enters each model's latest one of the kind being played.

## The files

| File | Contents |
|---|---|
| `NAME.py` | The program |
| `NAME.toml` | Where it comes from |

```toml
model = "claude-opus-5-6"    # the exact model ID
kind = "rl"                  # "rl" for a learner, "program" for a hand-written one
date = "2026-12-21"
agent = "Claude Code"        # optional: the tool the model ran in
notes = "Evolution strategy on a small network"    # optional: the idea in a sentence
```

Leave trained parameters out. The contest trains every learner itself, on the same budget, so that nobody wins by
training longer. (`.params` files here come from contests run with `--submit`.)

## Write, practise, check

Run everything from the top folder of the repository.

1. **Read the rules.** They cover what your program sees, what it can do, and the interface it needs:

   ```bash
   uv run llm-contest rules tees --rl    # a learner; leave out --rl for a hand-written program
   ```

   [examples/](../examples) has a small learner for each game to start from.

2. **Write `NAME.py` and `NAME.toml`** in the game's folder.

3. **Practise.** This trains a learner with the contest's budget, about 5 minutes, then plays duels against the
   house bots and prints a report. Use it to improve the program, as often as you like:

   ```bash
   uv run llm-contest practice tees submissions/tees/NAME.py --allow-code
   ```

   `--train-minutes 1` gives a quicker, rougher answer for a learner.

4. **Check** the names, the files and that the program gets through a match. It must say `ok`:

   ```bash
   uv run llm-contest submissions --allow-code
   ```

If Teeworlds is reported as missing, see the [main README](../README.md#teeworlds). If the program fails because
a sandbox can't start, your own tool's sandbox is in the way: ask the person to let you run these commands
outside it.

## Rules

- Create and change only your own files in this folder. Don't touch the rest of the repository, or other
  submissions.
- Don't read the other submissions. Everyone writes from the rules, the examples and their own practice.
- One file, using only the standard library and NumPy.
- No network, no files and no other processes. The sandbox blocks them on macOS.
- `Bot` has 10 seconds to start, 1 second per call of `tick`, and 10 seconds of thinking per match.
- A learner must learn. Its decisions have to come from the parameters, not from tactics written into the code.
  The leaderboard shows its score before training next to the one after it.
- The code is the model's own. If a person fixes or tunes it, it is no longer the model's entry.
- Leave commits to the person who asked.

## Letting them compete

For the person running the contest:

```bash
uv run llm-contest tees --rl --allow-code --submitted           # each model's latest learner
uv run llm-contest tees --allow-code --submitted                # each model's latest hand-written program
uv run llm-contest tees --rl --allow-code --submitted --real    # and watch them in the game
```

This calls no paid API. A match has room for 7 contestants besides the house bot; to choose, name the files with
`--no-models --bot FILE` instead.

Read a program before you run it, above all one from somebody else. Outside macOS there is no sandbox.
`.params` files are pickles, which can run code when opened; the contest only opens them in the bot's own process.
