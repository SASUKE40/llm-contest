"""Send a prompt to a contestant and get its answer back."""

import os
import subprocess
from dataclasses import dataclass
from functools import lru_cache

from .config import Model

TIMEOUT = 1200  # seconds; thinking about a whole program takes long


@dataclass(frozen=True)
class Reply:
    text: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    note: str = ""  # why the answer may be missing or cut short


def cost_of(m: Model, reply: Reply) -> float | None:
    if None in (m.input_price, m.output_price, reply.input_tokens, reply.output_tokens):
        return None
    return (reply.input_tokens * m.input_price + reply.output_tokens * m.output_price) / 1e6


@lru_cache
def _anthropic(base_url: str | None, api_key_env: str | None):
    import anthropic

    key = {"api_key": os.environ[api_key_env]} if api_key_env else {}
    return anthropic.Anthropic(base_url=base_url, timeout=TIMEOUT, **key)


@lru_cache
def _openai(base_url: str | None, api_key_env: str | None):
    import openai

    key = {"api_key": os.environ[api_key_env]} if api_key_env else {}
    return openai.OpenAI(base_url=base_url, timeout=TIMEOUT, **key)


def _ask_anthropic(m: Model, prompt: str) -> Reply:
    # No refusal fallback on purpose: it would let another model answer for this contestant.
    request = {
        "model": m.model,
        "max_tokens": 64000,
        "messages": [{"role": "user", "content": prompt}],
        **m.options,
    }
    with _anthropic(m.base_url, m.api_key_env).messages.stream(**request) as stream:
        msg = stream.get_final_message()
    return Reply(
        text="".join(b.text for b in msg.content if b.type == "text"),
        input_tokens=msg.usage.input_tokens,
        output_tokens=msg.usage.output_tokens,
        note="" if msg.stop_reason == "end_turn" else f"stopped: {msg.stop_reason}",
    )


def _ask_openai(m: Model, prompt: str) -> Reply:
    request = {
        "model": m.model,
        "messages": [{"role": "user", "content": prompt}],
        **m.options,
    }
    done = _openai(m.base_url, m.api_key_env).chat.completions.create(**request)
    choice = done.choices[0]
    return Reply(
        text=choice.message.content or "",
        input_tokens=done.usage.prompt_tokens if done.usage else None,
        output_tokens=done.usage.completion_tokens if done.usage else None,
        note="" if choice.finish_reason == "stop" else f"stopped: {choice.finish_reason}",
    )


def _ask_command(m: Model, prompt: str) -> Reply:
    done = subprocess.run(
        m.command, check=False, input=prompt, capture_output=True, text=True, timeout=TIMEOUT
    )
    if done.returncode:
        raise RuntimeError(f"exit code {done.returncode}: {done.stderr.strip()[-500:]}")
    return Reply(text=done.stdout)


def ask(m: Model, prompt: str) -> Reply:
    if m.api_key_env and not os.environ.get(m.api_key_env):
        raise RuntimeError(f"{m.api_key_env} is not set")
    return {"anthropic": _ask_anthropic, "openai": _ask_openai, "command": _ask_command}[
        m.provider
    ](m, prompt)
