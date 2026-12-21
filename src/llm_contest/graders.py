"""Decide whether a response solves a task."""

import re
import secrets
import subprocess

from .config import Task
from .sandbox import ENV, python_command

CODE_TIMEOUT = 10

INSTRUCTIONS = {
    "exact": "End your response with a line of the form `ANSWER: <answer>`.",
    "number": "End your response with a line of the form `ANSWER: <number>`.",
    "python": "Put your complete solution in a single ```python code block.",
}


def full_prompt(task: Task) -> str:
    return f"{task.prompt.strip()}\n\n{INSTRUCTIONS[task.grader]}"


def final_answer(text: str) -> str | None:
    found = re.findall(r"^[\s*_`]*ANSWER[\s*_`]*:(.*)$", text, re.MULTILINE | re.IGNORECASE)
    return found[-1].strip().strip("*_` ") if found else None


def last_code_block(text: str) -> str | None:
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    return blocks[-1] if blocks else None


def _grade_exact(task: Task, text: str) -> tuple[bool, str]:
    got = final_answer(text)
    if got is None:
        return False, "no ANSWER line"

    def norm(s):
        return " ".join(s.casefold().split()).rstrip(".")

    return norm(got) == norm(task.answer), f"answered {got!r}"


def _grade_number(task: Task, text: str) -> tuple[bool, str]:
    got = final_answer(text)
    if got is None:
        return False, "no ANSWER line"
    try:
        value = float(got.replace(",", "").rstrip("."))
    except ValueError:
        return False, f"not a number: {got!r}"
    return abs(value - float(task.answer)) <= task.tolerance, f"answered {got!r}"


def _grade_python(task: Task, text: str) -> tuple[bool, str]:
    code = last_code_block(text)
    if code is None:
        return False, "no code block"
    # The tests only count if this token is printed, so exiting early is not a pass.
    token = secrets.token_hex(16)
    program = (
        f"exec(compile({code!r}, 'solution.py', 'exec'), globals())\n"
        f"{task.tests}\nprint({token!r})\n"
    )
    try:
        done = subprocess.run(
            [*python_command(), "-"],
            check=False,
            input=program,
            capture_output=True,
            text=True,
            cwd="/",
            env=ENV,
            timeout=CODE_TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        return False, f"timed out after {CODE_TIMEOUT}s"
    if done.returncode == 0 and token in done.stdout:
        return True, "tests passed"
    errors = done.stderr.strip().splitlines()
    return False, errors[-1][:300] if errors else "tests did not finish"


def grade(task: Task, text: str) -> tuple[bool, str]:
    return {"exact": _grade_exact, "number": _grade_number, "python": _grade_python}[
        task.grader
    ](task, text)
