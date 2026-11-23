"""Measure a curator model against scenes whose right answer is known.

`cases.json` lists frames with the narration they are checked against and
whether the picture truly fits. Run this before and after changing the
curator's model, instructions or settings to see whether the change helped.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

from autopilot import curator
from autopilot.settings import STATE_DIR

BENCH_DIR = STATE_DIR / "curator_bench"
CASES_FILE = "cases.json"


@dataclass(frozen=True)
class BenchResult:
    total: int
    correct: int
    false_rejects: tuple[str, ...]  # fits, but the curator failed it
    false_accepts: tuple[str, ...]  # does not fit, but the curator passed it
    errors: tuple[str, ...]
    seconds_per_case: float

    @property
    def accuracy(self) -> float:
        return self.correct / self.total if self.total else 0.0


def load_cases(bench_dir: Path = BENCH_DIR) -> list[dict]:
    return json.loads((bench_dir / CASES_FILE).read_text(encoding="utf-8"))


def score_cases(cases: list[dict], judge) -> BenchResult:
    """`judge(case)` returns True when the curator passes the scene."""
    false_rejects: list[str] = []
    false_accepts: list[str] = []
    errors: list[str] = []
    started = time.monotonic()
    for case in cases:
        try:
            passed = judge(case)
        except curator.CuratorError:
            errors.append(case["id"])
            continue
        if case["fits"] and not passed:
            false_rejects.append(case["id"])
        elif not case["fits"] and passed:
            false_accepts.append(case["id"])
    elapsed = time.monotonic() - started
    wrong = len(false_rejects) + len(false_accepts) + len(errors)
    return BenchResult(
        total=len(cases),
        correct=len(cases) - wrong,
        false_rejects=tuple(false_rejects),
        false_accepts=tuple(false_accepts),
        errors=tuple(errors),
        seconds_per_case=elapsed / len(cases) if cases else 0.0,
    )


def run_bench(model: str, bench_dir: Path = BENCH_DIR) -> BenchResult:
    def judge(case: dict) -> bool:
        prompt = curator.build_check_prompt(
            case["topic"], case["narration"], case["before"], case["after"]
        )
        reply = curator.ask_vision_model(model, prompt, bench_dir / case["frame"])
        return not curator.parse_check(reply, 0, case["narration"]).failed

    return score_cases(load_cases(bench_dir), judge)


def format_result(model: str, result: BenchResult) -> str:
    return "\n".join(
        [
            f"model: {model}",
            f"correct: {result.correct}/{result.total} ({result.accuracy:.0%})",
            f"wrongly rejected ({len(result.false_rejects)}): {', '.join(result.false_rejects)}",
            f"wrongly accepted ({len(result.false_accepts)}): {', '.join(result.false_accepts)}",
            f"unreadable replies: {len(result.errors)}",
            f"time per scene: {result.seconds_per_case:.1f}s",
        ]
    )
