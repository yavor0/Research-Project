from __future__ import annotations

from typing import Any, NotRequired, TypedDict


class TraceStep(TypedDict):
    step: int
    actor: str
    role: str
    target: str | None
    content: str


class PreparedTrace(TypedDict):
    dataset: str
    trace_id: str
    subset: str
    question_id: str
    source_file: str
    question: str
    agents: list[str]
    steps: list[TraceStep]
    agent_context: dict[str, Any] | None
    gold_agent: str
    gold_step: int
    gold_reason: str


class ValidationReport(TypedDict):
    valid: bool
    checks: dict[str, bool]
    errors: list[str]
    counts: dict[str, Any]
    missing_files: NotRequired[list[str]]
    unexpected_files: NotRequired[list[str]]
