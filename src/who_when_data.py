from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .io_utils import load_json, write_json, write_jsonl
from .rendering import render_trace
from .schemas import PreparedTrace, TraceStep, ValidationReport


DATASET_NAME = "who_when"
SUBSET_DIRS = {
    "algorithm_generated": "Algorithm-Generated",
    "hand_crafted": "Hand-Crafted",
}
EXPECTED_COUNTS = {
    "algorithm_generated": 126,
    "hand_crafted": 58,
}
EXPECTED_TOTAL = sum(EXPECTED_COUNTS.values())
DEFAULT_CONTEXT_BUDGET_TOKENS = 128_000
PREPARED_FILENAME = "who_when_prepared.jsonl"
SUMMARY_FILENAME = "who_when_summary.json"
ANSWER_FIELD_NAMES = {
    "answer",
    "correct_answer",
    "ground_truth",
    "groundtruth",
}

HAND_CRAFTED_ROLE_EXAMPLES = {
    "human": ("human", None),
    "WebSurfer": ("WebSurfer", None),
    "Orchestrator (thought)": ("Orchestrator", None),
    "Orchestrator (-> WebSurfer)": ("Orchestrator", "WebSurfer"),
    "Orchestrator (termination condition)": ("Orchestrator", None),
}


def normalize_agent_name(name: Any) -> str:
    if name is None:
        return ""
    value = str(name).strip()
    if value.lower() == "websurfer":
        return "WebSurfer"
    return value


def parse_hand_crafted_role(role: Any) -> tuple[str, str | None]:
    raw_role = "" if role is None else str(role)
    role_text = raw_role.strip()
    if not role_text:
        return "", None

    actor = role_text
    target: str | None = None
    if role_text.endswith(")") and "(" in role_text:
        actor_part, metadata = role_text.rsplit("(", 1)
        actor = actor_part.strip()
        metadata = metadata[:-1].strip()
        if metadata.startswith("->"):
            target = normalize_agent_name(metadata[2:].strip())

    return normalize_agent_name(actor), target


def _json_files(path: Path) -> list[Path]:
    def sort_key(file_path: Path) -> tuple[int, int | str]:
        if file_path.stem.isdigit():
            return (0, int(file_path.stem))
        return (1, file_path.name)

    return sorted(path.glob("*.json"), key=sort_key)


def _add_agent(agents: list[str], name: Any) -> None:
    normalized = normalize_agent_name(name)
    if not normalized or normalized.lower() == "human":
        return
    if normalized not in agents:
        agents.append(normalized)


def _text(value: Any) -> str:
    if value is None:
        return ""
    return str(value)


def _base_trace(raw: dict[str, Any], subset: str, source_file: str) -> dict[str, Any]:
    question_id = _text(raw.get("question_ID"))
    return {
        "dataset": DATASET_NAME,
        "trace_id": f"{subset}::{question_id}",
        "subset": subset,
        "question_id": question_id,
        "source_file": source_file,
        "question": _text(raw.get("question")),
        "gold_agent": normalize_agent_name(raw.get("mistake_agent")),
        "gold_step": int(raw.get("mistake_step")),
        "gold_reason": _text(raw.get("mistake_reason")),
    }


def _prepare_algorithm_trace(
    raw: dict[str, Any], subset: str, source_file: str
) -> PreparedTrace:
    agents: list[str] = []
    steps: list[TraceStep] = []

    for index, entry in enumerate(raw.get("history", [])):
        actor = normalize_agent_name(entry.get("name"))
        _add_agent(agents, actor)
        steps.append(
            {
                "step": index,
                "actor": actor,
                "role": _text(entry.get("role")),
                "target": None,
                "content": _text(entry.get("content")),
            }
        )

    system_prompt = raw.get("system_prompt")
    agent_context = system_prompt if isinstance(system_prompt, dict) else None
    if agent_context is not None:
        for name in agent_context:
            _add_agent(agents, name)

    base = _base_trace(raw, subset, source_file)
    _add_agent(agents, base["gold_agent"])
    return {
        **base,
        "agents": agents,
        "steps": steps,
        "agent_context": agent_context,
    }


def _prepare_hand_crafted_trace(
    raw: dict[str, Any], subset: str, source_file: str
) -> PreparedTrace:
    agents: list[str] = []
    steps: list[TraceStep] = []

    for index, entry in enumerate(raw.get("history", [])):
        raw_role = _text(entry.get("role"))
        actor, target = parse_hand_crafted_role(raw_role)
        _add_agent(agents, actor)
        _add_agent(agents, target)
        steps.append(
            {
                "step": index,
                "actor": actor,
                "role": raw_role,
                "target": target,
                "content": _text(entry.get("content")),
            }
        )

    base = _base_trace(raw, subset, source_file)
    _add_agent(agents, base["gold_agent"])
    agent_context = raw.get("system_prompt")
    return {
        **base,
        "agents": agents,
        "steps": steps,
        "agent_context": agent_context if isinstance(agent_context, dict) else None,
    }


def prepare_trace(raw: dict[str, Any], subset: str, source_file: str) -> PreparedTrace:
    if subset == "algorithm_generated":
        return _prepare_algorithm_trace(raw, subset, source_file)
    if subset == "hand_crafted":
        return _prepare_hand_crafted_trace(raw, subset, source_file)
    raise ValueError(f"Unknown subset: {subset}")


def prepare_who_when_traces(raw_root: str | Path = "Who_and_When") -> list[PreparedTrace]:
    root = Path(raw_root)
    traces: list[PreparedTrace] = []
    for subset, directory in SUBSET_DIRS.items():
        subset_dir = root / directory
        for path in _json_files(subset_dir):
            source_file = path.relative_to(root).as_posix()
            traces.append(prepare_trace(load_json(path), subset, source_file))
    return traces


def _number_stats(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {
            "min": None,
            "mean": None,
            "median": None,
            "max": None,
            "p95": None,
        }
    sorted_values = sorted(values)
    p95_index = min(len(sorted_values) - 1, math.ceil(len(sorted_values) * 0.95) - 1)
    return {
        "min": min(values),
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "max": max(values),
        "p95": sorted_values[p95_index],
    }


def build_summary(
    traces: list[PreparedTrace],
    context_budget_tokens: int = DEFAULT_CONTEXT_BUDGET_TOKENS,
) -> dict[str, Any]:
    by_subset: dict[str, list[PreparedTrace]] = defaultdict(list)
    for trace in traces:
        by_subset[trace["subset"]].append(trace)

    per_subset: dict[str, Any] = {}
    traces_above_budget = 0
    for subset in SUBSET_DIRS:
        subset_traces = by_subset.get(subset, [])
        step_counts = [len(trace["steps"]) for trace in subset_traces]
        rendered_lengths = [len(render_trace(trace)) for trace in subset_traces]
        approx_tokens = [length / 4 for length in rendered_lengths]
        above_budget_ids = [
            trace["trace_id"]
            for trace, tokens in zip(subset_traces, approx_tokens)
            if tokens > context_budget_tokens
        ]
        traces_above_budget += len(above_budget_ids)
        per_subset[subset] = {
            "traces": len(subset_traces),
            "total_steps": sum(step_counts),
            "mean_steps": statistics.fmean(step_counts) if step_counts else None,
            "median_steps": statistics.median(step_counts) if step_counts else None,
            "max_steps": max(step_counts) if step_counts else None,
            "min_steps": min(step_counts) if step_counts else None,
            "rendered_character_length": _number_stats(
                [float(length) for length in rendered_lengths]
            ),
            "approx_rendered_tokens": _number_stats(
                [float(tokens) for tokens in approx_tokens]
            ),
            "traces_above_context_budget": len(above_budget_ids),
            "trace_ids_above_context_budget": above_budget_ids,
        }

    return {
        "dataset": DATASET_NAME,
        "total_traces": len(traces),
        "traces_per_subset": {
            subset: per_subset[subset]["traces"] for subset in SUBSET_DIRS
        },
        "total_steps_per_subset": {
            subset: per_subset[subset]["total_steps"] for subset in SUBSET_DIRS
        },
        "context_budget_tokens": context_budget_tokens,
        "traces_above_context_budget": traces_above_budget,
        "per_subset": per_subset,
    }


def _raw_trace_map(raw_root: Path) -> dict[str, dict[str, Any]]:
    raw_by_source: dict[str, dict[str, Any]] = {}
    for subset_dir in SUBSET_DIRS.values():
        for path in _json_files(raw_root / subset_dir):
            raw_by_source[path.relative_to(raw_root).as_posix()] = load_json(path)
    return raw_by_source


def _expected_source_files(raw_root: Path) -> set[str]:
    sources: set[str] = set()
    for subset_dir in SUBSET_DIRS.values():
        for path in _json_files(raw_root / subset_dir):
            sources.add(path.relative_to(raw_root).as_posix())
    return sources


def _raw_websurfer_locations(raw: dict[str, Any]) -> list[str]:
    locations: list[str] = []
    if str(raw.get("mistake_agent", "")).strip() == "Websurfer":
        locations.append("mistake_agent")
    for index, entry in enumerate(raw.get("history", [])):
        for key in ("name", "role"):
            if str(entry.get(key, "")).strip() == "Websurfer":
                locations.append(f"history[{index}].{key}")
    system_prompt = raw.get("system_prompt")
    if isinstance(system_prompt, dict):
        for key in system_prompt:
            if str(key).strip() == "Websurfer":
                locations.append("system_prompt")
    return locations


def validate_prepared_traces(
    traces: list[PreparedTrace],
    raw_root: str | Path = "Who_and_When",
    expected_counts: dict[str, int] | None = None,
) -> ValidationReport:
    expected_counts = expected_counts or EXPECTED_COUNTS
    raw_root = Path(raw_root)
    raw_by_source = _raw_trace_map(raw_root)
    expected_sources = _expected_source_files(raw_root)
    loaded_sources = {trace["source_file"] for trace in traces}

    errors: list[str] = []
    checks: dict[str, bool] = {}

    trace_ids = [trace["trace_id"] for trace in traces]
    duplicate_trace_ids = [
        trace_id for trace_id, count in Counter(trace_ids).items() if count > 1
    ]
    checks["trace_id_values_are_unique"] = not duplicate_trace_ids
    if duplicate_trace_ids:
        errors.append(f"Duplicate trace_id values: {duplicate_trace_ids[:10]}")

    subset_counts = Counter(trace["subset"] for trace in traces)
    checks["both_subsets_are_represented"] = all(
        subset_counts.get(subset, 0) > 0 for subset in SUBSET_DIRS
    )
    checks["expected_trace_counts_match"] = all(
        subset_counts.get(subset, 0) == expected
        for subset, expected in expected_counts.items()
    )
    checks["expected_total_trace_count_matches"] = len(traces) == sum(
        expected_counts.values()
    )
    if not checks["expected_trace_counts_match"]:
        errors.append(
            f"Subset counts differ from expected: {dict(subset_counts)} "
            f"vs {expected_counts}"
        )
    if not checks["expected_total_trace_count_matches"]:
        errors.append(
            f"Loaded {len(traces)} traces, expected {sum(expected_counts.values())}"
        )

    missing_files = sorted(expected_sources - loaded_sources)
    unexpected_files = sorted(loaded_sources - expected_sources)
    checks["all_expected_files_loaded"] = not missing_files and not unexpected_files
    if missing_files:
        errors.append(f"Missing raw files: {missing_files[:10]}")
    if unexpected_files:
        errors.append(f"Unexpected source files: {unexpected_files[:10]}")

    answer_field_errors: list[str] = []
    gold_step_errors: list[str] = []
    dropped_history_errors: list[str] = []
    empty_agent_errors: list[str] = []
    algorithm_actor_errors: list[str] = []
    hand_parsing_errors: list[str] = []
    websurfer_errors: list[str] = []
    renderer_errors: list[str] = []
    websurfer_normalizations_needed = 0

    for role, expected in HAND_CRAFTED_ROLE_EXAMPLES.items():
        if parse_hand_crafted_role(role) != expected:
            hand_parsing_errors.append(
                f"Role example failed: {role!r} -> {parse_hand_crafted_role(role)!r}"
            )

    for trace in traces:
        source_file = trace["source_file"]
        raw = raw_by_source.get(source_file)
        if raw is None:
            continue

        if set(trace) & ANSWER_FIELD_NAMES:
            answer_field_errors.append(source_file)

        if not isinstance(trace["gold_step"], int):
            gold_step_errors.append(f"{source_file}: gold_step is not int")
        elif not 0 <= trace["gold_step"] < len(trace["steps"]):
            gold_step_errors.append(
                f"{source_file}: gold_step {trace['gold_step']} out of range"
            )

        raw_history = raw.get("history", [])
        if len(trace["steps"]) != len(raw_history):
            dropped_history_errors.append(
                f"{source_file}: {len(trace['steps'])} prepared steps vs "
                f"{len(raw_history)} raw history entries"
            )
        elif [step["step"] for step in trace["steps"]] != list(range(len(raw_history))):
            dropped_history_errors.append(f"{source_file}: step indices shifted")

        if not trace["agents"]:
            empty_agent_errors.append(source_file)

        locations = _raw_websurfer_locations(raw)
        websurfer_normalizations_needed += len(locations)
        values_to_check = [trace["gold_agent"], *trace["agents"]]
        for step in trace["steps"]:
            values_to_check.append(step["actor"])
            if step["target"] is not None:
                values_to_check.append(step["target"])
        if any(value == "Websurfer" for value in values_to_check):
            websurfer_errors.append(source_file)

        if trace["subset"] == "algorithm_generated":
            for index, raw_entry in enumerate(raw_history):
                expected_actor = normalize_agent_name(raw_entry.get("name"))
                if trace["steps"][index]["actor"] != expected_actor:
                    algorithm_actor_errors.append(
                        f"{source_file} step {index}: "
                        f"{trace['steps'][index]['actor']!r} != {expected_actor!r}"
                    )
                if trace["steps"][index]["target"] is not None:
                    algorithm_actor_errors.append(
                        f"{source_file} step {index}: algorithm target is not null"
                    )

        if trace["subset"] == "hand_crafted":
            for index, raw_entry in enumerate(raw_history):
                expected_actor, expected_target = parse_hand_crafted_role(
                    raw_entry.get("role")
                )
                prepared_step = trace["steps"][index]
                if prepared_step["actor"] != expected_actor:
                    hand_parsing_errors.append(
                        f"{source_file} step {index}: "
                        f"{prepared_step['actor']!r} != {expected_actor!r}"
                    )
                if prepared_step["target"] != expected_target:
                    hand_parsing_errors.append(
                        f"{source_file} step {index}: "
                        f"{prepared_step['target']!r} != {expected_target!r}"
                    )

        rendered = render_trace(trace)
        forbidden_render_fields = (
            "gold_agent",
            "gold_step",
            "gold_reason",
            "agent_context",
            "ground_truth",
            "groundtruth",
        )
        if any(field in rendered for field in forbidden_render_fields):
            renderer_errors.append(source_file)

    checks["every_gold_step_is_integer"] = not any(
        "not int" in error for error in gold_step_errors
    )
    checks["every_gold_step_points_to_existing_step"] = not gold_step_errors
    checks["no_raw_history_entries_are_dropped"] = not dropped_history_errors
    checks["websurfer_normalization_occurred_where_needed"] = not websurfer_errors
    checks["algorithm_generated_actor_extraction_uses_name"] = (
        not algorithm_actor_errors
    )
    checks["hand_crafted_actor_target_parsing_works"] = not hand_parsing_errors
    checks["every_prepared_trace_has_non_empty_agents"] = not empty_agent_errors
    checks["no_prepared_trace_contains_answer_fields"] = not answer_field_errors
    checks["renderer_excludes_gold_answer_and_context_fields"] = not renderer_errors

    for label, failures in (
        ("Answer fields leaked into prepared traces", answer_field_errors),
        ("Gold step validation failures", gold_step_errors),
        ("Dropped or shifted history entries", dropped_history_errors),
        ("Prepared traces with empty agents", empty_agent_errors),
        ("Algorithm actor extraction failures", algorithm_actor_errors),
        ("Hand-crafted parsing failures", hand_parsing_errors),
        ("Websurfer normalization failures", websurfer_errors),
        ("Renderer leaked excluded fields", renderer_errors),
    ):
        if failures:
            errors.append(f"{label}: {failures[:10]}")

    return {
        "valid": not errors,
        "checks": checks,
        "errors": errors,
        "counts": {
            "total_traces": len(traces),
            "traces_per_subset": dict(subset_counts),
            "total_source_files": len(expected_sources),
            "loaded_source_files": len(loaded_sources),
            "websurfer_normalizations_needed": websurfer_normalizations_needed,
        },
        "missing_files": missing_files,
        "unexpected_files": unexpected_files,
    }


def write_who_when_outputs(
    traces: list[PreparedTrace],
    processed_dir: str | Path = "data/processed",
    raw_root: str | Path = "Who_and_When",
    context_budget_tokens: int = DEFAULT_CONTEXT_BUDGET_TOKENS,
) -> tuple[dict[str, Any], ValidationReport]:
    summary = build_summary(traces, context_budget_tokens=context_budget_tokens)
    validation = validate_prepared_traces(traces, raw_root=raw_root)
    summary["validation"] = validation

    if validation["errors"]:
        raise ValueError("Prepared trace validation failed; refusing to write outputs.")

    processed_dir = Path(processed_dir)
    write_jsonl(processed_dir / PREPARED_FILENAME, traces)
    write_json(processed_dir / SUMMARY_FILENAME, summary)
    return summary, validation


def prepare_and_write(
    raw_root: str | Path = "Who_and_When",
    processed_dir: str | Path = "data/processed",
    context_budget_tokens: int = DEFAULT_CONTEXT_BUDGET_TOKENS,
) -> tuple[list[PreparedTrace], dict[str, Any], ValidationReport]:
    traces = prepare_who_when_traces(raw_root)
    summary, validation = write_who_when_outputs(
        traces,
        processed_dir=processed_dir,
        raw_root=raw_root,
        context_budget_tokens=context_budget_tokens,
    )
    return traces, summary, validation


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare the Who&When dataset.")
    parser.add_argument("--raw-root", default="Who_and_When")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument(
        "--context-budget-tokens",
        type=int,
        default=DEFAULT_CONTEXT_BUDGET_TOKENS,
    )
    args = parser.parse_args(argv)

    _, summary, validation = prepare_and_write(
        raw_root=args.raw_root,
        processed_dir=args.processed_dir,
        context_budget_tokens=args.context_budget_tokens,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if summary["traces_above_context_budget"]:
        print(
            "WARNING: some rendered traces exceed the configured approximate "
            "context budget."
        )
    return 0 if validation["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
