from __future__ import annotations

import statistics
from collections import defaultdict
from typing import Any, Iterable


def traces_by_id(traces: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {trace["trace_id"]: trace for trace in traces}


def dataset_summary_by_subset(
    traces: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for trace in traces:
        groups[trace["subset"]].append(len(trace["steps"]))

    rows: list[dict[str, Any]] = []
    for subset, step_counts in sorted(groups.items()):
        rows.append(
            {
                "subset": subset,
                "n_traces": len(step_counts),
                "mean_steps": statistics.fmean(step_counts),
                "median_steps": statistics.median(step_counts),
                "max_steps": max(step_counts),
            }
        )
    return rows


def join_scope_and_localization_rows(
    scope_rows: Iterable[dict[str, Any]],
    localization_rows: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    scope_by_id = {row.get("trace_id"): row for row in scope_rows}
    joined_rows: list[dict[str, Any]] = []
    for localization_row in localization_rows:
        joined_row = dict(localization_row)
        scope_row = scope_by_id.get(localization_row.get("trace_id"))
        if scope_row is not None:
            for key, value in scope_row.items():
                if key != "trace_id":
                    joined_row[f"scope_{key}"] = value
        joined_rows.append(joined_row)
    return joined_rows


def scope_metrics(
    trace: dict[str, Any],
    scope_row: dict[str, Any],
) -> dict[str, Any]:
    selected_steps = scope_row.get("selected_steps") or []
    return {
        "trace_id": trace["trace_id"],
        "subset": trace["subset"],
        "method": scope_row["method"],
        "hit_at_k": 1 if trace["gold_step"] in selected_steps else 0,
        "selected_step_count": len(selected_steps),
        "scope_tokens": int(scope_row.get("scope_tokens", 0)),
    }


def localization_metrics(
    trace: dict[str, Any],
    localization_row: dict[str, Any],
) -> dict[str, Any]:
    success = localization_row.get("status") == "success"
    agent_correct = (
        1
        if success and localization_row.get("predicted_agent") == trace["gold_agent"]
        else 0
    )
    step_correct = (
        1
        if success and localization_row.get("predicted_step") == trace["gold_step"]
        else 0
    )
    return {
        "trace_id": trace["trace_id"],
        "subset": trace["subset"],
        "method": localization_row["method"],
        "agent_correct": agent_correct,
        "step_correct": step_correct,
        "joint_correct": 1 if agent_correct and step_correct else 0,
        "localization_tokens": int(localization_row.get("localization_tokens", 0)),
    }


def evaluate_scopes(
    traces: Iterable[dict[str, Any]],
    scope_rows: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_id = traces_by_id(traces)
    rows: list[dict[str, Any]] = []
    for row in scope_rows:
        trace = by_id.get(row["trace_id"])
        if trace is not None:
            rows.append(scope_metrics(trace, row))
    return rows


def evaluate_localizations(
    traces: Iterable[dict[str, Any]],
    localization_rows: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_id = traces_by_id(traces)
    rows: list[dict[str, Any]] = []
    for row in localization_rows:
        trace = by_id.get(row["trace_id"])
        if trace is not None:
            rows.append(localization_metrics(trace, row))
    return rows


def evaluate_localizations_with_total_tokens(
    traces: Iterable[dict[str, Any]],
    localization_rows: Iterable[dict[str, Any]],
    scope_rows: Iterable[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    localization_row_list = list(localization_rows)
    metrics = evaluate_localizations(traces, localization_row_list)
    joined_rows = (
        join_scope_and_localization_rows(scope_rows, localization_row_list)
        if scope_rows is not None
        else localization_row_list
    )
    scope_tokens_by_id = {
        row["trace_id"]: int(row.get("scope_scope_tokens", 0))
        for row in joined_rows
        if "trace_id" in row
    }
    for row in metrics:
        row["total_tokens"] = row["localization_tokens"] + scope_tokens_by_id.get(
            row["trace_id"],
            0,
        )
    return metrics


def aggregate_mean_metrics(
    metric_rows: Iterable[dict[str, Any]],
    group_by: tuple[str, ...] = ("method", "subset"),
) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in metric_rows:
        groups[tuple(row.get(key) for key in group_by)].append(row)

    aggregated: list[dict[str, Any]] = []
    for key_values, rows in sorted(groups.items(), key=lambda item: item[0]):
        output = {key: value for key, value in zip(group_by, key_values)}
        output["n"] = len(rows)
        numeric_keys = sorted(
            {
                key
                for row in rows
                for key, value in row.items()
                if key not in {"trace_id", *group_by}
                and isinstance(value, (int, float))
                and not isinstance(value, bool)
            }
        )
        for key in numeric_keys:
            values = [
                float(row[key])
                for row in rows
                if isinstance(row.get(key), (int, float))
            ]
            if values:
                output[f"mean_{key}"] = statistics.fmean(values)
        aggregated.append(output)

    return aggregated
