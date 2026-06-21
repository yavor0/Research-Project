from __future__ import annotations

from .schemas import PreparedTrace


def render_trace(trace: PreparedTrace) -> str:
    """Render a prepared trace for model input without evaluation-only fields."""
    sections: list[str] = []
    sections.append(f"Task:\n{trace['question']}")
    sections.append("Agents:\n" + "\n".join(trace["agents"]))

    rendered_steps: list[str] = []
    for step in trace["steps"]:
        target = step.get("target")
        header = (
            f"STEP {step['step']} | actor={step['actor']} | role={step['role']}"
        )
        if target is not None:
            header += f" | target={target}"
        rendered_steps.append(f"{header}\n{step['content']}")

    sections.append("Execution trace:\n" + "\n\n".join(rendered_steps))
    return "\n\n".join(sections)
