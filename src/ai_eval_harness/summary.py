"""Render a run's summary from the run JSON, so a summary can always be re-derived.

A summary is the part people quote; the JSON is the part that proves it. The
runner writes both from the same object, but a committed summary can still drift
from its JSON through a hand edit, a rebase or a partial re-run. Rendering the
summary from the JSON alone makes the two comparable, which is what
`ai-eval check-results` does and what the tests pin.
"""
from __future__ import annotations

from typing import Any


def percent(value: float | None) -> str:
    return f"{value:.1%}" if value is not None else "—"


def render(payload: dict[str, Any]) -> str:
    """The markdown summary a run JSON implies, byte for byte."""
    config = payload.get("config") or {}
    models = config.get("models") or []
    deterministic = payload.get("deterministic_scores") or {}
    language = payload.get("language_scores") or {}
    lines = [
        f"# {config.get('name', '')}",
        "",
        config.get("description") or "",
        "",
        f"Questions: {payload.get('rows', 0)}",
        "",
        "## Aggregate results",
        "",
        "| Model | Answer-key hit | Retrieval recall@k | Correct citation | Failures |",
        "|---|---:|---:|---:|---:|",
    ]
    for model in models:
        name = model.get("name", "")
        scores = deterministic.get(name, {})
        lines.append(
            "| {name} | {answer} | {retrieval} | {citation} | {failures} |".format(
                name=name,
                answer=percent(scores.get("answer_key_hit_rate")),
                retrieval=percent(scores.get("retrieval_recall_at_k")),
                citation=percent(scores.get("correct_citation_rate")),
                failures=percent(scores.get("failure_rate")),
            )
        )
    lines.extend([
        "",
        "## Answer-key hit rate by language",
        "",
        "| Model / language | Answer-key hit | Failures |",
        "|---|---:|---:|",
    ])
    for group_name, scores in language.items():
        lines.append(
            f"| {group_name} | {percent(scores.get('answer_key_hit_rate'))} | "
            f"{percent(scores.get('failure_rate'))} |"
        )
    lines.extend(["", "## Per-question outputs", ""])
    for output in payload.get("outputs") or []:
        lines.extend([
            f"### {output.get('row_id') or 'row'} — {output.get('model', '')}",
            "",
            f"**Question:** {output.get('question', '')}",
            "",
            f"**Answer:** {output.get('answer') or '(no answer)'}",
            "",
            f"**Expected:** {output.get('ground_truth', '')}",
            "",
            f"**Retrieved:** {', '.join(output.get('retrieved_doc_ids') or []) or 'none'}",
            "",
        ])
    return "\n".join(lines)


def drift(payload: dict[str, Any], summary: str) -> list[str]:
    """Where a committed summary departs from what its JSON implies."""
    expected = render(payload)
    if expected == summary:
        return []
    expected_lines, got_lines = expected.splitlines(), summary.splitlines()
    out = []
    for index in range(max(len(expected_lines), len(got_lines))):
        want = expected_lines[index] if index < len(expected_lines) else "<missing line>"
        got = got_lines[index] if index < len(got_lines) else "<missing line>"
        if want != got:
            out.append(f"line {index + 1}: summary has {got!r}, the JSON implies {want!r}")
    return out[:10]
