"""A summary must say exactly what its run JSON says.

The runner writes both files from the same object, but a committed summary can
drift through a hand edit or a partial re-run. Rendering the summary from the
JSON makes the two comparable, and these tests pin that comparison.
"""
import json
from pathlib import Path

from ai_eval_harness.summary import drift, render

RESULTS = Path(__file__).resolve().parent.parent / "results"

PAYLOAD = {
    "config": {
        "name": "smoke",
        "description": "A small run.",
        "models": [{"name": "closed-book"}, {"name": "bm25-rag"}],
    },
    "rows": 3,
    "deterministic_scores": {
        "closed-book": {"answer_key_hit_rate": 0.333, "failure_rate": 0.0},
        "bm25-rag": {"answer_key_hit_rate": 0.81, "retrieval_recall_at_k": 1.0,
                     "correct_citation_rate": 0.81, "failure_rate": 0.0},
    },
    "language_scores": {"bm25-rag / en": {"answer_key_hit_rate": 1.0, "failure_rate": 0.0}},
    "outputs": [{
        "row_id": "q1", "model": "bm25-rag", "question": "Q?", "answer": "A.",
        "ground_truth": "A.", "retrieved_doc_ids": ["doc-1", "doc-2"],
    }],
}


def test_a_summary_is_rendered_from_the_json_alone():
    text = render(PAYLOAD)
    assert "| closed-book | 33.3% | — | — | 0.0% |" in text
    assert "| bm25-rag | 81.0% | 100.0% | 81.0% | 0.0% |" in text
    assert "| bm25-rag / en | 100.0% | 0.0% |" in text
    assert "### q1 — bm25-rag" in text
    assert "**Retrieved:** doc-1, doc-2" in text


def test_a_hand_edited_percentage_is_reported():
    text = render(PAYLOAD).replace("| 81.0% |", "| 91.0% |", 1)
    problems = drift(PAYLOAD, text)
    assert problems, "a changed percentage must be caught"
    assert "91.0%" in problems[0]


def test_a_matching_summary_has_no_drift():
    assert drift(PAYLOAD, render(PAYLOAD)) == []


def test_missing_answer_is_labelled_not_blank():
    payload = json.loads(json.dumps(PAYLOAD))
    payload["outputs"][0]["answer"] = ""
    assert "**Answer:** (no answer)" in render(payload)


def test_every_committed_summary_matches_its_json():
    pairs = [(p, p.with_suffix(".md")) for p in sorted(RESULTS.glob("*.json"))]
    pairs = [(j, m) for j, m in pairs if m.exists()]
    for run_json, summary in pairs:
        payload = json.loads(run_json.read_text(encoding="utf-8"))
        assert drift(payload, summary.read_text(encoding="utf-8")) == [], summary.name
