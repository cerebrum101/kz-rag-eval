"""Every results summary must be re-derivable from the JSON beside it.

A summary is the part people quote; the JSON is the part that proves it. A run
that keeps only the summary leaves a number nobody can check, so the rule is
enforced here instead of remembered.
"""
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "results"

# Runs that predate the rule. Each entry needs a reason and must be removed once
# the run is re-executed with its JSON kept.
KNOWN_MISSING_JSON = {
    "qwen-rag-smoke-summary.md": "run of 27 October 2026; per-case JSON was not kept",
}


def test_every_summary_has_a_json_beside_it():
    summaries = sorted(RESULTS.glob("*.md"))
    summaries = [p for p in summaries if p.name != "README.md"]
    missing = [
        p.name for p in summaries
        if not (RESULTS / (p.stem + ".json")).exists()
        and p.name not in KNOWN_MISSING_JSON
    ]
    assert not missing, (
        "summaries without a run JSON beside them: " + ", ".join(missing)
        + ". Commit the run JSON, or add the file to KNOWN_MISSING_JSON with a reason."
    )


def test_the_exception_list_has_no_stale_entries():
    for name in KNOWN_MISSING_JSON:
        assert (RESULTS / name).exists(), f"{name} is listed as an exception but no longer exists"
        assert not (RESULTS / (Path(name).stem + ".json")).exists(), (
            f"{name} now has its JSON; remove it from KNOWN_MISSING_JSON"
        )
