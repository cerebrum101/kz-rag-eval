# Results

Each run writes two files here: `<name>.json` (every case, every answer, every
retrieved document id) and `<name>.md` (the summary a reader sees first).

The rule this directory follows: **a summary without its JSON is a claim, not a
result.** Anyone must be able to re-derive every percentage in a summary from the
JSON beside it, with `kz-rag-eval` and nothing else.

## Known gap

`qwen-rag-smoke-summary.md` (run of 27 October 2026) has no JSON beside it: the
per-case file from that run was not kept. Its numbers cannot be re-derived from
this repository, so they are recorded in `tests/test_results_artifacts.py` as an
explicit exception rather than silently trusted. A re-run of the same config
replaces it and the exception goes away.
