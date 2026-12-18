# Evals

This directory contains development-only checks. They are not part of the
runtime package and are not required to start the MCP server.

## Deterministic contract checks

`test_deterministic.py` validates the representative fixtures under
`evals/fixtures/` (`profile.json`, `discovery.json`, `prepare.json`) against the
Pydantic output models and the runtime compact-JSON byte ceilings:

- profile: at most 650 UTF-8 bytes
- discovery: at most 650 UTF-8 bytes
- preparation: at most 1350 UTF-8 bytes

The same fixtures also assert `tiktoken` token counts with the `cl100k_base`
encoding: discovery under 250 tokens and preparation under 600 tokens.
`tiktoken` is a development dependency and is an approximation for OpenAI
tokenizers, not a guarantee for every host model. In a fresh development
environment the first `tiktoken` call may need network access to download the
`cl100k_base` encoding data once; the runtime server does not use `tiktoken` or
download tokenizer data.

Run the deterministic evals with the unit tests:

```bash
uv run pytest tests evals/test_deterministic.py -v
```

## Trajectory and judge evals

`test_trajectory.py` and `judge.py` are placeholders for real-host trajectory
and LLM-as-a-judge evaluations. They are not collected or run as part of the
default offline suite, and they require a pinned host/model configuration.
They must never receive real credentials or execute candidate repository code
on a developer machine.
