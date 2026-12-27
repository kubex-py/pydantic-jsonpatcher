# AGENTS.md

## Commands

Prefer `mise run <task>` where available, otherwise use `uv run`:

| Task | mise | Direct |
|------|------|--------|
| sync deps | `mise run sync` | `uv sync --frozen` |
| lint+format check | `mise run ruff` | `uv run ruff check . && uv run ruff format --check .` |
| typecheck (strict) | `mise run mypy` | `uv run mypy src tests` |
| test suite | `mise run pytest` | `uv run pytest` |
| full CI | `mise run ci` | — |
| single test | — | `uv run pytest tests/test_models.py::test_<name>` |
| docs | `mise run docs:serve` / `mise run docs:build` | `uv run --group docs mkdocs build --strict` |
| build | — | `uv build` |

## Version

Bump `VERSION` in `src/pydantic_jsonpatcher/__version__.py`, never in `pyproject.toml`.

## Invariants

- `from` is spelled `from_` in Python (`Field(alias="from")`). Serialize with `by_alias=True` (or `JsonPatch.serialize()`); without it the output has `from_`.
- `JsonPatchOperation` is discriminated by `op`. A new operation model needs a `Literal[Operation.X]` `op` with a default, an `Operation` member, and a place in the union.
- Builder methods on `JsonPatch` append to `root` and return `self`.

## Repository layout

- `src/pydantic_jsonpatcher/`: `models.py`, `_apply.py`, `errors.py`, `changes.py`, `constants.py`, `__init__.py`, `__version__.py`
- `tests/`: `test_models.py`, `test_apply.py`, `test_apply_json_form.py`, `test_apply_changes.py`, `test_apply_unions.py`, `test_conformance.py`, `test_free_threading.py`, and `json_patch_tests/` (vendored, don't edit)
- `docs/`: MkDocs source, deployed to https://pydantic-jsonpatcher.codemageddon.me/

Full architecture notes are in `CLAUDE.md`.
