# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

`pydantic-jsonpatcher` is a set of Pydantic 2.x models for JSON Patch (RFC 6902) documents. Paths are `JsonPointer` values from `pydantic-jsonpointer` (the sibling repo kubex-py/pydantic-jsonpointer). The package builds, validates, parses, serializes and applies patches.

## Toolchain

Dev tooling is pinned through `mise.toml` (Python 3.11–3.15, `uv` latest, `pre-commit` 4). `UV_NO_MANAGED_PYTHON=true` makes `uv` use the mise-provided interpreters. Always run tools through `uv run`, so the locked environment from `uv.lock` is used.

- Sync deps: `uv sync`
- Type check (strict mypy with the `pydantic.mypy` plugin): `uv run mypy src tests`
- Lint and format: `uv run ruff check .` and `uv run ruff format --check .`
- Tests: `uv run pytest`; a single test: `uv run pytest tests/test_models.py::test_name`
- Docs: `mise run docs:serve`, `mise run docs:build` (strict)
- Build: `uv build`

The version lives in `src/pydantic_jsonpatcher/__version__.py` (`VERSION`), read by hatch. Bump it there, not in `pyproject.toml`.

## Architecture

- `models.py`: one model per operation (`JsonPatchAdd`, `JsonPatchRemove`, `JsonPatchReplace`, `JsonPatchMove`, `JsonPatchCopy`, `JsonPatchTest`). Each has a `Literal[Operation.X]` `op` with a default, so the op is implied when constructing in Python.
- `JsonPatchOperation` is the `Annotated[Union[...], Field(discriminator="op")]` union of the six. `JsonPatch` is a `RootModel[list[JsonPatchOperation]]` with builder methods (`add`, `remove`, `replace`, `move`, `copy`, `test`) that append and return `self`, and `serialize()`, which is `model_dump_json(by_alias=True)`.
- `from` is a Python keyword: `JsonPatchMove` and `JsonPatchCopy` declare `from_: JsonPointer = Field(alias="from")` and accept both names through `ConfigDict(populate_by_name=True)`. Don't switch to `validate_by_name`/`validate_by_alias`: they need pydantic>=2.11, and the floor is 2.0. Serializing without `by_alias=True` writes `from_`, which is not valid JSON Patch.
- `JsonPatchMove` rejects a `from` that is a proper prefix of `path` (RFC 6902 §4.4), comparing `JsonPointer.tokens`.
- `_apply.py` implements `JsonPatch.apply()` in the JSON form of a model: dump (`mode="json"`, `by_alias=True`), apply the operations to the JSON through pydantic-jsonpointer's `resolve`, `model_validate` the result. A failed patch needs no rollback, as the document is never touched. First `_check_round_trip` makes sure the model survives its JSON form (else `JsonPatchRoundTripError`, the only error raised before any operation). `_json` checks the same for each value of the patch that isn't plain JSON (`_lost_in_json`; a `ValueError`, so `JsonPatchError`). The result is validated from an untagged copy (`_plain`), so `Any` fields never hold tags. What the JSON can't tell is carried on it by tags (`_ModelJson`, `_RootJson`, dict/list subclasses) made from the instances: the concrete classes, for the frozen check in unions, and the unset fields, which `_restore` takes out of `model_fields_set` after validation. Each tag has `classes`, the class for the checks of each operation (`_classes_of`: a discriminator, string or callable through `Optional`, PEP 695 aliases and the root of a RootModel, decides on the JSON as it is; else the remembered class, from the instance or first inferred, which `_step` changes only when it has no field an operation writes; `_set_classes` then forgets the tags below), and `pinned`, the class the result must have (document models and the top-level model of each value of the patch, marked `value`; unpinned when an operation writes through it or `copy`/`move` carries it, and for document models when a model around it changes class). `_follow_discriminators` re-reads the discriminators along an operation's paths after it, so a class switch with no later operation into it still forgets the tags below. Plain objects and arrays of patch values get a tag without classes (`_as_value`). `_check_classes` (after validation, `JsonPatchValidationError` without a cause) compares only pinned tags, with the declared annotation passed down; below a model that validated to another class than its `classes`, only `value` tags. `_follow_discriminators` only re-reads discriminators (`_step(switch=False)`); a remembered class not declared at the location is inferred again (`_declares`); callable discriminators get untagged JSON (`_plain`), mapped through `Tag`s also under `Optional`. A member the class has no field for can be removed (the `remove` path, a `move`'s `from`), not added. `tests/test_apply_unions.py` is the matrix of node origins by union forms for this rule. Root annotations go through `_root_annotation`/`_field_annotation` (cached per field), which keep the discriminator. Tags are only made where an annotation can hold a model (`_may_hold_models`, cached; an answer that depends on a cut-off self-reference of an outer PEP 695 alias isn't cached). Before each operation `_check_writable` walks the path with the JSON and the types: it rejects changes under a frozen model or field (pydantic-jsonpointer's `is_step_frozen` rule), and members validation would drop. `models.py` imports it lazily, since it imports the operation models.
- `errors.py`: the base `JsonPatchApplyError` (with `applied`), under it `JsonPatchError` for an operation that can't be applied (wrapping the pointer error, `index` and `operation` required), its subclass `JsonPatchTestFailedError`, and `JsonPatchValidationError` wrapping the `pydantic.ValidationError` of the final `model_validate`, or raised without a cause by `_check_classes` when a pinned model would change its class. `JsonPatchRoundTripError`, for a model that doesn't survive its JSON form, is separate (a `ValueError`, raised before any operation, so it has no `applied`).
- `changes.py`: `AppliedOperation` and the `ABSENT` sentinel for `JsonPatch.apply_with_changes()` (#19). `apply_operations` records them only when given a `changes` list, so `apply()` has no overhead and its errors have `applied=None`. Values are untagged copies (`_plain`) of the JSON before validation: `new_value` is what the patch wrote, `ABSENT` means the patch left nothing there.
- `tests/json_patch_tests/` is the vendored json-patch-tests suite (Apache-2.0); don't edit it.
- `JsonPatch.copy` overrides pydantic's deprecated `BaseModel.copy` on purpose (hence the `type: ignore[override]`).
- `constants.py`: `HTTP_CONTENT_TYPE_HEADER = "application/json-patch+json"`, also `JsonPatch.content_type_header` (a `ClassVar`, not a field). Per kubex-py/.github#7 (D5) the library stays generic: `serialize()` takes no arguments, and kubex adapts its request builder to it.

## Public API

`src/pydantic_jsonpatcher/__init__.py` re-exports the names in `__all__`. kubex (kubex-py/kubex) will use this package instead of its own `kubex.core.json_patch` (the MIG epic), so treat the public names and their behaviour as an API: see PATCH-4 (#5) for the parity work.
