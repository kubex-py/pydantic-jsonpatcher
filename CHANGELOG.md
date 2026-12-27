# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `JsonPatch.apply()` applies a patch to a JSON document or a Pydantic model and returns a
  patched copy. It is all-or-nothing: the document passed in is never changed. A model is
  patched in its JSON form and the result validated as its class; `model_fields_set` is kept,
  and frozen fields and models can't be changed. A failing operation raises `JsonPatchError`,
  or its subclass `JsonPatchTestFailedError` when a `test` finds a different value; a
  result that isn't valid for the model raises `JsonPatchValidationError` (the
  `pydantic.ValidationError` is its `__cause__`; without a cause when a model would
  change its class). Both derive from `JsonPatchApplyError`. A
  model that doesn't survive its JSON form (or a JSON document holding a value that
  doesn't) raises `JsonPatchRoundTripError` before any operation runs; a value of the
  patch that doesn't fails its operation with `JsonPatchError`.
- `JsonPatch.apply_with_changes()` also returns an `AppliedOperation` for each operation, with
  the JSON values at its path before and after it (`ABSENT` where there is none). The errors
  of a patch that fails carry the operations applied before the failure in `applied`.
- Python 3.15, and free-threaded 3.14 and 3.15, are supported and tested. CI also tests
  pydantic 2.0, the declared minimum, and the latest pydantic 2.

### Changed

- `str()` and f-strings of an `Operation` give its value (`add`) on every Python version.
- Requires pydantic-jsonpointer 0.1.0b2 or later (its frozen helpers and `walk`).

### Removed

- Python 3.10 support. The oldest supported version is now 3.11.

## [0.1.0b1] - 2026-11-29

First release.

### Added

- Pydantic models for the six RFC 6902 operations: `JsonPatchAdd`, `JsonPatchRemove`,
  `JsonPatchReplace`, `JsonPatchMove`, `JsonPatchCopy` and `JsonPatchTest`. `path` and `from`
  are `JsonPointer`s from pydantic-jsonpointer, validated per RFC 6901. `op` defaults to the
  model's operation, an `Operation` enum member.
- `JsonPatchOperation`, the union of the six models, discriminated by `op`.
- `JsonPatch`, a `RootModel` list of operations, with chaining builder methods (`add`,
  `remove`, `replace`, `move`, `copy`, `test`) and `serialize()`, which writes the JSON
  document with `from` spelled `from`.
- `from` is a Python keyword, so the models call it `from_`. They accept `from_=` in Python
  and `from` in data (`populate_by_name`, which works from pydantic 2.0).
- `JsonPatchMove` rejects a `from` that is a proper prefix of `path` (RFC 6902, section 4.4).
- The media type `application/json-patch+json`, as `JsonPatch.content_type_header` and the
  constant `HTTP_CONTENT_TYPE_HEADER`.
