"""Errors raised by `JsonPatch.apply` and `JsonPatch.apply_with_changes`."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .changes import AppliedOperation
    from .models import JsonPatchOperation


class JsonPatchApplyError(Exception):
    """A patch could not be applied. The document passed in is unchanged.

    Attributes:
        message: What went wrong.
        applied: The operations that succeeded before the failure, in order. They
            were applied to a working copy only, which is discarded. Recorded only by
            `apply_with_changes`; `None` from `apply`, which doesn't record them.
    """

    def __init__(
        self, message: str, applied: list[AppliedOperation] | None = None
    ) -> None:
        super().__init__(message, applied)
        self.message = message
        self.applied = applied

    def __str__(self) -> str:
        return self.message


class JsonPatchError(JsonPatchApplyError):
    """An operation of the patch could not be applied: for example its path doesn't
    exist, it changes a location under a frozen model or field, or its value doesn't
    survive its JSON form (a model with a `SecretStr`, say).

    Attributes:
        index: The position of the operation in the patch.
        operation: The operation that failed.
        applied: The operations before it (indexes `0` to `index - 1`), or `None`
            from `apply`.
    """

    def __init__(
        self,
        message: str,
        index: int,
        operation: JsonPatchOperation,
        applied: list[AppliedOperation] | None = None,
    ) -> None:
        Exception.__init__(self, message, index, operation, applied)
        self.message = message
        self.index = index
        self.operation = operation
        self.applied = applied

    def __str__(self) -> str:
        op = self.operation
        return (
            f"operation {self.index} ({op.op.value} {str(op.path)!r}): {self.message}"
        )


class JsonPatchTestFailedError(JsonPatchError):
    """A `test` operation found a different value."""


class JsonPatchValidationError(JsonPatchApplyError, ValueError):
    """Every operation was applied, but the result isn't valid for the model.

    The `pydantic.ValidationError` is the `__cause__`. It is also raised without
    one when a model of the document or a model value of the patch, that no later
    operation changed, validates to another class than its own: another member of
    a union whose JSON fits more than one, or a same-shaped or base class. Not
    where the declared type can't be a model (`Any`, a `dict`): there its JSON is
    what is kept.
    `applied`, when recorded, holds every operation of the patch.
    """


class JsonPatchRoundTripError(ValueError):
    """A model doesn't survive its JSON form, so a patch can't be applied to it.

    `apply` changes the JSON a model dumps, and validates the result. If validating
    that JSON doesn't give the model back, the patch would change what it didn't
    touch: for example a field with only a serialization alias, a `SecretStr`, a field
    with `exclude=True`, or a model in a union whose JSON fits an earlier member.

    It is raised before any operation runs, so it carries no `applied`.
    """
