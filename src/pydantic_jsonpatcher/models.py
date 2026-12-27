"""Pydantic models for JSON Patch (RFC 6902) documents and their operations."""

from __future__ import annotations

from enum import Enum
from typing import Annotated, Any, ClassVar, Literal, TypeVar, Union, overload

from pydantic import BaseModel, ConfigDict, Field, RootModel, model_validator
from pydantic_jsonpointer import JsonPointer

from .changes import AppliedOperation
from .constants import HTTP_CONTENT_TYPE_HEADER

_ModelT = TypeVar("_ModelT", bound=BaseModel)


class Operation(str, Enum):
    """The six JSON Patch operation names, the values of the `op` member."""

    ADD = "add"
    REMOVE = "remove"
    REPLACE = "replace"
    MOVE = "move"
    COPY = "copy"
    TEST = "test"

    def __str__(self) -> str:
        # Without this, str(op) and f"{op}" give `Operation.ADD`.
        return self.value


class JsonPatchAdd(BaseModel):
    """`add`: add `value` at `path`, or insert it into an array."""

    op: Literal[Operation.ADD] = Operation.ADD
    path: JsonPointer
    value: Any


class JsonPatchRemove(BaseModel):
    """`remove`: remove the value at `path`."""

    op: Literal[Operation.REMOVE] = Operation.REMOVE
    path: JsonPointer


class JsonPatchReplace(BaseModel):
    """`replace`: replace the value at `path` with `value`."""

    op: Literal[Operation.REPLACE] = Operation.REPLACE
    path: JsonPointer
    value: Any


class JsonPatchMove(BaseModel):
    """`move`: move the value at `from` to `path`.

    The `from` member is the `from_` field (`from` is a Python keyword). Validation
    fails when `from` is a proper prefix of `path`, since a value can't be moved into
    one of its own children (RFC 6902, section 4.4).
    """

    model_config = ConfigDict(populate_by_name=True)
    op: Literal[Operation.MOVE] = Operation.MOVE
    path: JsonPointer
    from_: JsonPointer = Field(alias="from")

    @model_validator(mode="after")
    def _check_from_not_prefix_of_path(self) -> JsonPatchMove:
        from_tokens = self.from_.tokens
        path_tokens = self.path.tokens
        if (
            len(from_tokens) < len(path_tokens)
            and path_tokens[: len(from_tokens)] == from_tokens
        ):
            msg = f"'from' ({self.from_}) must not be a proper prefix of 'path' ({self.path})"
            raise ValueError(msg)
        return self


class JsonPatchCopy(BaseModel):
    """`copy`: copy the value at `from` to `path`.

    The `from` member is the `from_` field (`from` is a Python keyword).
    """

    # populate_by_name, not validate_by_name/validate_by_alias (pydantic>=2.11), keeps
    # the pydantic>=2.0 floor: both accept `from_=` in Python and `from` in data.
    model_config = ConfigDict(populate_by_name=True)
    op: Literal[Operation.COPY] = Operation.COPY
    path: JsonPointer
    from_: JsonPointer = Field(alias="from")


class JsonPatchTest(BaseModel):
    """`test`: check that the value at `path` equals `value`."""

    op: Literal[Operation.TEST] = Operation.TEST
    path: JsonPointer
    value: Any


JsonPatchOperation = Annotated[
    Union[
        JsonPatchAdd,
        JsonPatchRemove,
        JsonPatchReplace,
        JsonPatchMove,
        JsonPatchCopy,
        JsonPatchTest,
    ],
    Field(discriminator="op"),
]


class JsonPatch(RootModel[list[JsonPatchOperation]]):
    """RFC 6902 JSON Patch document.

    Can be constructed directly or built incrementally via chaining::

        patch = JsonPatch().add("/a", 1).remove("/b").replace("/c", "new")
    """

    content_type_header: ClassVar[str] = HTTP_CONTENT_TYPE_HEADER
    """The media type of a serialized patch, `application/json-patch+json`."""

    root: list[JsonPatchOperation] = []

    def add(self, path: str, value: Any) -> JsonPatch:
        """Append an `add` operation and return this patch."""
        self.root.append(JsonPatchAdd(path=path, value=value))
        return self

    def remove(self, path: str) -> JsonPatch:
        """Append a `remove` operation and return this patch."""
        self.root.append(JsonPatchRemove(path=path))
        return self

    def replace(self, path: str, value: Any) -> JsonPatch:
        """Append a `replace` operation and return this patch."""
        self.root.append(JsonPatchReplace(path=path, value=value))

        return self

    def move(self, path: str, *, from_: str) -> JsonPatch:
        """Append a `move` operation and return this patch."""
        self.root.append(
            JsonPatchMove(path=path, from_=from_)  # ty: ignore[missing-argument, unknown-argument]
        )
        return self

    def copy(  # type: ignore[override]  # ty: ignore[invalid-method-override]
        self, path: str, *, from_: str
    ) -> JsonPatch:
        """Append a `copy` operation and return this patch.

        This overrides `BaseModel.copy`, which pydantic deprecates in favour of
        `model_copy`.
        """
        self.root.append(
            JsonPatchCopy(path=path, from_=from_)  # ty: ignore[missing-argument, unknown-argument]
        )
        return self

    def test(self, path: str, value: Any) -> JsonPatch:
        """Append a `test` operation and return this patch."""
        self.root.append(JsonPatchTest(path=path, value=value))
        return self

    @overload
    def apply(self, document: _ModelT) -> _ModelT: ...

    @overload
    def apply(self, document: Any) -> Any: ...

    def apply(self, document: Any) -> Any:
        """Return a copy of `document` with the operations applied, in order.

        `document` itself is never changed. If an operation fails, including a `test`,
        no later operation runs and the error is raised.

        Args:
            document: A JSON document (dicts, lists and scalars), or a Pydantic model.
                A model is patched in its JSON form, the JSON its serializer
                produces in JSON mode by alias (what `model_dump(mode="json",
                by_alias=True)` gives, unless the class overrides `model_dump`), so
                its fields are addressed by their serialization alias. JSON objects
                given as values use the validation aliases. A value that isn't plain
                JSON (a model, a `SecretStr`) has to survive its JSON form too.

        Returns:
            The patched copy. For a model, the patched JSON validated as its class,
            with the `model_fields_set` of the document plus the fields the patch
            changed. For other documents JSON, and an operation on the path `""` can
            change the type.

        Raises:
            JsonPatchError: An operation can't be applied, for example because its
                path doesn't exist, or it changes a location under a frozen model or
                field, or adds a member the model would drop, or its value doesn't
                survive its JSON form.
                `JsonPatchTestFailedError` when a `test` finds a different value.
            JsonPatchValidationError: The result isn't valid for the model. The
                `pydantic.ValidationError` is its `__cause__`. Also, without a
                cause, when a model of the document or a model value of the patch
                that no later operation changed validates to another class.
            JsonPatchRoundTripError: Validating the JSON form of the model doesn't
                give it back, so the patch would change what it didn't touch. Also
                for a document that isn't a model but holds a value without a JSON
                form, or one that doesn't survive it (a `SecretStr`). It is raised
                before any operation runs.

        The `applied` of `JsonPatchError` and `JsonPatchValidationError` is `None`:
        `apply` doesn't record the operations. `apply_with_changes` does.
        """
        from ._apply import apply_operations  # imports this module

        return apply_operations(self.root, document)

    @overload
    def apply_with_changes(
        self, document: _ModelT
    ) -> tuple[_ModelT, list[AppliedOperation]]: ...

    @overload
    def apply_with_changes(
        self, document: Any
    ) -> tuple[Any, list[AppliedOperation]]: ...

    def apply_with_changes(self, document: Any) -> tuple[Any, list[AppliedOperation]]:
        """Like `apply`, and also return what each operation changed.

        Returns:
            The patched copy, as `apply` returns it, and an `AppliedOperation` for
            each operation, in order, with the values at its `path` before and after
            it, in JSON form.

        Raises:
            JsonPatchError: As `apply`. Its `applied` holds the operations before the
                one that failed. They were applied to a working copy only; the
                document passed in is unchanged.
            JsonPatchValidationError: As `apply`. Its `applied` holds every
                operation.
            JsonPatchRoundTripError: As `apply`, before any operation runs.
        """
        from ._apply import apply_operations  # imports this module

        changes: list[AppliedOperation] = []
        return apply_operations(self.root, document, changes), changes

    def serialize(self) -> str:
        """Return the patch as a JSON string, with `from` members spelled `from`."""
        return self.model_dump_json(by_alias=True)
