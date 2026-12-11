"""Applies the operations of a patch to the JSON form of a document.

A model is dumped to JSON (by serialization alias), the operations change that JSON,
and the result is validated as the model's class. What the JSON alone can't tell is
carried on it, in tags (`_ModelJson`) made from the model instances:

- the class of each model, for the checks of each operation (`_classes_of`): a
  discriminator decides it, else the class it is remembered as, which changes only
  when it has no field an operation writes;
- the class the result must have (`pinned`): that of the models of the document and
  of the model values of the patch, until an operation changes them;
- the fields that weren't set, so that `model_fields_set` of the result is that of
  the document plus what the patch changed, not every field.
"""

from __future__ import annotations

import copy
import datetime
import decimal
import math
import pathlib
import types
import typing
import uuid
from collections.abc import Sequence
from enum import Enum
from typing import Annotated, Any, Literal, assert_never

from pydantic import (
    BaseModel,
    Field,
    PydanticSchemaGenerationError,
    RootModel,
    TypeAdapter,
    ValidationError,
)
from pydantic_core import to_jsonable_python
from pydantic_jsonpointer import (
    BySerializationAlias,
    ByValidationAlias,
    ImmutableTargetError,
    JsonPointer,
    PointerError,
    resolve,
)

from .changes import ABSENT, AppliedOperation
from .errors import (
    JsonPatchError,
    JsonPatchRoundTripError,
    JsonPatchTestFailedError,
    JsonPatchValidationError,
)
from .models import (
    JsonPatchAdd,
    JsonPatchCopy,
    JsonPatchMove,
    JsonPatchOperation,
    JsonPatchRemove,
    JsonPatchReplace,
    JsonPatchTest,
)

_ALIASES = BySerializationAlias()


def apply_operations(
    operations: Sequence[JsonPatchOperation],
    document: Any,
    changes: list[AppliedOperation] | None = None,
) -> Any:
    """Return a patched copy of `document`.

    With `changes`, append an `AppliedOperation` to it for each operation applied.
    Errors carry it as `applied`.
    """
    model_type = type(document) if isinstance(document, BaseModel) else None
    if model_type is None:
        doc = to_jsonable_python(document, by_alias=True)
    else:
        try:
            dumped = _dump(document)
        except Exception as exc:  # a serializer that fails, or a value without one
            msg = f"{type(document).__name__} can't be dumped to JSON: {exc}"
            raise JsonPatchRoundTripError(msg) from exc
        try:
            validated = model_type.model_validate(dumped)
        except ValidationError as exc:
            msg = f"{type(document).__name__} doesn't survive its JSON form: {exc}"
            raise JsonPatchRoundTripError(msg) from exc
        _check_round_trip(document, validated)
        doc = _tag(document, dumped, model_type)
    for index, operation in enumerate(operations):
        try:
            if model_type is not None:
                _check_writable(doc, model_type, operation)
                _mark_set(doc, operation)
            if changes is None:
                doc = _apply(doc, operation)
            else:
                old_value = _old_value(doc, operation)
                doc = _apply(doc, operation)
                new_value = _new_value(doc, operation)
                changes.append(AppliedOperation(index, operation, old_value, new_value))
            if model_type is not None:
                _follow_discriminators(doc, model_type, operation)
        except _TestFailedError as exc:
            raise JsonPatchTestFailedError(
                str(exc), index, operation, changes
            ) from None
        except (PointerError, ValueError) as exc:
            raise JsonPatchError(str(exc), index, operation, changes) from exc
    if model_type is None:
        return _plain(doc)
    try:
        # Untagged: an `Any` field would keep the tag objects.
        result = model_type.model_validate(_plain(doc))
    except ValidationError as exc:
        msg = f"the patched document isn't a valid {model_type.__name__}: {exc}"
        raise JsonPatchValidationError(msg, changes) from exc
    _restore(result, doc, model_type, changes)
    return result


class _TestFailedError(Exception):
    """Internal: the value of a `test` operation differs."""


# --- The operations, on JSON -----------------------------------------------------


def _apply(doc: Any, op: JsonPatchOperation) -> Any:
    match op:
        case JsonPatchAdd(path=path, value=value):
            return _add(doc, path, _json(value))
        case JsonPatchRemove(path=path):
            if not path.tokens:
                msg = "cannot remove the whole document"
                raise ValueError(msg)
            resolve(doc, path).remove()
            return doc
        case JsonPatchReplace(path=path, value=value):
            if not path.tokens:
                return _json(value)
            resolve(doc, path).set(_json(value))
            return doc
        case JsonPatchMove(from_=from_, path=path):
            value = resolve(doc, from_).get()
            if from_.tokens == path.tokens:
                return doc  # no effect (RFC 6902, section 4.4), but it must exist
            resolve(doc, from_).remove()
            return _add(doc, path, _forget_classes(value))
        case JsonPatchCopy(from_=from_, path=path):
            value = copy.deepcopy(resolve(doc, from_).get())
            return _add(doc, path, _forget_classes(value))
        case JsonPatchTest(path=path, value=value):
            if not _json_equal(resolve(doc, path).get(), _json(value)):
                msg = "the value differs"
                raise _TestFailedError(msg)
            return doc
        case _:
            assert_never(op)


def _add(doc: Any, path: JsonPointer, value: Any) -> Any:
    if not path.tokens:
        return value
    resolve(doc, path).add(value)
    return doc


def _json(value: Any) -> Any:
    """Return the JSON form of a value of the patch. Models in it are tagged.

    Like the document, the value has to survive its JSON form: a model with a
    `SecretStr`, say, would otherwise be written with the mask instead of the secret.
    """
    at = _lost_in_json(value, "")
    if at is not None:
        where = f" at {at!r} in it" if at else ""
        msg = f"the value doesn't survive its JSON form: the value{where} changes"
        raise ValueError(msg)
    result = _as_value(_tag(value, to_jsonable_python(value, by_alias=True), Any))
    if isinstance(result, (_ModelJson, _RootJson)) and result.pinned:
        result.value = True  # the model given: it stays pinned in one that changes
    return result


def _as_value(node: Any) -> Any:
    """Give the objects and arrays of a value of the patch that weren't models a tag
    without classes, so the class they are first used as is remembered, as for JSON
    that `copy` or `move` carry."""
    if isinstance(node, (_ModelJson, _RootJson)):
        pass
    elif isinstance(node, dict):
        node = _ModelJson(node)
        node.classes, node.pinned, node.unset, node.value = (), (), set(), False
    elif isinstance(node, list):
        node = _RootJson(node)
        node.classes, node.pinned, node.value = (), (), False
    if isinstance(node, dict):
        for key, item in node.items():
            node[key] = _as_value(item)
    elif isinstance(node, list):
        for i, item in enumerate(node):
            node[i] = _as_value(item)
    return node


def _lost_in_json(
    value: Any, at: str, around: frozenset[int] = frozenset()
) -> str | None:
    """Return the pointer of the first part of `value` that validating its JSON
    form doesn't give back, or `None`. Plain JSON is walked, anything else (a model,
    a `SecretStr`, a `datetime`) is validated as its own type. A container in itself
    has no JSON form."""
    if value is None or (isinstance(value, (str, int)) and not isinstance(value, Enum)):
        return None  # subclasses too: their JSON is what they are
    if type(value) is float and math.isfinite(value):
        return None
    if isinstance(value, (dict, list, tuple, set, frozenset)):
        if id(value) in around:
            msg = f"the value contains itself at {at!r}"
            raise ValueError(msg)
        around |= {id(value)}
    if isinstance(value, dict):
        for key, item in value.items():
            token = JsonPointer.from_tokens(str(key))
            found = _lost_in_json(item, f"{at}{token}", around)
            if found is not None:
                return found
        return None
    if isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            found = _lost_in_json(item, f"{at}/{i}", around)
            if found is not None:
                return found
        return None
    if isinstance(value, (set, frozenset)):
        for item in value:
            found = _lost_in_json(item, at, around)
            if found is not None:
                return found
        return None
    try:
        dumped = to_jsonable_python(value, by_alias=True)
        if isinstance(value, BaseModel):
            validated: Any = type(value).model_validate(dumped)
        else:
            validated = _value_adapter(type(value)).validate_python(dumped)
    except Exception:  # no JSON form, or one that isn't valid for its type
        return at
    if isinstance(value, BaseModel):
        return None if validated == value else _difference(value, validated, at)
    try:  # by value: a subclass (of `datetime`, say) validates to its base
        return None if bool(validated == value) else at
    except Exception:
        return at


def _json_equal(a: Any, b: Any) -> bool:
    """Equality of JSON values (RFC 6902, section 4.6): `true` is not equal to `1`."""
    match a, b:
        case (bool(), _) | (_, bool()):
            return a is b
        case dict(), dict():
            return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
        case list(), list():
            return len(a) == len(b) and all(map(_json_equal, a, b))
        case _:
            return bool(a == b)


# --- Changes ----------------------------------------------------------------------


def _old_value(doc: Any, op: JsonPatchOperation) -> Any:
    """The value at the path of `op` before it, as `AppliedOperation` reports it."""
    tokens = op.path.tokens
    if isinstance(op, (JsonPatchRemove, JsonPatchReplace, JsonPatchTest)) or (
        isinstance(op, JsonPatchMove) and op.from_.tokens == tokens
    ):
        return _plain(_at(doc, tokens))  # `_MISSING` if the operation fails
    if not tokens:
        return _plain(doc)
    parent = _at(doc, tokens[:-1])
    if isinstance(parent, dict):
        return _plain(parent.get(tokens[-1], ABSENT))
    return ABSENT  # inserted into an array, or the operation fails


def _new_value(doc: Any, op: JsonPatchOperation) -> Any:
    """The value at the path of `op`, which succeeded, after it."""
    if isinstance(op, JsonPatchRemove):
        return ABSENT
    tokens = op.path.tokens
    if not tokens:
        return _plain(doc)
    parent = _at(doc, tokens[:-1])
    if isinstance(parent, list) and tokens[-1] == "-":
        return _plain(parent[-1])
    return _plain(_child(parent, tokens[-1]))


def _at(doc: Any, tokens: tuple[str, ...]) -> Any:
    node = doc
    for token in tokens:
        node = _child(node, token)
        if node is _MISSING:
            break
    return node


def _plain(value: Any) -> Any:
    """A copy of JSON, without the tags."""
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_plain(item) for item in value]
    return value


def _dump(model: BaseModel) -> Any:
    # Not model_dump(), which a class can override.
    serializer = type(model).__pydantic_serializer__
    return serializer.to_python(model, mode="json", by_alias=True)


# --- Tags -------------------------------------------------------------------------


class _ModelJson(dict[str, Any]):
    """An object of the JSON, with what the JSON can't tell: the JSON form of a
    model (of the document or of a value of the patch), or an object of a value of
    the patch, which can become one."""

    __slots__ = ("classes", "pinned", "unset", "value")

    classes: tuple[type[BaseModel], ...]
    """The class it is for the checks of an operation, and that of the RootModels
    around it, outermost first (`_classes_of`). Empty until an operation first needs
    it for JSON that isn't from a model instance: that `copy` or `move` carried, a
    value of the patch added, or that is in a model whose class changed."""
    pinned: tuple[type[BaseModel], ...]
    """The classes the result must have there, or none: those of a model of the
    document or a model value of the patch, until an operation writes through it or
    carries it, or (for one of the document) a model around it changes class."""
    unset: set[str]
    """The members of the fields that weren't set, and the patch hasn't changed."""
    value: bool
    """Whether it is a model given as a value of the patch (the value itself, not a
    model in it, which is as one of the document)."""


class _RootJson(list[Any]):
    """An array of the JSON with what it can't tell: the JSON form of a RootModel
    of a list, or an array of a value of the patch. As `_ModelJson`."""

    __slots__ = ("classes", "pinned", "value")

    classes: tuple[type[BaseModel], ...]
    pinned: tuple[type[BaseModel], ...]
    value: bool


def _tag(value: Any, dumped: Any, annotation: Any) -> Any:
    """Return `dumped`, the JSON form of `value`, with the models in it tagged.

    Only what can hold a model is walked. Where the JSON has another shape than the
    value (a custom serializer), nothing below is tagged.
    """
    if not _may_hold_models(annotation):
        return dumped
    classes: list[type[BaseModel]] = []
    while isinstance(value, RootModel):
        classes.append(type(value))
        annotation = _root_annotation(type(value))
        value = value.root
    result: Any = dumped
    unset: set[str] = set()
    if isinstance(value, BaseModel):
        classes.append(type(value))
        if isinstance(dumped, dict):
            result, unset = _tag_model(value, dumped)
    elif isinstance(value, dict) and isinstance(dumped, dict):
        item_type = _item_annotation(annotation, "")
        by_key = _by_json_key(value)
        result = {k: _tag(by_key.get(k), v, item_type) for k, v in dumped.items()}
    elif isinstance(value, (list, tuple)) and isinstance(dumped, list):
        if len(value) == len(dumped):
            item_type = _item_annotation(annotation, "0")
            if _is_fixed_tuple(annotation):
                result = [
                    _tag(item, json_item, _item_annotation(annotation, str(i)))
                    for i, (item, json_item) in enumerate(zip(value, dumped))
                ]
            elif _may_hold_models(item_type):
                result = [_tag(a, b, item_type) for a, b in zip(value, dumped)]
    if classes and isinstance(result, dict):
        result = _ModelJson(result)
        result.classes = result.pinned = tuple(classes)
        result.unset, result.value = unset, False
    elif classes and isinstance(result, list):
        result = _RootJson(result)
        result.classes = result.pinned = tuple(classes)
        result.value = False
    return result


def _tag_model(
    model: BaseModel, dumped: dict[str, Any]
) -> tuple[dict[str, Any], set[str]]:
    result = dict(dumped)
    unset: set[str] = set()
    is_set, values = model.__pydantic_fields_set__, model.__dict__
    for name, token, annotation, holds_models in _plan(type(model)):
        if name not in is_set:
            unset.add(token)
        if holds_models and token in result:
            result[token] = _tag(values.get(name), result[token], annotation)
    return result, unset


_PLANS: dict[type[BaseModel], list[tuple[str, str, Any, bool]]] = {}


def _plan(cls: type[BaseModel]) -> list[tuple[str, str, Any, bool]]:
    """For each field of `cls`: its name, its JSON member, its annotation, and
    whether it can hold a model. Cached, as it is needed for each instance."""
    plan = _PLANS.get(cls)
    if plan is None:
        plan = _PLANS[cls] = [
            (
                name,
                _ALIASES.to_token(cls, name),
                field.annotation,
                _may_hold_models(field.annotation),
            )
            for name, field in cls.model_fields.items()
        ]
    return plan


def _by_json_key(value: dict[Any, Any]) -> dict[Any, Any]:
    if all(type(key) is str for key in value):
        return value
    return {next(iter(to_jsonable_python({k: None}))): v for k, v in value.items()}


def _mark_set(doc: Any, op: JsonPatchOperation) -> None:
    """Mark the fields an operation changes, at any depth, as set, and unpin the
    models around them: validation decides their class."""
    if isinstance(op, JsonPatchTest):
        return
    pointers = [op.path, op.from_] if isinstance(op, JsonPatchMove) else [op.path]
    for pointer in pointers:
        node = doc
        for token in pointer.tokens:
            if isinstance(node, _ModelJson):
                node.unset.discard(token)
            if isinstance(node, (_ModelJson, _RootJson)):
                # Its `classes` stay for later operations: the JSON can be
                # incomplete between them.
                node.pinned = ()
            node = _child(node, token)
            if node is _MISSING:
                break  # the operation fails, or adds it


def _forget_classes(node: Any, keep_values: bool = False) -> Any:
    """Forget the classes of the models in JSON: that `copy` or `move` carry, as at
    its new location it is validated as what is declared there, or in a model whose
    class changed (`keep_values`: model values of the patch stay pinned). They are
    found again when an operation first needs them."""
    if isinstance(node, (_ModelJson, _RootJson)):
        node.classes = ()
        if not (keep_values and node.value):
            node.pinned, node.value = (), False
    if isinstance(node, dict):
        for item in node.values():
            _forget_classes(item, keep_values)
    elif isinstance(node, list):
        for item in node:
            _forget_classes(item, keep_values)
    return node


_MISSING: Any = object()


def _child(node: Any, token: str) -> Any:
    """The member or item `token` of JSON, or `_MISSING`: a step of `resolve`."""
    if isinstance(node, dict):
        return node.get(token, _MISSING)
    if (
        isinstance(node, list)
        and token.isdecimal()
        and (token == "0" or token[0] != "0")
    ):
        index = int(token)
        return node[index] if index < len(node) else _MISSING
    return _MISSING


def _restore(
    result: Any,
    node: Any,
    annotation: Any,
    changes: list[AppliedOperation] | None,
    documents: bool = True,
) -> None:
    """Check the classes of the pinned models, and restore what wasn't set.

    Below a model that validated to another class than the one it had for the
    operations (validation chose another member of a union without a
    discriminator), the fields are those of the other class, so the models of the
    document there aren't compared (`documents`): as when the class changes during
    the patch. Model values of the patch still are.
    """
    if isinstance(node, (_ModelJson, _RootJson)):
        if node.pinned and (documents or node.value):
            _check_classes(result, node.pinned, annotation, changes)
        elif node.classes and _classes(result, len(node.classes)) != node.classes:
            documents = False
    while isinstance(result, RootModel):
        annotation = _root_annotation(type(result))
        result = result.root
    if isinstance(result, BaseModel) and isinstance(node, dict):
        unset = node.unset if isinstance(node, _ModelJson) else ()
        is_set, values = result.__pydantic_fields_set__, result.__dict__
        for name, token, field_annotation, holds_models in _plan(type(result)):
            if token in unset:
                is_set.discard(name)
            if holds_models and token in node:
                item = values.get(name)
                _restore(item, node[token], field_annotation, changes, documents)
    elif isinstance(result, dict) and isinstance(node, dict):
        by_key = _by_json_key(result)
        item_annotation = _item_annotation(annotation, "")
        for key, item in node.items():
            _restore(by_key.get(key), item, item_annotation, changes, documents)
    elif isinstance(result, (list, tuple)) and isinstance(node, list):
        for i, (item, json_item) in enumerate(zip(result, node)):
            item_annotation = _item_annotation(annotation, str(i))
            _restore(item, json_item, item_annotation, changes, documents)


def _classes(result: Any, depth: int) -> tuple[type[Any], ...]:
    """The class of `result`, and of what is in it as RootModels, to `depth`."""
    classes: list[type[Any]] = [type(result)]
    while isinstance(result, RootModel) and len(classes) < depth:
        result = result.root
        classes.append(type(result))
    return tuple(classes)


def _check_classes(
    result: Any,
    expected: tuple[type[BaseModel], ...],
    annotation: Any,
    changes: list[AppliedOperation] | None,
) -> None:
    """Raise if a pinned model (of the document or a model value of the patch, that
    the patch didn't change) validates to another class than its own, whatever the
    declared type: a union whose JSON fits more than one member, a same-shaped
    class, a base class.

    Only where the declared type can't be a model at all (`Any`, a `dict`) is its
    JSON what is wanted."""
    if not isinstance(result, BaseModel) and not any(
        _is_model(c) for c in _candidates(annotation)
    ):
        return
    classes = _classes(result, len(expected))
    if classes != expected:
        was = " in ".join(c.__name__ for c in reversed(expected))
        got = " in ".join(c.__name__ for c in reversed(classes))
        msg = f"the JSON of a {was} in the patched document validates to a {got}"
        raise JsonPatchValidationError(msg, changes)


# --- Frozen -----------------------------------------------------------------------


def _check_writable(
    doc: Any, model_type: type[BaseModel], op: JsonPatchOperation
) -> None:
    """Reject an operation that changes a location under a frozen binding, or one
    that validation would drop: a member that isn't a field (unless `extra="allow"`),
    or that validation doesn't read as one (a `serialization_alias` alone).

    The rule of pydantic-jsonpointer's `is_step_frozen`: a frozen model, or a field
    with `Field(frozen=True)`, freezes everything below it. Replacing it as a whole,
    from a binding that isn't frozen, is allowed, as an assignment would be. `move`
    changes its source too; `copy` and `test` only read theirs.
    """
    if isinstance(op, JsonPatchTest):
        return
    pointers = [op.path, op.from_] if isinstance(op, JsonPatchMove) else [op.path]
    removes = isinstance(op, (JsonPatchRemove, JsonPatchMove))
    for pointer in pointers:
        # A member the model has no field for can be removed: validation would
        # drop it. Not added.
        removing = removes and pointer is (
            op.from_ if isinstance(op, JsonPatchMove) else op.path
        )
        if _is_frozen(doc, model_type, pointer.tokens, removing):
            msg = f"{pointer!s} is under a frozen binding"
            raise ImmutableTargetError(msg)


def _is_frozen(
    node: Any, annotation: Any, tokens: tuple[str, ...], removing: bool = False
) -> bool:
    """Walk the JSON and the types together, with the class of each model."""
    for i, token in enumerate(tokens):
        last = i == len(tokens) - 1
        frozen, annotation = _step(node, annotation, token, removing and last)
        if frozen:
            return True
        if i < len(tokens) - 1:
            node = _child(node, token)
            if node is _MISSING:
                return False  # the operation fails on its own
    return False


def _step(
    node: Any,
    annotation: Any,
    token: str,
    removing: bool = False,
    switch: bool = True,
) -> tuple[bool, Any]:
    """Whether the member `token` of the JSON at `node` is frozen, and its
    annotation. In a union without a discriminator, a model whose class has no
    field `token` becomes the first member that has one, unless it is removed."""
    classes = list(_classes_of(node, annotation))
    i = 0
    while i < len(classes):
        cls = classes[i]
        if issubclass(cls, RootModel):
            root = cls.model_fields["root"]
            if cls.model_config.get("frozen") or root.frozen:
                return True, None
            annotation = _field_annotation(root)
            i += 1
            continue
        frozen_model = bool(cls.model_config.get("frozen"))
        name = _ALIASES.to_attr(cls, token) or ""
        field = cls.model_fields.get(name)
        if field is None and removing:
            return frozen_model, None
        if field is None and not frozen_model and switch:
            other = _member_with(token, annotation, cls)
            if other is not None:
                classes[i:] = _chain_of(node, other)
                _set_classes(node, tuple(classes))
                continue
        if frozen_model or (field is not None and field.frozen):
            return True, None
        if field is None and cls.model_config.get("extra") != "allow":
            # Validation would ignore it, or reject it without the operation.
            msg = f"{cls.__name__} has no field {token!r}"
            raise ValueError(msg)
        if field is not None and not _accepts(cls, name, token):
            msg = f"{cls.__name__} dumps {name} as {token!r}, which it doesn't accept"
            raise ValueError(msg)
        return False, _field_annotation(field)
    # not a model, or a RootModel of something else
    return False, _item_annotation(annotation, token)


def _member_with(
    token: str, annotation: Any, current: type[BaseModel]
) -> type[BaseModel] | None:
    """The first other member of a union without a discriminator with a field
    `token`, or `None`."""
    if _discriminator(annotation) is not None:
        return None  # the discriminator decides
    models: list[type[BaseModel]] = [c for c in _candidates(annotation) if _is_model(c)]
    for model in models:
        if model is current or issubclass(model, RootModel):
            continue
        name = _ALIASES.to_attr(model, token)
        if name is not None and name in model.model_fields:
            return model
    return None


def _set_classes(node: Any, classes: tuple[type[BaseModel], ...]) -> None:
    """Remember the classes of a model whose class changed, and forget those of the
    models in it: they are found again as declared in its new class."""
    if not isinstance(node, (_ModelJson, _RootJson)) or node.classes == classes:
        return
    node.classes = classes
    for item in node.values() if isinstance(node, dict) else node:
        _forget_classes(item, keep_values=True)


def _follow_discriminators(
    doc: Any, model_type: type[BaseModel], op: JsonPatchOperation
) -> None:
    """After an operation, let the discriminators along its paths name the class of
    the models there: a model whose discriminator it changed is another class now,
    and so are the models in it, even if no later operation goes into them. Only
    discriminators: no member is picked by a field here (the operation may have
    removed it)."""
    if isinstance(op, JsonPatchTest):
        return
    pointers = [op.path, op.from_] if isinstance(op, JsonPatchMove) else [op.path]
    for pointer in pointers:
        node, annotation = doc, model_type
        for token in pointer.tokens:
            try:
                _, annotation = _step(node, annotation, token, switch=False)
            except Exception:  # noqa: BLE001  # its checks ran before the operation
                break
            node = _child(node, token)
            if node is _MISSING or annotation is None:
                break


def _accepts(cls: type[BaseModel], name: str, token: str) -> bool:
    """Whether validating `cls` reads the member `token` as the field `name`."""
    if ByValidationAlias().to_attr(cls, token) == name:
        return True
    return bool(cls.model_config.get("populate_by_name")) and token == name


def _classes_of(node: Any, annotation: Any) -> tuple[type[BaseModel], ...]:
    """Return the model classes the JSON at `node` is, outermost first, or none.

    1. A discriminator, of the union or of the root of a RootModel in the chain,
       names it in the JSON as it is now.
    2. Else the class it is remembered as: from the instance it was dumped from, or
       first inferred for JSON without one. The JSON can be incomplete between
       operations, so it isn't inferred again; `_step` changes it when it has no
       field that an operation writes. When it changes, the models in it are found
       again as declared in its new class.
    3. JSON without a tag (none in a model's place) is inferred each time.
    """
    if isinstance(node, (_ModelJson, _RootJson)):
        if node.classes and not _declares(annotation, node.classes[0]):
            # A model value of another class than declared here: it validates as
            # what is declared, so it is checked as that.
            _set_classes(node, _infer_classes(node, annotation))
        elif not node.classes:
            node.classes = _infer_classes(node, annotation)
        else:
            _set_classes(node, _rediscriminate(node, annotation, node.classes))
        return node.classes
    return _infer_classes(node, annotation)


def _declares(annotation: Any, cls: type[BaseModel]) -> bool:
    """Whether `cls` can be the value of `annotation`: one of its models, or it
    declares none (`Any`)."""
    models = [c for c in _candidates(annotation) if _is_model(c)]
    return not models or cls in models


def _rediscriminate(
    node: Any, annotation: Any, chain: tuple[type[BaseModel], ...]
) -> tuple[type[BaseModel], ...]:
    """The chain of classes, with the member a discriminator names now in place of
    the one in it, at its level or that of a RootModel's root."""
    done: list[type[BaseModel]] = []
    for cls in chain:
        chosen = _discriminated(node, annotation)
        if chosen is not None and chosen is not cls:
            return (*done, *_chain_of(node, chosen))
        done.append(cls)
        if not issubclass(cls, RootModel):
            break
        annotation = _root_annotation(cls)
    return chain


def _discriminated(node: Any, annotation: Any) -> type[BaseModel] | None:
    """The member of a discriminated union that the JSON at `node` is, if known."""
    models = [c for c in _candidates(annotation) if _is_model(c)]
    discriminator = _discriminator(annotation)
    if len(models) < 2 or discriminator is None:
        return None
    if isinstance(discriminator, str):
        return _by_discriminator(node, discriminator, models)
    tags = _member_tags(annotation)
    if tags:  # a callable discriminator gives the `Tag` of a member
        try:  # with the JSON validation gives it, not the tagged
            return tags.get(discriminator(_plain(node)))
        except Exception:  # noqa: BLE001  # it can't tell yet, or not a tag
            return None
    try:  # no tags: only validation can tell
        value = _adapter(annotation).validate_python(_plain(node))
    except Exception:  # not valid yet
        return None
    return type(value) if type(value) in models else None


def _member_tags(annotation: Any) -> dict[Any, type[BaseModel]]:
    """The members of a union by the `Tag` they are annotated with."""
    origin = typing.get_origin(annotation)
    if origin is Annotated:
        return _member_tags(typing.get_args(annotation)[0])
    alias = getattr(annotation, "__value__", None)  # a PEP 695 alias
    if origin is None and alias is not None:
        return _member_tags(alias)
    if origin is not typing.Union and origin is not types.UnionType:
        return {}
    args = [a for a in typing.get_args(annotation) if a is not type(None)]
    if len(args) == 1:  # `Optional` of the union
        return _member_tags(args[0])
    tags: dict[Any, type[BaseModel]] = {}
    for arg in args:
        if typing.get_origin(arg) is not Annotated:
            continue
        base, *metas = typing.get_args(arg)
        models = [c for c in _candidates(base) if _is_model(c)]
        for meta in metas:
            tag = getattr(meta, "tag", None)
            if isinstance(tag, str) and len(models) == 1:
                tags[tag] = models[0]
    return tags


def _infer_classes(node: Any, annotation: Any) -> tuple[type[BaseModel], ...]:
    candidates = _candidates(annotation)
    models = [c for c in candidates if _is_model(c)]
    if not models:
        return ()
    if len(candidates) == 1:
        return _chain_of(node, models[0])
    chosen = _discriminated(node, annotation)
    if chosen is None:
        try:
            value = _adapter(annotation).validate_python(_plain(node))
        except Exception:  # not valid yet: a later operation can complete it
            value = None
        chosen = type(value) if isinstance(value, BaseModel) else None
    if chosen is None:
        if any(_has_frozen(model) for model in models):
            msg = "it isn't known which member of a union with a frozen model it is"
            raise ImmutableTargetError(msg)
        return ()
    return _chain_of(node, chosen)


def _by_discriminator(
    node: Any, name: str, models: list[type[BaseModel]]
) -> type[BaseModel] | None:
    """The member whose discriminator field `name` has the value in the JSON. A
    RootModel member has it on the models it holds, any of them: which one is for
    its own root to decide."""
    if not isinstance(node, dict):
        return None
    for model in models:
        for holder in _inner_models(model):
            field = holder.model_fields.get(name)
            if field is None or typing.get_origin(field.annotation) is not Literal:
                continue
            token = _ALIASES.to_token(holder, name)
            values = [
                a.value if isinstance(a, Enum) else a
                for a in typing.get_args(field.annotation)
            ]
            if token in node and node[token] in values:
                return model
    return None


def _inner_models(cls: type[BaseModel]) -> list[type[BaseModel]]:
    """The model, or the models a RootModel (of RootModels, of unions) can hold."""
    if not issubclass(cls, RootModel):
        return [cls]
    inner = [c for c in _candidates(_root_annotation(cls)) if _is_model(c)]
    return [m for c in inner if c is not cls for m in _inner_models(c)]


def _chain_of(node: Any, cls: type[BaseModel]) -> tuple[type[BaseModel], ...]:
    """The class, and the model the JSON at `node` is in it if it is a RootModel of
    one: of a union too, found as for a field."""
    if not issubclass(cls, RootModel):
        return (cls,)
    return (cls, *_infer_classes(node, _root_annotation(cls)))


def _root_annotation(cls: type[BaseModel]) -> Any:
    """The annotation of the root of a RootModel, with its discriminator."""
    return _field_annotation(cls.model_fields["root"])


def _has_frozen(cls: type[BaseModel]) -> bool:
    fields = cls.model_fields.values()
    return bool(cls.model_config.get("frozen")) or any(f.frozen for f in fields)


# --- Annotations ------------------------------------------------------------------


def _is_model(value: Any) -> bool:
    return isinstance(value, type) and issubclass(value, BaseModel)


_FIELD_ANNOTATIONS: dict[Any, Any] = {}


def _field_annotation(field: Any) -> Any:
    """The annotation of a field, with its discriminator. Cached per field (which
    hashes by identity): the annotation keys the cache of `TypeAdapter`s, and an
    `Annotated` with a new `FieldInfo` in it would be a new key on every call."""
    if field is None:
        return Any
    try:
        return _FIELD_ANNOTATIONS[field]
    except KeyError:
        pass
    annotation = field.annotation
    if field.discriminator is not None:
        annotation = Annotated[annotation, Field(discriminator=field.discriminator)]
    else:
        for meta in field.metadata:  # a callable `Discriminator` is kept here
            if getattr(meta, "discriminator", None) is not None:
                annotation = Annotated[annotation, meta]
                break
    _FIELD_ANNOTATIONS[field] = annotation
    return annotation


def _candidates(annotation: Any) -> list[Any]:
    """Return the types a value of `annotation` can be, without `None`."""
    origin = typing.get_origin(annotation)
    if origin is Annotated:
        return _candidates(typing.get_args(annotation)[0])
    if origin is typing.Union or origin is types.UnionType:
        args = [a for a in typing.get_args(annotation) if a is not type(None)]
        return [c for a in args for c in _candidates(a)]
    alias = getattr(annotation, "__value__", None)  # a PEP 695 alias
    if origin is None and alias is not None:
        return _candidates(alias)
    return [annotation]


def _discriminator(annotation: Any) -> Any:
    """The discriminator of a union: the name of the field, or a callable
    `Discriminator`. Through `Optional` and PEP 695 aliases."""
    origin = typing.get_origin(annotation)
    if origin is Annotated:
        for meta in typing.get_args(annotation)[1:]:
            discriminator = getattr(meta, "discriminator", None)
            if discriminator is None:
                continue
            # a `Discriminator` holds the name or the callable
            return getattr(discriminator, "discriminator", discriminator)
        return _discriminator(typing.get_args(annotation)[0])
    if origin is typing.Union or origin is types.UnionType:
        args = [a for a in typing.get_args(annotation) if a is not type(None)]
        return _discriminator(args[0]) if len(args) == 1 else None
    alias = getattr(annotation, "__value__", None)  # a PEP 695 alias
    if origin is None and alias is not None:
        return _discriminator(alias)
    return None


def _is_fixed_tuple(annotation: Any) -> bool:
    return any(
        typing.get_origin(c) is tuple and typing.get_args(c)[-1:] != (...,)
        for c in _candidates(annotation)
    )


def _item_annotation(annotation: Any, token: str) -> Any:
    for candidate in _candidates(annotation):
        origin, args = typing.get_origin(candidate), typing.get_args(candidate)
        if origin in (list, set, frozenset) and args:
            return args[0]
        if origin is tuple and args:
            if args[-1] is ...:
                return args[0]
            if token.isdecimal() and int(token) < len(args):
                return args[int(token)]
            return Any
        if origin is dict and len(args) == 2:
            return args[1]
    return Any


_LEAVES = (
    str, int, float, bool, bytes, type(None), Enum, decimal.Decimal, uuid.UUID,
    datetime.date, datetime.time, datetime.timedelta, pathlib.PurePath,
)  # fmt: skip
_MAY_HOLD_MODELS: dict[Any, bool] = {}
_ADAPTERS: dict[Any, TypeAdapter[Any]] = {}


def _may_hold_models(annotation: Any) -> bool:
    """Whether a value of `annotation` can be, or contain, a model. Cached."""
    return _may_hold(annotation, frozenset())[0]


_NOTHING_CUT: frozenset[int] = frozenset()


def _may_hold(annotation: Any, seen: frozenset[int]) -> tuple[bool, frozenset[int]]:
    """`_may_hold_models`, and the annotations of `seen` at which a self-reference
    was cut off. An answer that depends on a cut-off at an outer level is only
    provisional, so it isn't cached; the outer level caches its own."""
    try:
        return _MAY_HOLD_MODELS[annotation], _NOTHING_CUT
    except (KeyError, TypeError):
        pass
    key = id(annotation)
    if key in seen:
        return False, frozenset({key})  # self-referential: the outer level decides
    seen |= {key}
    result, cut = False, _NOTHING_CUT
    for candidate in _candidates(annotation):
        result, candidate_cut = _candidate_may_hold(candidate, seen)
        if result:  # final, whatever was cut off
            cut = _NOTHING_CUT
            break
        cut |= candidate_cut
    cut -= {key}
    if not cut:
        try:
            _MAY_HOLD_MODELS[annotation] = result
        except TypeError:
            pass
    return result, cut


def _candidate_may_hold(
    candidate: Any, seen: frozenset[int]
) -> tuple[bool, frozenset[int]]:
    origin = typing.get_origin(candidate)
    if origin is Literal:
        return False, _NOTHING_CUT
    if origin is not None:
        args = [a for a in typing.get_args(candidate) if a is not ...]
        if not args:
            return True, _NOTHING_CUT
        cut = _NOTHING_CUT
        for arg in args:
            result, arg_cut = _may_hold(arg, seen)
            if result:
                return True, _NOTHING_CUT
            cut |= arg_cut
        return False, cut
    if isinstance(candidate, type) and issubclass(candidate, _LEAVES):
        return False, _NOTHING_CUT
    return True, _NOTHING_CUT  # a model, Any, a dataclass, a TypeVar: look inside


_VALUE_ADAPTERS: dict[type[Any], TypeAdapter[Any]] = {}


def _value_adapter(cls: type[Any]) -> TypeAdapter[Any]:
    """The adapter of `cls`, or of its nearest base that pydantic has a schema for,
    so that a subclass (of `datetime`, say) is validated as its base."""
    adapter = _VALUE_ADAPTERS.get(cls)
    if adapter is not None:
        return adapter
    for base in cls.__mro__[:-1]:  # not `object`
        try:
            adapter = TypeAdapter(base)
        except PydanticSchemaGenerationError:
            continue
        _VALUE_ADAPTERS[cls] = adapter
        return adapter
    msg = f"pydantic can't validate a {cls.__name__}"
    raise TypeError(msg)


def _adapter(annotation: Any) -> TypeAdapter[Any]:
    try:
        return _ADAPTERS[annotation]
    except KeyError:
        adapter = _ADAPTERS[annotation] = TypeAdapter(annotation)
        return adapter
    except TypeError:  # not hashable
        return TypeAdapter(annotation)


# --- Round trip -------------------------------------------------------------------


def _check_round_trip(document: BaseModel, validated: BaseModel) -> None:
    """Raise if validating the JSON form of `document` doesn't give it back.

    The patch is applied to the JSON form, so what that loses would be lost without
    a word: a field with only a serialization alias, a `SecretStr`, a field with
    `exclude=True`, a model in a union whose JSON fits an earlier member. Private
    attributes don't count; the result has their defaults.
    """
    if validated == document:
        return
    at = _difference(document, validated, "")
    if at is not None:
        name = type(document).__name__
        msg = f"{name} doesn't survive its JSON form: the value at {at!r} changes"
        raise JsonPatchRoundTripError(msg)


def _difference(old: Any, new: Any, at: str) -> str | None:
    """Return the pointer of the first place where `new` isn't `old`, or `None`."""
    if isinstance(old, BaseModel):
        if type(new) is not type(old):
            return at
        cls = type(old)
        for name in cls.model_fields:
            token = JsonPointer.from_tokens(_ALIASES.to_token(cls, name))
            found = _difference(
                old.__dict__.get(name), new.__dict__.get(name), f"{at}{token}"
            )
            if found is not None:
                return found
        return _difference(
            old.__pydantic_extra__ or {}, new.__pydantic_extra__ or {}, at
        )
    if isinstance(old, dict):
        if not isinstance(new, dict) or old.keys() != new.keys():
            return at
        for key in old:
            token = JsonPointer.from_tokens(str(key))
            found = _difference(old[key], new[key], f"{at}{token}")
            if found is not None:
                return found
        return None
    if isinstance(old, (list, tuple)):
        if type(new) is not type(old) or len(new) != len(old):
            return at
        for i, (a, b) in enumerate(zip(old, new)):
            found = _difference(a, b, f"{at}/{i}")
            if found is not None:
                return found
        return None
    return None if _equal(old, new) else at


def _equal(old: Any, new: Any) -> bool:
    if isinstance(old, float) and isinstance(new, float):
        if math.isnan(old) and math.isnan(new):
            return True
    try:
        return type(old) is type(new) and bool(old == new)
    except Exception:  # for example arrays, which compare by element
        return False
