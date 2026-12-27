"""`apply_with_changes`: what each operation changed, and `applied` on errors."""

from __future__ import annotations

import copy
import pickle
from typing import Any

import pytest
from pydantic import BaseModel, Field, ValidationError, field_validator

from pydantic_jsonpatcher import (
    ABSENT,
    AppliedOperation,
    JsonPatch,
    JsonPatchApplyError,
    JsonPatchError,
    JsonPatchRoundTripError,
    JsonPatchTestFailedError,
    JsonPatchValidationError,
)


class Container(BaseModel):
    name: str
    image: str = "busybox"


class Spec(BaseModel):
    scaler: str = "default"
    replicas: int = 1
    containers: list[Container] = []

    @field_validator("scaler")
    @classmethod
    def _lower(cls, value: str) -> str:
        return value.lower()


class Pod(BaseModel):
    name: str
    node_name: str | None = Field(default=None, alias="nodeName")
    spec: Spec = Spec()


def _values(changes: list[AppliedOperation]) -> list[tuple[Any, Any]]:
    return [(c.old_value, c.new_value) for c in changes]


def test_same_result_as_apply() -> None:
    patch = JsonPatch().replace("/spec/scaler", "another").add("/nodeName", "n1")
    pod = Pod(name="web")
    result, changes = patch.apply_with_changes(pod)
    assert result == patch.apply(pod)
    assert result.model_fields_set == patch.apply(pod).model_fields_set
    assert [c.index for c in changes] == [0, 1]
    assert [c.operation for c in changes] == patch.root
    assert all(type(c) is AppliedOperation for c in changes)


@pytest.mark.parametrize(
    ("patch", "expected"),
    (
        (JsonPatch().add("/a", 9), [(1, 9)]),
        (JsonPatch().add("/x", 9), [(ABSENT, 9)]),
        (JsonPatch().add("/l/0", 9), [(ABSENT, 9)]),
        (JsonPatch().add("/l/-", 9), [(ABSENT, 9)]),
        (JsonPatch().add("", 9), [({"a": 1, "l": [1, 2], "o": {"b": 1}}, 9)]),
        (JsonPatch().remove("/l/0"), [(1, ABSENT)]),
        (JsonPatch().replace("/o", None), [({"b": 1}, None)]),
        (JsonPatch().move("/x", from_="/a"), [(ABSENT, 1)]),
        (JsonPatch().move("/a", from_="/o/b"), [(1, 1)]),
        (JsonPatch().move("/l/0", from_="/l/1"), [(ABSENT, 2)]),
        (JsonPatch().move("/a", from_="/a"), [(1, 1)]),
        (JsonPatch().move("/l/1", from_="/l/1"), [(2, 2)]),
        (JsonPatch().copy("/a", from_="/o"), [(1, {"b": 1})]),
        (JsonPatch().copy("/l/-", from_="/a"), [(ABSENT, 1)]),
        (JsonPatch().test("/o", {"b": 1}), [({"b": 1}, {"b": 1})]),
    ),
)
def test_values_by_operation(patch: JsonPatch, expected: list[tuple[Any, Any]]) -> None:
    _, changes = patch.apply_with_changes({"a": 1, "l": [1, 2], "o": {"b": 1}})
    assert _values(changes) == expected


def test_move_to_a_prefix_of_its_source_gives_the_value_before() -> None:
    # Not the value after the remove step ({"c": 2}).
    patch = JsonPatch().move("/a", from_="/a/b")
    result, changes = patch.apply_with_changes({"a": {"b": 1, "c": 2}})
    assert result == {"a": 1}
    assert _values(changes) == [({"b": 1, "c": 2}, 1)]


def test_values_are_copies_later_operations_dont_change() -> None:
    patch = (
        JsonPatch()
        .add("/o/c", 2)
        .add("/o/d", 3)
        .replace("/l", [])
        .test("/o", {"b": 1, "c": 2, "d": 3})
    )
    document = {"l": [1], "o": {"b": 1}}
    result, changes = patch.apply_with_changes(document)
    result["o"]["e"] = 4
    assert changes[0].new_value == 2
    assert changes[2].old_value == [1]
    assert changes[3].old_value == changes[3].new_value == {"b": 1, "c": 2, "d": 3}
    assert changes[3].old_value is not changes[3].new_value
    assert document == {"l": [1], "o": {"b": 1}}


def test_model_values_are_json_by_serialization_alias_without_tags() -> None:
    patch = (
        JsonPatch()
        .replace("/spec", Spec(replicas=2))
        .add("/spec/containers/-", Container(name="app"))
        .copy("/nodeName", from_="/name")
    )
    _, changes = patch.apply_with_changes(Pod(name="web", nodeName="n1"))
    assert _values(changes) == [
        (
            {"scaler": "default", "replicas": 1, "containers": []},
            {"scaler": "default", "replicas": 2, "containers": []},
        ),
        (ABSENT, {"name": "app", "image": "busybox"}),
        ("n1", "web"),
    ]
    for change in changes:
        for value in (change.old_value, change.new_value):
            assert type(value) in (dict, str, type(ABSENT))


def test_new_value_is_what_the_patch_wrote_before_validation() -> None:
    patch = (
        JsonPatch().replace("/spec/scaler", "ANOTHER").replace("/spec/replicas", "3")
    )
    result, changes = patch.apply_with_changes(Pod(name="web"))
    assert (result.spec.scaler, result.spec.replicas) == ("another", 3)
    assert _values(changes) == [("default", "ANOTHER"), (1, "3")]


def test_absent_means_the_patch_removed_it() -> None:
    result, changes = (
        JsonPatch()
        .remove("/spec/replicas")
        .apply_with_changes(Pod(name="web", spec=Spec(replicas=3)))
    )
    assert result.spec.replicas == 1  # the default, after validation
    assert _values(changes) == [(3, ABSENT)]


def test_absent() -> None:
    assert repr(ABSENT) == "ABSENT"
    assert ABSENT is not None
    assert copy.deepcopy(ABSENT) is ABSENT
    assert pickle.loads(pickle.dumps(ABSENT)) is ABSENT


def test_empty_patch() -> None:
    assert JsonPatch().apply_with_changes({"a": 1}) == ({"a": 1}, [])


# --- Errors -----------------------------------------------------------------------


def test_failed_operation_carries_the_operations_before_it() -> None:
    patch = JsonPatch().add("/a", 1).replace("/b", 2).remove("/c").add("/d", 4)
    document = {"b": 1}
    with pytest.raises(JsonPatchError) as exc_info:
        patch.apply_with_changes(document)
    error = exc_info.value
    assert error.index == 2
    assert error.applied is not None
    assert [c.index for c in error.applied] == [0, 1]
    assert _values(error.applied) == [(ABSENT, 1), (1, 2)]
    assert document == {"b": 1}
    restored = pickle.loads(pickle.dumps(error))
    assert str(restored) == str(error)
    assert restored.applied == error.applied


def test_failed_test_carries_the_operations_before_it() -> None:
    patch = JsonPatch().replace("/a", 2).test("/a", 1)
    with pytest.raises(JsonPatchTestFailedError) as exc_info:
        patch.apply_with_changes({"a": 1})
    assert exc_info.value.applied is not None
    assert _values(exc_info.value.applied) == [(1, 2)]


def test_first_operation_failing_gives_an_empty_list() -> None:
    with pytest.raises(JsonPatchError) as exc_info:
        JsonPatch().remove("/x").apply_with_changes({})
    assert exc_info.value.applied == []


def test_apply_doesnt_record() -> None:
    with pytest.raises(JsonPatchError) as exc_info:
        JsonPatch().add("/a", 1).remove("/x").apply({})
    assert exc_info.value.applied is None
    with pytest.raises(JsonPatchValidationError) as validation_exc_info:
        JsonPatch().remove("/name").apply(Pod(name="web"))
    assert validation_exc_info.value.applied is None


def test_validation_failure_is_wrapped_and_carries_every_operation() -> None:
    pod = Pod(name="web")
    patch = JsonPatch().add("/nodeName", "n1").replace("/spec/replicas", "x")
    with pytest.raises(JsonPatchValidationError) as exc_info:
        patch.apply_with_changes(pod)
    error = exc_info.value
    assert isinstance(error, JsonPatchApplyError)
    assert isinstance(error, ValueError)
    assert not isinstance(error, JsonPatchError)
    assert isinstance(error.__cause__, ValidationError)
    assert str(error).startswith("the patched document isn't a valid Pod: ")
    assert error.applied is not None
    assert [c.index for c in error.applied] == [0, 1]
    assert pod == Pod(name="web")
    restored = pickle.loads(pickle.dumps(error))
    assert str(restored) == str(error)
    assert restored.applied == error.applied


def test_round_trip_error_is_raised_before_any_operation() -> None:
    class Hidden(BaseModel):
        secret: str = Field(default="s", exclude=True)

    with pytest.raises(JsonPatchRoundTripError) as exc_info:
        JsonPatch().add("/a", 1).apply_with_changes(Hidden(secret="x"))
    assert not hasattr(exc_info.value, "applied")


def test_every_apply_error_has_the_common_base() -> None:
    for patch, document in (
        (JsonPatch().remove("/x"), {}),
        (JsonPatch().test("/a", 2), {"a": 1}),
        (JsonPatch().remove("/name"), Pod(name="web")),
    ):
        with pytest.raises(JsonPatchApplyError):
            patch.apply(document)
