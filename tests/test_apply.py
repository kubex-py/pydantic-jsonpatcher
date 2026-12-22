from __future__ import annotations

import copy
import pickle
from datetime import datetime, timedelta, timezone
from typing import Annotated, Any, Literal, Optional, Union

import pytest
from pydantic import (
    AfterValidator,
    Base64Bytes,
    Base64Str,
    BaseModel,
    ConfigDict,
    Field,
    RootModel,
    create_model,
    field_validator,
    model_validator,
)
from pydantic_jsonpointer import InvalidTokenError, PointerNotFoundError

from pydantic_jsonpatcher import (
    JsonPatch,
    JsonPatchError,
    JsonPatchTestFailedError,
    JsonPatchValidationError,
)


class Container(BaseModel):
    name: str
    image: str = "busybox"


class Spec(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    replicas: int = Field(default=1, ge=0)
    node_name: Optional[str] = Field(default=None, alias="nodeName")
    containers: list[Container] = []
    labels: dict[str, str] = {}
    started: Optional[datetime] = None


class Pod(BaseModel):
    name: str
    spec: Spec = Spec()


class Window(BaseModel):
    start: datetime
    end: datetime
    tags: list[str] = []

    @field_validator("tags", mode="before")
    @classmethod
    def _split(cls, value: Any) -> Any:
        return value.split(",") if isinstance(value, str) else value

    @model_validator(mode="after")
    def _check_order(self) -> Window:
        if self.start > self.end:
            raise ValueError("start is after end")
        if not all(len(tag) < 10 for tag in self.tags):
            raise ValueError("long tag")
        return self


class Items(RootModel[list[Container]]):
    pass


class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True)

    labels: dict[str, str] = {}


def _patch(*operations: dict[str, Any]) -> JsonPatch:
    return JsonPatch.model_validate(list(operations))


def test_apply_does_not_change_the_document() -> None:
    doc = {"a": [1, 2], "b": {"c": 1}}
    before = copy.deepcopy(doc)
    result = JsonPatch().add("/a/-", 3).remove("/b/c").apply(doc)
    assert result == {"a": [1, 2, 3], "b": {}}
    assert doc == before


def test_apply_empty_patch_returns_an_equal_copy() -> None:
    doc = {"a": [1]}
    result = JsonPatch().apply(doc)
    assert result == doc
    assert result is not doc
    assert result["a"] is not doc["a"]


@pytest.mark.parametrize(
    "last",
    (
        {"op": "test", "path": "/a", "value": 2},
        {"op": "remove", "path": "/missing"},
        {"op": "replace", "path": "/missing", "value": 1},
        {"op": "add", "path": "/missing/child", "value": 1},
        {"op": "copy", "path": "/x", "from": "/missing"},
        {"op": "move", "path": "/x", "from": "/missing"},
    ),
    ids=lambda op: str(op["op"]),
)
def test_failing_operation_leaves_the_document_unchanged(last: dict[str, Any]) -> None:
    doc = {"a": 1, "list": [1]}
    before = copy.deepcopy(doc)
    patch = _patch(
        {"op": "add", "path": "/list/-", "value": 2},
        {"op": "remove", "path": "/a"},
        {"op": "add", "path": "/a", "value": 1},
        last,
    )
    with pytest.raises(JsonPatchError):
        patch.apply(doc)
    assert doc == before


def test_result_does_not_share_values_with_the_patch() -> None:
    patch = JsonPatch().add("/a", [1])
    result = patch.apply({})
    result["a"].append(2)
    assert patch.apply({}) == {"a": [1]}


def test_copy_does_not_share_the_value() -> None:
    result = _patch(
        {"op": "copy", "path": "/b", "from": "/a"},
        {"op": "add", "path": "/b/-", "value": 2},
    ).apply({"a": [1]})
    assert result == {"a": [1], "b": [1, 2]}


def test_error_names_the_operation() -> None:
    patch = JsonPatch().add("/a", 1).remove("/b")
    with pytest.raises(JsonPatchError) as exc_info:
        patch.apply({})
    error = exc_info.value
    assert error.index == 1
    assert error.operation is patch.root[1]
    assert isinstance(error.__cause__, PointerNotFoundError)
    assert not isinstance(error, JsonPatchTestFailedError)
    assert str(error).startswith("operation 1 (remove '/b'): ")
    assert str(pickle.loads(pickle.dumps(error))) == str(error)


def test_failed_test_operation_has_its_own_error() -> None:
    patch = JsonPatch().test("/a", 1).test("/a", 2)
    with pytest.raises(JsonPatchTestFailedError) as test_exc_info:
        patch.apply({"a": 1})
    assert test_exc_info.value.index == 1
    assert test_exc_info.value.operation is patch.root[1]
    # A location that doesn't exist is an error, but not a differing value.
    with pytest.raises(JsonPatchError) as exc_info:
        JsonPatch().test("/b", 2).apply({"a": 1})
    assert not isinstance(exc_info.value, JsonPatchTestFailedError)


@pytest.mark.parametrize(
    ("actual", "expected"),
    (
        (1, 1.0),
        ([1, {"a": None}], [1.0, {"a": None}]),
        ({"a": 1, "b": 2}, {"b": 2, "a": 1}),
    ),
)
def test_test_operation_accepts_equal_json(actual: Any, expected: Any) -> None:
    JsonPatch().test("/v", expected).apply({"v": actual})


@pytest.mark.parametrize(
    ("actual", "expected"),
    (
        (1, True),
        (0, False),
        (True, 1),
        ([1], [True]),
        ("1", 1),
        (None, False),
        ([], {}),
    ),
)
def test_test_operation_rejects_different_json(actual: Any, expected: Any) -> None:
    with pytest.raises(JsonPatchTestFailedError):
        JsonPatch().test("/v", expected).apply({"v": actual})


def test_remove_whole_document_is_rejected() -> None:
    with pytest.raises(JsonPatchError, match="whole document"):
        JsonPatch().remove("").apply({"a": 1})


def test_operations_on_the_whole_document() -> None:
    assert JsonPatch().replace("", [1]).apply({"a": 1}) == [1]
    assert JsonPatch().move("", from_="/a").apply({"a": 1}) == 1
    assert JsonPatch().copy("/b", from_="").apply({"a": 1}) == {"a": 1, "b": {"a": 1}}


def test_move_to_the_same_location_needs_the_value() -> None:
    patch = JsonPatch().move("/a", from_="/a")
    assert patch.apply({"a": 1}) == {"a": 1}
    with pytest.raises(JsonPatchError):
        patch.apply({})


def test_huge_array_index_is_a_patch_error() -> None:
    with pytest.raises(JsonPatchError):
        JsonPatch().add("/" + "9" * 5000, 1).apply([])


def test_model_result_is_typed() -> None:
    pod = Pod(name="web")
    result = _patch(
        {"op": "replace", "path": "/spec/replicas", "value": 3},
        {"op": "add", "path": "/spec/containers/-", "value": {"name": "app"}},
        {"op": "add", "path": "/spec/started", "value": "2026-01-01T00:00:00Z"},
        {"op": "add", "path": "/spec/labels/tier", "value": "web"},
    ).apply(pod)
    assert type(result) is Pod
    assert result.spec.replicas == 3
    assert result.spec.containers == [Container(name="app")]
    assert result.spec.started == datetime(2026, 1, 1, tzinfo=timezone.utc)
    assert result.spec.labels == {"tier": "web"}
    assert pod == Pod(name="web")


def test_model_fields_changed_inside_are_set() -> None:
    patch = JsonPatch().add("/containers/-", {"name": "app"}).add("/labels/a", "b")
    assert patch.apply(Spec()).model_fields_set == {"containers", "labels"}


def test_model_field_replaced_by_json_object() -> None:
    result = _patch(
        {"op": "replace", "path": "/spec", "value": {"nodeName": "n1"}},
        {"op": "add", "path": "/spec/replicas", "value": 2},
    ).apply(Pod(name="web"))
    assert result.spec == Spec(nodeName="n1", replicas=2)


def test_model_fields_use_the_alias() -> None:
    spec = Spec(nodeName="n1")
    assert JsonPatch().replace("/nodeName", "n2").apply(spec).node_name == "n2"
    with pytest.raises(JsonPatchError):
        JsonPatch().replace("/node_name", "n2").apply(spec)


def test_model_validation_error_leaves_the_document_unchanged() -> None:
    pod = Pod(name="web")
    with pytest.raises(JsonPatchValidationError):
        JsonPatch().replace("/spec/replicas", -1).apply(pod)
    with pytest.raises(JsonPatchValidationError):
        JsonPatch().add("/spec/containers/-", {"image": "x"}).apply(pod)
    assert pod == Pod(name="web")


def test_only_the_final_model_is_validated() -> None:
    result = JsonPatch().replace("/replicas", -1).replace("/replicas", 2).apply(Spec())
    assert result.replicas == 2


def test_fields_changed_together_are_validated_together() -> None:
    window = Window(start=datetime(2026, 1, 1), end=datetime(2026, 1, 2))
    result = _patch(
        {"op": "replace", "path": "/start", "value": "2026-03-01T00:00:00"},
        {"op": "replace", "path": "/end", "value": "2026-03-02T00:00:00"},
        {"op": "replace", "path": "/tags", "value": "a,b"},
    ).apply(window)
    assert result == Window(
        start=datetime(2026, 3, 1), end=datetime(2026, 3, 2), tags=["a", "b"]
    )
    with pytest.raises(JsonPatchValidationError, match="start is after end"):
        JsonPatch().replace("/start", "2026-03-01T00:00:00").apply(window)
    # An invalid field is reported before a model validator compares it.
    for start, end in (("x", "2026-03-02T00:00:00"), ("2026-03-01T00:00:00", "x")):
        with pytest.raises(JsonPatchValidationError):
            JsonPatch().replace("/start", start).replace("/end", end).apply(window)


class Strict(BaseModel):
    model_config = ConfigDict(strict=True)

    value: int = 0
    other: int = 0


class Doubled(BaseModel):
    value: Annotated[int, AfterValidator(lambda v: v * 2)] = 0
    other: int = 0


class Encoded(BaseModel):
    value: Base64Str = ""
    other: Base64Str = ""


class Minutes(BaseModel):
    value: int = 0
    other: int = 0

    @field_validator("value", mode="before")
    @classmethod
    def _seconds(cls, value: Any) -> Any:
        return int(value) * 60 if isinstance(value, str) else value


class Cat(BaseModel):
    kind: Literal["cat"] = "cat"


class Dog(BaseModel):
    kind: Literal["dog"] = "dog"
    legs: int = 4


class Tagged(BaseModel):
    value: Union[Cat, Dog] = Field(default=Cat(), discriminator="kind")
    other: int = 0


class Opaque:
    pass


class Arbitrary(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="allow")

    value: Optional[Opaque] = None
    items: list[Opaque] = []
    other: Optional[Opaque] = None


@pytest.mark.parametrize(
    ("model", "value", "expected"),
    (
        (Strict(), "3", JsonPatchValidationError),
        (Strict(), 3, 3),
        (Doubled(), 5, 10),
        (Encoded(), "YWJj", "abc"),
        (Minutes(), "5", 300),
        (Tagged(), {"legs": 1}, JsonPatchValidationError),
        (Tagged(), {"kind": "dog"}, Dog()),
        (Arbitrary(), "x", JsonPatchValidationError),
    ),
)
@pytest.mark.parametrize("with_other", (False, True))
def test_field_is_validated_once_as_by_its_model(
    model: BaseModel, value: Any, expected: Any, with_other: bool
) -> None:
    # The result doesn't depend on whether another field is changed too.
    patch = JsonPatch().replace("/value", value)
    if with_other:
        other = {Encoded: "YWJj", Arbitrary: None}.get(type(model), 1)
        patch.replace("/other", other)
    if expected is JsonPatchValidationError:
        with pytest.raises(JsonPatchValidationError):
            patch.apply(model)
    else:
        assert patch.apply(model).value == expected  # type: ignore[attr-defined]


def test_field_validator_reads_fields_before_it() -> None:
    class Range(BaseModel):
        low: int = 0
        high: int = 0

        @field_validator("high")
        @classmethod
        def _check(cls, value: int, info: Any) -> int:
            assert isinstance(info.data["low"], int)
            assert value >= info.data["low"]
            return value

    result = JsonPatch().replace("/high", "9").replace("/low", "8").apply(Range())
    assert result == Range(low=8, high=9)


def test_edit_of_an_item_and_then_of_the_list() -> None:
    class Windows(BaseModel):
        windows: list[Window] = []
        kind: str = "a"

        @field_validator("windows")
        @classmethod
        def _check(cls, value: Any, info: Any) -> Any:
            # A validator that reads another field, which can be changed too.
            assert "kind" not in info.data or info.data["kind"]
            return value

    window = {"start": "2026-01-01T00:00:00", "end": "2026-01-02T00:00:00"}
    doc = Windows.model_validate({"windows": [window]})
    edit = {"op": "replace", "path": "/windows/0/start", "value": "2026-01-01T05:00:00"}
    append = {"op": "add", "path": "/windows/-", "value": window}
    kind = {"op": "replace", "path": "/kind", "value": "b"}
    for operations in ((edit, append, kind), (kind, append, edit)):
        result = _patch(*operations).apply(doc)
        assert [w.start.hour for w in result.windows] == [5, 0]
        assert result.kind == "b"


class Assigned(BaseModel):
    model_config = ConfigDict(validate_assignment=True)

    value: Base64Str = ""
    times: list[datetime] = []
    window: Optional[Window] = None
    count: int = 0

    @model_validator(mode="after")
    def _check(self) -> Assigned:
        assert all(time.year > 2000 for time in self.times)
        assert self.window is None or self.window.start.year > 2000
        assert self.count != 5 or self.times
        return self


def test_validate_assignment_model_with_a_changed_model() -> None:
    window = Window(start=datetime(2026, 1, 1), end=datetime(2026, 1, 2))
    doc = Assigned(window=window)
    # The window is only valid after the last change.
    patch = JsonPatch().replace("/window/start", "2026-03-01T00:00:00")
    patch.replace("/count", 1).replace("/window/end", "2026-04-01T00:00:00")
    assert patch.apply(doc).window == Window(
        start=datetime(2026, 3, 1), end=datetime(2026, 4, 1)
    )

    class Two(BaseModel):
        model_config = ConfigDict(validate_assignment=True)

        a: Window
        b: Optional[Window] = None

        @model_validator(mode="after")
        def _check(self) -> Two:
            assert self.b is None or self.b.start.year > 2000
            return self

    patch = JsonPatch().replace("/a/start", "2026-01-01T05:00:00")
    result = patch.copy("/b", from_="/a").apply(Two(a=window))
    assert result.b == result.a
    assert result.a.start == datetime(2026, 1, 1, 5)


def test_wrap_validator_sees_the_old_value() -> None:
    class Wrapped(BaseModel):
        a: datetime
        b: datetime

        @model_validator(mode="wrap")
        @classmethod
        def _wrap(cls, value: Any, handler: Any) -> Any:
            if isinstance(value, Wrapped):
                assert isinstance(value.a, datetime) and isinstance(value.b, datetime)
            return handler(value)

    doc = Wrapped(a=datetime(2026, 1, 1), b=datetime(2026, 1, 2))
    result = (
        JsonPatch()
        .replace("/a", "2026-02-01T00:00:00")
        .replace("/b", "2026-02-02T00:00:00")
        .apply(doc)
    )
    assert result == Wrapped(a=datetime(2026, 2, 1), b=datetime(2026, 2, 2))


def test_models_of_a_subclass_can_be_copied_and_changed() -> None:
    class Base(BaseModel):
        model_config = ConfigDict(extra="forbid", revalidate_instances="always")

        name: str = "a"

    class Sub(Base):
        count: int = 0

    class Holder(BaseModel):
        one: Sub = Sub()
        two: Base = Base()
        items: list[Sub] = [Sub(), Sub(count=1)]

    patch = (
        JsonPatch().move("/items/0", from_="/items/1").copy("/items/-", from_="/one")
    )
    patch.replace("/items/0/count", "5").add("/items/-", {"count": 2})
    result = patch.apply(Holder())
    assert [item.count for item in result.items] == [5, 0, 0, 2]


class Shape(BaseModel):
    """A recursive union with fields that have the names of core schema members."""

    kind: Literal["shape"] = "shape"
    metadata: Optional[Any] = None
    default: Union[Shape, Circle, None] = Field(default=None, discriminator="kind")
    ref: str = ""
    type: list[int] = []


class Circle(BaseModel):
    kind: Literal["circle"] = "circle"
    shapes: list[Shape] = []


Shape.model_rebuild()


def test_model_with_fields_named_like_core_schema_members() -> None:
    patch = JsonPatch().replace("/ref", "a").replace("/default", {"kind": "circle"})
    patch.add("/type/-", "1")
    result = patch.apply(Shape())
    assert result == Shape(ref="a", default=Circle(), type=[1])


class Node(BaseModel):
    name: str = ""
    count: int = Field(default=0, ge=0)
    children: list[Node] = []
    by_name: dict[str, Node] = {}


@pytest.mark.parametrize("target", ("/children/1", "/by_name/b"))
def test_copy_of_a_changed_model_is_validated(target: str) -> None:
    doc = Node(children=[Node(name="a")])
    result = (
        JsonPatch()
        .replace("/children/0/count", "5")
        .copy(target, from_="/children/0")
        .apply(doc)
    )
    copied = result.children[1] if target[1] == "c" else result.by_name["b"]
    assert copied == result.children[0] == Node(name="a", count=5)
    with pytest.raises(JsonPatchValidationError):
        (
            JsonPatch()
            .replace("/children/0/count", -5)
            .copy(target, from_="/children/0")
            .replace("/children/0/count", 2)
            .apply(doc)
        )


def test_copy_of_a_changed_model_to_the_whole_document_is_validated() -> None:
    doc = Node(children=[Node(name="a")])
    patch = JsonPatch().replace("/children/0/count", "x").copy("", from_="/children/0")
    with pytest.raises(JsonPatchValidationError):
        patch.apply(doc)


def test_copy_of_a_changed_list_is_validated() -> None:
    doc = Node(children=[Node(children=[Node()])])
    result = (
        JsonPatch()
        .add("/children/0/children/-", {"name": "b"})
        .copy("/children/-", from_="/children/0")
        .apply(doc)
    )
    assert result.children[1].children == [Node(), Node(name="b")]


def test_test_operation_on_a_root_model() -> None:
    class Times(RootModel[list[timedelta]]):
        model_config = ConfigDict(ser_json_timedelta="float")

    times = Times([timedelta(seconds=90), timedelta(seconds=60)])
    JsonPatch().test("/0", 90.0).test("", [90.0, 60.0]).apply(times)
    JsonPatch().remove("/1").test("/0", 90.0).test("", [90.0]).apply(times)


class AnyParts(BaseModel):
    spec: dict[str, Any] = {}
    x: Any = None
    data: Union[list[int], dict[str, int]] = []


@pytest.mark.parametrize(
    "patch",
    (
        JsonPatch().add("/spec/x/-", 2).replace("/spec/x", {"a": 1}),
        JsonPatch().remove("/spec/x/0").remove("/spec/x").add("/spec/x", {"a": 1}),
        JsonPatch().add("/spec/x/0", 2).replace("/spec", {"x": {"a": 1}}),
    ),
)
def test_test_operation_after_a_list_became_an_object(patch: JsonPatch) -> None:
    doc = AnyParts(spec={"x": [1]})
    patch.test("/spec/x/a", 1).test("/spec/x", {"a": 1}).test("/spec", {"x": {"a": 1}})
    result = patch.test("", {"spec": {"x": {"a": 1}}, "x": None, "data": []}).apply(doc)
    assert result.spec == {"x": {"a": 1}}


def test_test_operation_after_an_object_moved_to_the_place_of_a_list() -> None:
    doc = AnyParts(x=[[1], {"a": 1}], data=[1])
    patch = JsonPatch().add("/x/0/-", 2).remove("/x/0").test("/x/0/a", 1)
    patch.test("/x", [{"a": 1}]).apply(doc)
    patch = JsonPatch().add("/data/-", 2).replace("/data", {"key": 3, "0": 4})
    patch.test("/data/key", 3).test("/data/0", 4).apply(doc)


def test_test_operation_with_keys_that_are_not_strings() -> None:
    class Keys(BaseModel):
        keys: dict[int, Container] = {}

    doc = Keys(keys={1: Container(name="a")})
    expected = {"1": {"name": "a", "image": "busybox"}}
    JsonPatch().test("/keys", expected).apply(doc)
    JsonPatch().test("", {"keys": expected}).apply(doc)
    JsonPatch().test("", {"1": expected["1"]}).apply({1: Container(name="a")})
    patch = JsonPatch().replace("/x/name", "b")
    patch.test("", {**expected, "x": {"name": "b", "image": "busybox"}})
    patch.apply({1: Container(name="a"), "x": Container(name="a")})
    # The value of the patch is the one that stays.
    numbers: Any = create_model("Numbers", numbers=(dict[int, str], {}))
    patch = JsonPatch().add("/numbers/1", "b").test("/numbers", {"1": "b"})
    result: Any = patch.apply(numbers(numbers={1: "a"}))
    assert result.numbers == {1: "b"}
    document = {1: 0, "1": 2, "x": Container(name="a")}
    patch = JsonPatch().replace("/x/name", "b")
    patch.test("", {"1": 2, "x": {"name": "b", "image": "busybox"}}).apply(document)


def test_model_removed_by_a_later_operation_is_not_validated() -> None:
    doc = {"spec": Spec(), "other": 1}
    result = JsonPatch().replace("/spec/replicas", -1).remove("/spec").apply(doc)
    assert result == {"other": 1}


def test_model_test_operation_compares_the_json_form() -> None:
    spec = Spec(nodeName="n1", started=datetime(2026, 1, 1, tzinfo=timezone.utc))
    JsonPatch().test("/started", "2026-01-01T00:00:00Z").apply(spec)
    JsonPatch().test("", spec.model_dump(mode="json", by_alias=True)).apply(spec)


def test_model_replaced_as_a_whole_keeps_its_class() -> None:
    result = JsonPatch().replace("", {"name": "db"}).apply(Pod(name="web"))
    assert result == Pod(name="db")
    with pytest.raises(JsonPatchValidationError):
        JsonPatch().replace("", {}).apply(Pod(name="web"))


def test_root_model() -> None:
    result = JsonPatch().add("/0", {"name": "a"}).apply(Items([Container(name="b")]))
    assert isinstance(result, Items)
    # Not `result == Items(...)`: on pydantic 2.0 a deep copy of a RootModel is not equal
    # to the original.
    assert result.root == [Container(name="a"), Container(name="b")]


def test_frozen_model_is_rejected() -> None:
    doc = Frozen(labels={"a": "b"})
    with pytest.raises(JsonPatchError):
        JsonPatch().add("/labels/c", "d").apply(doc)
    assert doc == Frozen(labels={"a": "b"})

    class FrozenValues(BaseModel):
        model_config = ConfigDict(frozen=True, validate_assignment=True)

        values: dict[str, Base64Bytes] = {}

    for path in ("/values/v", "/values"):
        # Not because of the values.
        with pytest.raises(JsonPatchError, match="frozen"):
            JsonPatch().add(path, {}).apply(FrozenValues(values={"u": "YWRtaW4="}))
    # As a whole it can be replaced.
    assert JsonPatch().replace("", {"labels": {}}).apply(doc) == Frozen()
    result = JsonPatch().replace("/f", {"labels": {}}).apply({"f": doc})
    assert result == {"f": {"labels": {}}}


def test_array_index_follows_the_pointer_rules_in_the_checks() -> None:
    # "\u0661" is an Arabic-Indic one: a decimal digit, but no array index in a
    # JSON Pointer. The frozen check walks as `resolve` does, so the operation fails
    # on the token, not on the frozen item it would be read as.
    class Item(BaseModel):
        x: int = Field(default=0, frozen=True)

    class Items(BaseModel):
        items: list[Item] = []

    with pytest.raises(JsonPatchError) as exc_info:
        JsonPatch().replace("/items/\u0661/x", 1).apply(Items(items=[Item(), Item()]))
    assert isinstance(exc_info.value.__cause__, InvalidTokenError)


def test_value_of_a_frozen_field_can_be_copied() -> None:
    class Partly(BaseModel):
        value: bytes = Field(default=b"", frozen=True)
        other: bytes = b""

    assert JsonPatch().copy("/other", from_="/value").apply(
        Partly(value=b"admin")
    ) == Partly(value=b"admin", other=b"admin")
