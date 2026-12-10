"""`apply` on models: it patches their JSON form, then validates the result."""

from __future__ import annotations

import datetime
import decimal
import sys
from typing import Annotated, Any, Literal, Optional, Union

import pytest
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    RootModel,
    SecretStr,
    model_validator,
)
from pydantic_core import to_jsonable_python

from pydantic_jsonpatcher import (
    JsonPatch,
    JsonPatchError,
    JsonPatchRoundTripError,
    JsonPatchValidationError,
    _apply,
)


class Container(BaseModel):
    name: str
    image: str = "busybox"


class Spec(BaseModel):
    replicas: int = 1
    containers: list[Container] = []
    labels: dict[str, str] = {}


class Pod(BaseModel):
    name: str
    spec: Spec = Spec()


# --- The JSON form --------------------------------------------------------------


def test_document_that_is_not_a_model_gives_json() -> None:
    result = JsonPatch().add("/s/containers/-", {"name": "app"}).apply({"s": Spec()})
    # Plain JSON in and out: nothing validates the object added.
    assert result == {
        "s": {"replicas": 1, "containers": [{"name": "app"}], "labels": {}}
    }


def test_remove_gives_the_default_or_fails_validation() -> None:
    assert JsonPatch().remove("/replicas").apply(Spec(replicas=3)).replicas == 1
    with pytest.raises(JsonPatchValidationError):
        JsonPatch().remove("/name").apply(Pod(name="web"))


def test_model_validators_see_the_whole_result() -> None:
    seen: list[int] = []

    class Outer(BaseModel):
        spec: Spec = Spec()

        @model_validator(mode="after")
        def _see(self) -> Outer:
            seen.append(self.spec.replicas)
            return self

    JsonPatch().replace("/spec/replicas", 5).apply(Outer())
    assert seen[-1] == 5


def test_json_objects_use_the_validation_alias() -> None:
    class Aliased(BaseModel):
        model_config = ConfigDict(populate_by_name=True)

        node_name: Optional[str] = Field(default=None, alias="nodeName")

    assert JsonPatch().replace("/nodeName", "x").apply(Aliased()).node_name == "x"
    with pytest.raises(JsonPatchError):
        JsonPatch().replace("/node_name", "x").apply(Aliased())


def test_private_attributes_have_their_defaults() -> None:
    class Cached(BaseModel):
        value: int = 0
        _cache: Any = PrivateAttr(default=None)

    doc = Cached()
    doc._cache = "warm"
    assert JsonPatch().replace("/value", 1).apply(doc)._cache is None


# --- What doesn't survive the JSON form -------------------------------------------


class SerializedOnly(BaseModel):
    name: Optional[str] = Field(default=None, serialization_alias="nodeName")


class Secret(BaseModel):
    password: SecretStr


class Excluded(BaseModel):
    shown: int = 0
    hidden: int = Field(default=0, exclude=True)


class AnyField(BaseModel):
    value: Any = None


class SameShapeA(BaseModel):
    a: int = 0


class SameShapeB(BaseModel):
    a: int = 0


class SameShape(BaseModel):
    value: Union[SameShapeA, SameShapeB] = SameShapeA()


class Opaque:
    pass


class Arbitrary(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    value: Opaque


@pytest.mark.parametrize(
    "document",
    [
        SerializedOnly(name="n1"),
        Secret(password=SecretStr("hunter2")),
        Excluded(hidden=1),
        AnyField(value=Container(name="a")),
        SameShape(value=SameShapeB()),
        Arbitrary(value=Opaque()),
    ],
    ids=lambda d: type(d).__name__,
)
def test_model_that_does_not_survive_its_json_form_is_rejected(
    document: BaseModel,
) -> None:
    with pytest.raises(JsonPatchRoundTripError):
        JsonPatch().apply(document)


def test_field_that_is_dumped_under_a_name_validation_ignores_is_not_changed() -> None:
    class Outer(BaseModel):
        a: SerializedOnly = SerializedOnly()

    with pytest.raises(JsonPatchError, match="doesn't accept"):
        JsonPatch().replace("/a/nodeName", "x").apply(Outer())
    # As a whole it is validated, by the names validation reads.
    assert JsonPatch().replace("/a", {"name": "x"}).apply(Outer()).a.name == "x"


def test_model_value_that_validates_to_another_member_is_rejected() -> None:
    with pytest.raises(JsonPatchValidationError, match="SameShapeB") as exc_info:
        JsonPatch().replace("/value", SameShapeB()).apply_with_changes(SameShape())
    assert exc_info.value.applied is not None
    assert len(exc_info.value.applied) == 1


# --- model_fields_set -------------------------------------------------------------


def test_fields_set_are_those_of_the_document_and_the_patch() -> None:
    pod = Pod(name="web", spec=Spec(labels={"a": "b"}))
    result = JsonPatch().add("/spec/containers/-", {"name": "app"}).apply(pod)
    assert result.model_fields_set == {"name", "spec"}
    assert result.spec.model_fields_set == {"labels", "containers"}
    assert result.spec.containers[0].model_fields_set == {"name"}


def test_unchanged_models_keep_their_fields_set() -> None:
    pod = Pod(name="web", spec=Spec(containers=[Container(name="a")]))
    result = JsonPatch().replace("/name", "db").apply(pod)
    assert result.spec.model_fields_set == {"containers"}
    assert result.spec.containers[0].model_fields_set == {"name"}
    assert result.model_dump(exclude_unset=True) == pod.model_copy(
        update={"name": "db"}
    ).model_dump(exclude_unset=True)


def test_moved_models_keep_their_fields_set() -> None:
    spec = Spec(containers=[Container(name="a"), Container(name="b", image="x")])
    result = JsonPatch().move("/containers/0", from_="/containers/1").apply(spec)
    assert [c.model_fields_set for c in result.containers] == [
        {"name", "image"},
        {"name"},
    ]


def test_models_given_in_the_patch_keep_their_fields_set() -> None:
    result = JsonPatch().replace("/spec", Spec(replicas=2)).apply(Pod(name="web"))
    assert result.spec.model_fields_set == {"replicas"}


# --- Frozen -----------------------------------------------------------------------


class Metadata(BaseModel):
    uid: str = Field(default="", frozen=True)
    labels: dict[str, str] = {}


class Locked(BaseModel):
    model_config = ConfigDict(frozen=True)

    kind: Literal["locked"] = "locked"
    a: dict[str, str] = {}


class Open(BaseModel):
    kind: Literal["open"] = "open"
    a: dict[str, str] = {}


class Resource(BaseModel):
    metadata: Metadata = Metadata(uid="u1")
    locked: Locked = Locked()
    items: list[Locked] = []
    either: Union[Open, Locked] = Open()
    tagged: Annotated[Union[Open, Locked], Field(discriminator="kind")] = Open()
    mixed: list[Union[Open, Locked]] = []


@pytest.mark.parametrize(
    "patch",
    [
        JsonPatch().replace("/metadata/uid", "u2"),
        JsonPatch().add("/locked/a/x", "1"),
        JsonPatch().move("/metadata/labels/uid", from_="/metadata/uid"),
        JsonPatch().add("/items/-", {}).add("/items/0/a/x", "1"),
    ],
    ids=["frozen field", "frozen model", "move from frozen", "new frozen item"],
)
def test_change_under_a_frozen_binding_is_rejected(patch: JsonPatch) -> None:
    with pytest.raises(JsonPatchError, match="frozen"):
        patch.apply(Resource())


@pytest.mark.parametrize(
    "patch",
    [
        JsonPatch().add("/metadata/labels/x", "1"),
        JsonPatch().replace("/metadata", {"uid": "u2"}),
        JsonPatch().replace("/locked", {"a": {"x": "1"}}),
        JsonPatch().copy("/metadata/labels/uid", from_="/metadata/uid"),
        JsonPatch().add("/items/-", {}).remove("/items/0"),
        JsonPatch().test("/metadata/uid", "u1"),
    ],
    ids=["beside", "parent whole", "frozen whole", "copy", "list", "test"],
)
def test_change_beside_or_of_a_whole_frozen_value_is_allowed(patch: JsonPatch) -> None:
    patch.apply(Resource())


def test_frozen_root_model_is_rejected() -> None:
    class Names(RootModel[list[str]]):
        model_config = ConfigDict(frozen=True)

    class Holder(BaseModel):
        names: Names = Names([])

    with pytest.raises(JsonPatchError, match="frozen"):
        JsonPatch().add("/names/-", "a").apply(Holder())
    assert JsonPatch().replace("/names", ["a"]).apply(Holder()).names.root == ["a"]


_UNIONS = ["either", "tagged"]


@pytest.mark.parametrize("field", _UNIONS)
def test_union_uses_the_class_of_the_value(field: str) -> None:
    edit = JsonPatch().add(f"/{field}/a/x", "1")
    assert getattr(edit.apply(Resource(**{field: Open()})), field).a == {"x": "1"}
    with pytest.raises(JsonPatchError, match="frozen"):
        edit.apply(Resource(**{field: Locked()}))


def _open_to_locked(field: str, value: Any) -> JsonPatch:
    return JsonPatch().replace(f"/{field}", value).add(f"/{field}/a/x", "1")


@pytest.mark.parametrize("field", _UNIONS)
@pytest.mark.parametrize("value", [{"kind": "locked", "a": {}}, Locked()])
def test_union_replaced_by_a_frozen_member_is_frozen_after(
    field: str, value: Any
) -> None:
    # An earlier operation replaces an Open with a Locked: a later one can't edit it.
    with pytest.raises(JsonPatchError, match="frozen") as error:
        _open_to_locked(field, value).apply(Resource(**{field: Open()}))
    assert error.value.index == 1


@pytest.mark.parametrize("field", _UNIONS)
@pytest.mark.parametrize("value", [{"kind": "open", "a": {}}, Open()])
def test_union_replaced_by_a_member_that_is_not_frozen_can_be_changed_after(
    field: str, value: Any
) -> None:
    # An earlier operation replaces a Locked with an Open: a later one can edit it.
    result = _open_to_locked(field, value).apply(Resource(**{field: Locked()}))
    assert getattr(result, field) == Open(a={"x": "1"})


def test_union_items_keep_their_class_when_they_move() -> None:
    doc = Resource(mixed=[Locked()])
    insert = JsonPatch().add("/mixed/0", {"kind": "open", "a": {}})
    assert insert.add("/mixed/0/a/x", "1").apply(doc).mixed[0] == Open(a={"x": "1"})
    with pytest.raises(JsonPatchError, match="frozen"):
        JsonPatch().add("/mixed/0", {"kind": "open", "a": {}}).add(
            "/mixed/1/a/x", "1"
        ).apply(doc)
    with pytest.raises(JsonPatchError, match="frozen"):
        JsonPatch().move("/mixed/0", from_="/mixed/1").add("/mixed/0/a/x", "1").apply(
            Resource(mixed=[Open(), Locked()])
        )


def test_union_value_without_a_class_yet_is_frozen_if_a_member_is() -> None:
    # The discriminator is added later: when the edit runs, the class isn't known.
    patch = (
        JsonPatch()
        .replace("/tagged", {"a": {}})
        .add("/tagged/a/x", "1")
        .add("/tagged/kind", "open")
    )
    with pytest.raises(JsonPatchError, match="isn't known"):
        patch.apply(Resource())


def test_member_that_validation_would_drop_is_rejected() -> None:
    with pytest.raises(JsonPatchError, match="has no field 'undeclared'"):
        JsonPatch().add("/undeclared", 1).apply(Spec())

    class Open(BaseModel):
        model_config = ConfigDict(extra="allow")

    assert JsonPatch().add("/undeclared", 1).apply(Open()).model_extra == {
        "undeclared": 1
    }


# --- Values of the patch ------------------------------------------------------------


class Holder(BaseModel):
    value: Any = None
    items: list[Any] = []


class RequiredSerializedOnly(BaseModel):
    x: int = Field(serialization_alias="X")


@pytest.mark.parametrize(
    "value",
    [
        Secret(password=SecretStr("hunter2")),
        SecretStr("hunter2"),
        SerializedOnly(name="n1"),
        Excluded(hidden=1),
        {"nested": [Secret(password=SecretStr("hunter2"))]},
        (Excluded(hidden=1),),
    ],
    ids=["model", "bare", "serialization-alias", "excluded", "nested", "tuple"],
)
@pytest.mark.parametrize("document", [Holder(), {"value": None}], ids=["model", "json"])
def test_value_of_the_patch_that_does_not_survive_its_json_form_is_rejected(
    value: Any, document: Any
) -> None:
    patch = JsonPatch().replace("/value", 1).replace("/value", value)
    with pytest.raises(JsonPatchError, match="doesn't survive its JSON form") as exc:
        patch.apply_with_changes(document)
    assert exc.value.index == 1
    assert exc.value.applied is not None
    assert [c.index for c in exc.value.applied] == [0]


@pytest.mark.parametrize(
    "value",
    [
        Container(name="a"),
        Spec(labels={"a": "b"}),
        [Container(name="a"), {"plain": 1}],
        {"k": (1, "two", None, 3.5, True)},
    ],
    ids=["model", "nested-model", "list", "plain"],
)
def test_value_of_the_patch_that_survives_its_json_form_is_written(value: Any) -> None:
    result = JsonPatch().replace("/value", value).apply(Holder())
    assert result.value == to_jsonable_python(value, by_alias=True)


def test_values_of_other_types_are_written_in_json_form() -> None:
    when = datetime.datetime(2026, 1, 2, 3, 4, 5, tzinfo=datetime.timezone.utc)
    patch = (
        JsonPatch()
        .add("/when", when)
        .add("/amount", decimal.Decimal("1.5"))
        .add("/tags", frozenset({"a"}))
    )
    assert patch.apply({}) == {
        "when": "2026-01-02T03:04:05Z",
        "amount": "1.5",
        "tags": ["a"],
    }


def test_model_whose_json_form_does_not_validate_is_rejected() -> None:
    with pytest.raises(JsonPatchRoundTripError, match="RequiredSerializedOnly"):
        JsonPatch().replace("/X", 2).apply(RequiredSerializedOnly(x=1))


def test_any_field_of_the_result_has_no_tags() -> None:
    result = (
        JsonPatch()
        .replace("/value", [Container(name="a")])
        .add("/items/-", Spec())
        .apply(Holder())
    )
    assert type(result.value[0]) is dict
    assert type(result.items[0]) is dict
    assert type(result.items[0]["containers"]) is list


def test_result_of_a_json_document_has_no_tags() -> None:
    result = JsonPatch().add("/x", [Container(name="a")]).add("/y", Spec()).apply({})
    assert type(result["x"][0]) is dict
    assert type(result["y"]) is dict
    assert type(result["y"]["containers"]) is list


# --- Classes after the patch --------------------------------------------------------


class Cat(BaseModel):
    kind: Literal["cat"] = "cat"
    name: str = ""


class Dog(BaseModel):
    kind: Literal["dog"] = "dog"
    name: str = ""


class Owner(BaseModel):
    pet: Annotated[Union[Cat, Dog], Field(discriminator="kind")] = Cat()


class Small(BaseModel):
    model_config = ConfigDict(extra="forbid")

    x: int = 0


class Large(BaseModel):
    x: int = 0
    y: int = 0


class EitherOne(BaseModel):
    u: Union[Small, Large] = Small()


class TwoOfAKind(BaseModel):
    a: SameShapeA = SameShapeA()
    b: SameShapeB = SameShapeB()
    small: Small = Small()
    large: Large = Large()


class Loose(BaseModel):
    data: dict[str, Any] = {}


def test_a_changed_discriminator_changes_the_class() -> None:
    result = JsonPatch().replace("/pet/kind", "dog").apply(Owner(pet=Cat(name="a")))
    assert result.pet == Dog(name="a")


def test_a_model_that_the_patch_changes_is_validated_as_what_it_is_now() -> None:
    result = JsonPatch().remove("/u/y").apply(EitherOne(u=Large(y=1)))
    assert type(result.u) is Small


@pytest.mark.parametrize("op", ["copy", "move"])
@pytest.mark.parametrize(
    ("from_", "path", "check"),
    [
        ("/a", "/b", lambda r: type(r.b) is SameShapeB),
        ("/small", "/large", lambda r: r.large == Large()),
    ],
    ids=["same-shape", "other-shape"],
)
def test_copied_or_moved_json_is_validated_as_what_is_declared_there(
    op: str, from_: str, path: str, check: Any
) -> None:
    if op == "copy":
        patch = JsonPatch().copy(path, from_=from_)
    else:
        patch = JsonPatch().move(path, from_=from_).add(from_, {})
    assert check(patch.apply(TwoOfAKind()))


def test_a_model_value_under_any_gives_its_json() -> None:
    result = JsonPatch().add("/data/c", Container(name="a")).apply(Loose())
    assert result.data == {"c": {"name": "a", "image": "busybox"}}


# --- Caches -------------------------------------------------------------------------


@pytest.mark.skipif(sys.version_info < (3, 12), reason="PEP 695 aliases")
def test_may_hold_models_does_not_depend_on_what_was_asked_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    namespace: dict[str, Any] = {"Small": Small}
    exec("type J = list[dict[str, J]] | Small", namespace)  # noqa: S102
    alias = namespace["J"]
    inner = dict[str, alias]  # type: ignore[valid-type]
    monkeypatch.setattr(_apply, "_MAY_HOLD_MODELS", {})
    assert _apply._may_hold_models(alias)
    assert _apply._may_hold_models(inner)
    monkeypatch.setattr(_apply, "_MAY_HOLD_MODELS", {})
    assert _apply._may_hold_models(inner)
    assert _apply._may_hold_models(alias)
