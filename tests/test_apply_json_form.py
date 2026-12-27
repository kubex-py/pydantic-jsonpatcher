"""`apply` on models: it patches their JSON form, then validates the result."""

from __future__ import annotations

import copy
import datetime
import decimal
import enum
import math
import sys
from typing import Annotated, Any, Callable, Literal, Optional, Union

import pydantic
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


# --- Several operations on one model --------------------------------------------------


class Named(BaseModel):
    name: str
    x: int = 0


class FrozenFirst(BaseModel):
    f: int = Field(0, frozen=True)
    y: int = 0


class Pair(BaseModel):
    x: int
    y: int


class FrozenPair(BaseModel):
    model_config = ConfigDict(frozen=True)

    z: int


class Single(BaseModel):
    x: int


class NamedOrFrozen(BaseModel):
    u: Union[Named, FrozenFirst]


class PairOrFrozen(BaseModel):
    u: Union[Pair, FrozenPair]


class PairOrSingle(BaseModel):
    u: Union[Pair, Single]


@pytest.mark.parametrize(
    ("document", "patch", "expected"),
    [
        (
            NamedOrFrozen(u=Named(name="a")),
            JsonPatch().remove("/u/name").add("/u/name", "b"),
            Named(name="b"),
        ),
        (
            PairOrFrozen(u=Pair(x=1, y=1)),
            JsonPatch().remove("/u/y").add("/u/y", 2),
            Pair(x=1, y=2),
        ),
        (
            PairOrSingle(u=Pair(x=1, y=1)),
            JsonPatch().remove("/u/y").add("/u/y", 3),
            Pair(x=1, y=3),
        ),
        (
            PairOrSingle(u=Pair(x=1, y=1)),
            JsonPatch().remove("/u/y").copy("/u/y", from_="/u/x"),
            Pair(x=1, y=1),
        ),
    ],
    ids=["re-add", "re-add-frozen-member", "re-add-smaller-member", "copy-back"],
)
def test_a_model_keeps_its_class_between_operations(
    document: BaseModel, patch: JsonPatch, expected: BaseModel
) -> None:
    assert patch.apply(document).u == expected  # type: ignore[attr-defined]


class FrozenField(BaseModel):
    model_config = ConfigDict(extra="forbid")

    f: int = Field(0, frozen=True)
    g: int = 0


class Forbidding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    a: int = 0


class EitherRoot(RootModel[Union[Forbidding, FrozenField]]):
    pass


class HoldsRoot(BaseModel):
    r: EitherRoot = EitherRoot(Forbidding())


@pytest.mark.parametrize(
    ("document", "patch"),
    [
        (EitherRoot(FrozenField()), JsonPatch().replace("/f", 9)),
        (EitherRoot(FrozenField()), JsonPatch().replace("/g", 2).replace("/f", 9)),
        (
            HoldsRoot(r=EitherRoot(FrozenField())),
            JsonPatch().replace("/r/g", 2).replace("/r/f", 9),
        ),
        (HoldsRoot(), JsonPatch().replace("/r", {"f": 1, "g": 1}).replace("/r/f", 9)),
    ],
    ids=["once", "after-a-write", "nested", "added-json"],
)
def test_frozen_field_of_a_root_model_of_a_union_is_not_changed(
    document: BaseModel, patch: JsonPatch
) -> None:
    with pytest.raises(JsonPatchError, match="frozen"):
        patch.apply(document)


class CatToy(BaseModel):
    n: int = 0


class DogToy(BaseModel):
    n: int = 0


class ToyCat(BaseModel):
    kind: Literal["cat"] = "cat"
    toy: CatToy = CatToy()


class ToyDog(BaseModel):
    kind: Literal["dog"] = "dog"
    toy: DogToy = DogToy()
    licence: str = Field("", frozen=True)


class ToyOwner(BaseModel):
    pet: Annotated[Union[ToyCat, ToyDog], Field(discriminator="kind")] = ToyCat()


def test_models_in_a_model_whose_class_changes_are_validated_as_declared() -> None:
    result = JsonPatch().replace("/pet/kind", "dog").apply(ToyOwner())
    assert result.pet == ToyDog()
    assert type(result.pet.toy) is DogToy


def test_a_changed_discriminator_decides_the_class_for_later_operations() -> None:
    patch = JsonPatch().replace("/pet/kind", "dog").replace("/pet/licence", "x")
    with pytest.raises(JsonPatchError, match="frozen"):
        patch.apply(ToyOwner())


class DictOrModel(BaseModel):
    u: Union[dict[str, Any], Small, None] = None


def test_a_model_value_that_validates_to_a_dict_is_rejected() -> None:
    with pytest.raises(JsonPatchValidationError, match="Small"):
        JsonPatch().replace("/u", Small(x=1)).apply(DictOrModel())
    assert JsonPatch().replace("/u", {"x": 1}).apply(DictOrModel()).u == {"x": 1}


def test_a_model_value_of_another_class_is_rejected() -> None:
    with pytest.raises(JsonPatchValidationError, match="Small"):
        JsonPatch().replace("/large", Small(x=1)).apply(TwoOfAKind())
    assert JsonPatch().replace("/large", {"x": 1}).apply(TwoOfAKind()).large == Large(
        x=1
    )


class MyStr(str):
    pass


class MyInt(int):
    pass


class MyDateTime(datetime.datetime):
    pass


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (MyStr("x"), "x"),
        ([MyStr("y")], ["y"]),
        (MyInt(3), 3),
        (2.5, 2.5),
        (
            MyDateTime(2026, 1, 2, tzinfo=datetime.timezone.utc),
            "2026-01-02T00:00:00Z",
        ),
    ],
    ids=["str", "in-a-list", "int", "float", "datetime"],
)
def test_values_of_subclasses_of_json_types_are_written(
    value: Any, expected: Any
) -> None:
    assert JsonPatch().add("/x", value).apply({}) == {"x": expected}


# --- Discriminators after a change ----------------------------------------------------


class FreeCat(BaseModel):
    kind: Literal["cat"] = "cat"
    name: int = 0


class FrozenNameDog(BaseModel):
    kind: Literal["dog"] = "dog"
    name: int = Field(0, frozen=True)
    bark: str = ""


class FrozenNameCat(BaseModel):
    kind: Literal["cat"] = "cat"
    name: int = Field(0, frozen=True)


class FreeDog(BaseModel):
    kind: Literal["dog"] = "dog"
    name: int = 0


Pet = Annotated[Union[FreeCat, FrozenNameDog], Field(discriminator="kind")]
OtherPet = Annotated[Union[FrozenNameCat, FreeDog], Field(discriminator="kind")]


class PetRoot(RootModel[Pet]):
    pass


class OtherPetRoot(RootModel[OtherPet]):
    pass


# pydantic 2.0.0 can't build a model with a field of a RootModel of a discriminated
# union (TypeError: `discriminator` can only be used with `Union` type ...); 2.0.1 can.
HOLDS_DISCRIMINATED_ROOT = pydantic.VERSION != "2.0"
needs_held_discriminated_root = pytest.mark.skipif(
    not HOLDS_DISCRIMINATED_ROOT,
    reason="pydantic 2.0.0 can't hold a RootModel of a discriminated union",
)


@pytest.mark.parametrize(
    ("make", "prefix"),
    [
        pytest.param(lambda: PetRoot(FreeCat()), "", id="root"),
        pytest.param(
            lambda: pydantic.create_model(
                "HoldsPetRoot", r=(PetRoot, PetRoot(FreeCat()))
            )(),
            "/r",
            id="nested",
            marks=needs_held_discriminated_root,
        ),
    ],
)
def test_a_changed_discriminator_of_a_root_model_decides_for_later_operations(
    make: Callable[[], BaseModel], prefix: str
) -> None:
    document = make()
    switch = JsonPatch().replace(f"{prefix}/kind", "dog")
    with pytest.raises(JsonPatchError, match="frozen"):
        copy.deepcopy(switch).replace(f"{prefix}/name", 5).apply(document)
    result = copy.deepcopy(switch).add(f"{prefix}/bark", "x").apply(document)
    assert "bark" in result.model_dump_json()


def test_a_changed_discriminator_of_a_root_model_frees_what_the_old_member_froze() -> (
    None
):
    patch = JsonPatch().replace("/kind", "dog").replace("/name", 5)
    assert patch.apply(OtherPetRoot(FrozenNameCat())).root == FreeDog(name=5)


@pytest.mark.skipif(sys.version_info < (3, 12), reason="PEP 695 aliases")
def test_a_discriminator_behind_a_type_alias_decides_for_later_operations() -> None:
    namespace: dict[str, Any] = {
        "Annotated": Annotated,
        "Union": Union,
        "Field": Field,
        "FreeCat": FreeCat,
        "FrozenNameDog": FrozenNameDog,
    }
    exec(  # noqa: S102
        'type P = Annotated[Union[FreeCat, FrozenNameDog], Field(discriminator="kind")]',
        namespace,
    )

    alias: Any = namespace["P"]
    holds_alias: Any = pydantic.create_model("HoldsAlias", pet=(alias, FreeCat()))

    with pytest.raises(JsonPatchError, match="frozen"):
        JsonPatch().replace("/pet/kind", "dog").replace("/pet/name", 5).apply(
            holds_alias()
        )
    result: Any = (
        JsonPatch()
        .replace("/pet/kind", "dog")
        .add("/pet/bark", "x")
        .apply(holds_alias())
    )
    assert result.pet == FrozenNameDog(bark="x")


def test_a_callable_discriminator_decides_for_later_operations() -> None:
    discriminator_class = getattr(pydantic, "Discriminator", None)
    if discriminator_class is None:
        pytest.skip("pydantic < 2.5 has no Discriminator")

    def kind(value: Any) -> str:
        return str(value["kind"] if isinstance(value, dict) else value.kind)

    class HoldsCallable(BaseModel):
        pet: Annotated[
            Union[
                Annotated[FreeCat, pydantic.Tag("cat")],
                Annotated[FrozenNameDog, pydantic.Tag("dog")],
            ],
            discriminator_class(kind),
        ] = FreeCat()

    with pytest.raises(JsonPatchError, match="frozen"):
        JsonPatch().replace("/pet/kind", "dog").replace("/pet/name", 5).apply(
            HoldsCallable()
        )
    result = (
        JsonPatch()
        .replace("/pet/kind", "dog")
        .add("/pet/bark", "x")
        .apply(HoldsCallable())
    )
    assert result.pet == FrozenNameDog(bark="x")


class FreeToy(BaseModel):
    n: int = 0


class FrozenToy(BaseModel):
    n: int = Field(0, frozen=True)
    bone: int = 0


class CatWithToy(BaseModel):
    kind: Literal["cat"] = "cat"
    toy: FreeToy = FreeToy()


class DogWithToy(BaseModel):
    kind: Literal["dog"] = "dog"
    toy: Union[FrozenToy, FreeToy, None] = FrozenToy()


class ToyPetOwner(BaseModel):
    pet: Annotated[Union[CatWithToy, DogWithToy], Field(discriminator="kind")] = (
        CatWithToy()
    )


def test_models_in_a_model_whose_class_changed_are_checked_as_declared_there() -> None:
    switch = JsonPatch().replace("/pet/kind", "dog")
    with pytest.raises(JsonPatchError, match="frozen"):
        copy.deepcopy(switch).replace("/pet/toy/n", 5).apply(ToyPetOwner())
    result = copy.deepcopy(switch).add("/pet/toy/bone", 3).apply(ToyPetOwner())
    assert result.pet.toy == FrozenToy(bone=3)


@pytest.mark.parametrize("switch_first", [True, False], ids=["switch-first", "last"])
def test_model_values_keep_their_class_in_a_model_whose_class_changed(
    switch_first: bool,
) -> None:
    switch = JsonPatch().replace("/pet/kind", "dog")
    value = JsonPatch().replace("/pet/toy", FreeToy(n=1))
    patch = JsonPatch(
        root=[*switch.root, *value.root]
        if switch_first
        else [*value.root, *switch.root]
    )
    with pytest.raises(JsonPatchValidationError, match="FreeToy"):
        patch.apply(ToyPetOwner(pet=CatWithToy(toy=FreeToy(n=1))))


class OptionalPair(BaseModel):
    u: Optional[Union[Pair, Single]] = None


def test_json_a_value_added_keeps_its_class_between_operations() -> None:
    patch = JsonPatch().add("/u", {"x": 1, "y": 2}).remove("/u/y").add("/u/y", 3)
    assert patch.apply(OptionalPair()).u == Pair(x=1, y=3)


# --- Caches that grow ---------------------------------------------------------------


class FreePetRoot(
    RootModel[Annotated[Union[FreeCat, FreeDog], Field(discriminator="kind")]]
):
    pass


@needs_held_discriminated_root
def test_applying_again_adds_no_adapters() -> None:
    class Holds(BaseModel):
        pet: Annotated[Union[FreeCat, FreeDog], Field(discriminator="kind")] = FreeCat()
        r: FreePetRoot = FreePetRoot(FreeCat())

    def patch() -> JsonPatch:
        return (
            JsonPatch()
            .replace("/pet", {"name": 1})
            .add("/pet/kind", "dog")
            .replace("/r", {"name": 1})
            .add("/r/kind", "dog")
        )

    for _ in range(2):
        patch().apply(Holds())
    size = len(_apply._ADAPTERS)
    for _ in range(5):
        patch().apply(Holds())
    assert len(_apply._ADAPTERS) == size


# --- Types that compare equal -------------------------------------------------------


class Level(enum.IntEnum):
    LOW = 1


class Mood(str, enum.Enum):
    CALM = "calm"


class EnumsInAny(BaseModel):
    level: Any = Level.LOW
    mood: Any = Mood.CALM
    y: int = 0


class BoolAsInt(BaseModel):
    flag: Any = True
    y: int = 0

    @pydantic.field_serializer("flag")
    def _flag(self, flag: Any) -> Any:
        return int(flag)


@pytest.mark.parametrize(
    "document", [EnumsInAny(), BoolAsInt()], ids=["enum-in-any", "bool-as-int"]
)
def test_a_value_that_comes_back_as_another_type_is_rejected(document: Any) -> None:
    with pytest.raises(JsonPatchRoundTripError):
        JsonPatch().replace("/y", 1).apply(document)


def test_a_model_value_that_comes_back_as_another_type_is_rejected() -> None:
    class Holds(BaseModel):
        value: Any = None

    with pytest.raises(JsonPatchError, match="survive"):
        JsonPatch().replace("/value", EnumsInAny()).apply(Holds())


# --- A document that isn't a model ----------------------------------------------------


@pytest.mark.parametrize(
    "document",
    [{"pw": SecretStr("s")}, {"o": Opaque()}, [Opaque()]],
    ids=["secret", "opaque", "opaque-in-list"],
)
def test_a_json_document_that_does_not_survive_its_json_form_is_rejected(
    document: Any,
) -> None:
    with pytest.raises(JsonPatchRoundTripError):
        JsonPatch().apply(document)


# --- move -----------------------------------------------------------------------------


class LooseValue(BaseModel):
    kind: Literal["loose"] = "loose"
    value: int = 0


class LockedValue(BaseModel):
    kind: Literal["locked"] = "locked"
    value: int = Field(0, frozen=True)


class MixedItems(BaseModel):
    items: list[Union[int, LooseValue, LockedValue]] = []


def test_move_checks_its_destination_after_its_source_is_removed() -> None:
    document = MixedItems(items=[10, LooseValue(value=1), LockedValue(value=2)])
    with pytest.raises(JsonPatchError, match="frozen"):
        JsonPatch().move("/items/1/value", from_="/items/0").apply(document)
    # The other way round, the destination is the free one once the source is gone.
    document = MixedItems(items=[10, LockedValue(value=2), LooseValue(value=1)])
    result = JsonPatch().move("/items/1/value", from_="/items/0").apply(document)
    assert result.items == [LockedValue(value=2), LooseValue(value=10)]


class FrozenX(BaseModel):
    x: int = Field(0, frozen=True)
    y: int = 0


def test_move_to_the_same_location_changes_nothing() -> None:
    result = JsonPatch().move("/y", from_="/y").apply(FrozenX())
    assert result.model_fields_set == set()
    assert JsonPatch().move("/x", from_="/x").apply(FrozenX()) == FrozenX()


# --- model_fields_set when the class changes -------------------------------------------


class DefaultZero(BaseModel):
    x: int = 0
    y: int = 1


class DefaultFive(BaseModel):
    x: int = 5
    y: int = 1


class ZeroAndFive(BaseModel):
    a: DefaultZero = DefaultZero()
    b: Optional[DefaultFive] = None


@pytest.mark.parametrize(
    "patch",
    [
        JsonPatch().copy("/b", from_="/a"),
        # Written through, a model value of the patch is no longer pinned.
        JsonPatch().add("/b", DefaultZero(y=2)).replace("/b/y", 2),
    ],
    ids=["copy", "model-value-changed"],
)
def test_unset_fields_of_another_class_are_not_restored(patch: JsonPatch) -> None:
    result = patch.apply(ZeroAndFive(a=DefaultZero(y=2)))
    assert result.b == DefaultFive(x=0, y=2)
    again = ZeroAndFive.model_validate(result.model_dump(exclude_unset=True))
    assert again.b == result.b


class LooseZero(BaseModel):
    kind: Literal["loose"] = "loose"
    x: int = 0


class LockedNine(BaseModel):
    kind: Literal["locked"] = "locked"
    x: int = 9


class ZeroOrNine(BaseModel):
    item: Annotated[Union[LooseZero, LockedNine], Field(discriminator="kind")] = (
        LooseZero()
    )


def test_unset_fields_are_not_restored_after_a_discriminator_switch() -> None:
    result = JsonPatch().replace("/item/kind", "locked").apply(ZeroOrNine())
    assert result.item == LockedNine(x=0)
    again = ZeroOrNine.model_validate(result.model_dump(exclude_unset=True))
    assert again.item == result.item


class Item(BaseModel):
    id: int
    label: str = ""


class Sorted(BaseModel):
    items: list[Item] = []

    @pydantic.field_validator("items")
    @classmethod
    def _sort(cls, items: list[Item]) -> list[Item]:
        return sorted(items, key=lambda item: item.id)


def test_fields_set_follow_items_a_validator_reorders() -> None:
    document = Sorted(items=[Item(id=1), Item(id=2, label="keep")])
    result = JsonPatch().replace("/items/0/id", 3).apply(document)
    assert result.items == [Item(id=2, label="keep"), Item(id=3)]
    again = Sorted.model_validate(result.model_dump(exclude_unset=True))
    assert again == result


# --- Containers in unions ---------------------------------------------------------------


class FrozenInDict(BaseModel):
    x: int = Field(0, frozen=True)


class ListOrDict(BaseModel):
    item: Union[list[int], dict[str, FrozenInDict]] = []


def test_items_of_a_union_of_containers_are_those_of_the_json_shape() -> None:
    document = ListOrDict(item={"key": FrozenInDict(x=1)})
    with pytest.raises(JsonPatchError, match="frozen"):
        JsonPatch().replace("/item/key/x", 2).apply(document)


# --- Aliases --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("validation_alias", "accepted"),
    [
        ("data", True),
        (pydantic.AliasPath("data"), True),
        (pydantic.AliasChoices("data", pydantic.AliasPath("d", "v")), True),
        (pydantic.AliasChoices(pydantic.AliasPath("data", "v"), "data"), True),
        (pydantic.AliasPath("data", "value"), False),
        (pydantic.AliasChoices(pydantic.AliasPath("data", "v")), False),
    ],
    ids=["str", "path", "choices", "path-then-str", "into-it", "choices-into-it"],
)
def test_a_member_validation_reads_only_part_of_is_not_written(
    validation_alias: Any, accepted: bool
) -> None:
    holder: Any = pydantic.create_model(
        "DataCount",
        count=(
            int,
            Field(0, serialization_alias="data", validation_alias=validation_alias),
        ),
    )
    patch = JsonPatch().replace("/data", 5)
    if accepted:
        result: Any = patch.apply(holder())
        assert result.count == 5
    else:
        with pytest.raises(JsonPatchError, match="doesn't accept"):
            patch.apply(holder())


# --- Unions in unions ---------------------------------------------------------------


class LooseKind(BaseModel):
    kind: Literal["loose"] = "loose"
    x: int = 0


class LockedKind(BaseModel):
    kind: Literal["locked"] = "locked"
    x: int = Field(0, frozen=True)


def _pick(value: Any) -> str:
    return str(value["kind"] if isinstance(value, dict) else value.kind)


@pytest.mark.skipif(sys.version_info < (3, 12), reason="PEP 695 aliases")
def test_a_tagged_member_behind_a_type_alias_is_a_member() -> None:
    discriminator_class = getattr(pydantic, "Discriminator", None)
    if discriminator_class is None:
        pytest.skip("pydantic < 2.5 has no Discriminator")
    namespace: dict[str, Any] = {
        "Annotated": Annotated,
        "LockedKind": LockedKind,
        "Tag": pydantic.Tag,
    }
    exec('type LockedChoice = Annotated[LockedKind, Tag("locked")]', namespace)  # noqa: S102
    locked_choice: Any = namespace["LockedChoice"]
    item: Any = Annotated[
        Union[Annotated[LooseKind, pydantic.Tag("loose")], locked_choice],
        discriminator_class(_pick),
    ]
    holder: Any = pydantic.create_model("HoldsAliasMember", item=(item, LooseKind()))
    patch = JsonPatch().replace("/item/kind", "locked").replace("/item/x", 5)
    with pytest.raises(JsonPatchError, match="frozen"):
        patch.apply(holder())


class Left(BaseModel):
    kind: Literal["wrapped"] = "wrapped"
    sub: Literal["left"] = "left"
    x: int = 0


class Right(BaseModel):
    kind: Literal["wrapped"] = "wrapped"
    sub: Literal["right"] = "right"
    x: int = Field(0, frozen=True)


class Nested(BaseModel):
    item: Union[
        LooseKind, Annotated[Union[Left, Right], Field(discriminator="sub")]
    ] = Field(LooseKind(), discriminator="kind")


@pytest.mark.parametrize(
    ("document", "patch"),
    [
        (Nested(item=Right()), JsonPatch().replace("/item/x", 5)),
        (
            Nested(),
            JsonPatch()
            .replace("/item", {"kind": "wrapped", "sub": "right"})
            .add("/item/x", 5),
        ),
    ],
    ids=["document", "switched"],
)
def test_a_union_in_a_tagged_union_is_decided_by_its_own_discriminator(
    document: Nested, patch: JsonPatch
) -> None:
    with pytest.raises(JsonPatchError, match="frozen"):
        patch.apply(document)
    assert JsonPatch().replace("/item/x", 5).apply(Nested(item=Left())).item == Left(
        x=5
    )


class PlainB(BaseModel):
    kind: Literal["b"] = "b"
    x: int = 0


class PlainC(BaseModel):
    kind: Literal["c"] = "c"
    x: int = Field(0, frozen=True)


class NestedPlain(BaseModel):
    item: Annotated[
        Union[LooseKind, Annotated[Union[PlainB, PlainC], Field(description="b or c")]],
        Field(discriminator="kind"),
    ] = PlainB()


def test_a_plain_union_in_a_tagged_union_is_decided_by_the_outer_discriminator() -> (
    None
):
    patch = JsonPatch().replace("/item/kind", "c").replace("/item/x", 5)
    with pytest.raises(JsonPatchError, match="frozen"):
        patch.apply(NestedPlain(item=PlainB(x=1)))
    result = JsonPatch().replace("/item/kind", "b").replace("/item/x", 5)
    assert result.apply(NestedPlain(item=PlainC())).item == PlainB(x=5)


@pytest.mark.skipif(sys.version_info < (3, 12), reason="PEP 695 aliases")
def test_a_plain_union_behind_a_type_alias_is_decided_by_the_outer_discriminator() -> (
    None
):
    namespace: dict[str, Any] = {"Union": Union, "PlainB": PlainB, "PlainC": PlainC}
    exec("type BC = Union[PlainB, PlainC]", namespace)  # noqa: S102
    bc: Any = namespace["BC"]
    item: Any = Annotated[Union[LooseKind, bc], Field(discriminator="kind")]
    holder: Any = pydantic.create_model("HoldsPlainAlias", item=(item, PlainB(x=1)))
    patch = JsonPatch().replace("/item/kind", "c").replace("/item/x", 5)
    with pytest.raises(JsonPatchError, match="frozen"):
        patch.apply(holder())


class LooseSub(BaseModel):
    kind: Literal["loose"] = "loose"
    sub: str = ""
    x: int = 0


def test_a_tagged_member_keeps_its_own_discriminator() -> None:
    discriminator_class = getattr(pydantic, "Discriminator", None)
    if discriminator_class is None:
        pytest.skip("pydantic < 2.5 has no Discriminator")

    class Holds(BaseModel):
        item: Annotated[
            Union[
                Annotated[LooseSub, pydantic.Tag("loose")],
                Annotated[
                    Union[Left, Right],
                    Field(discriminator="sub"),
                    pydantic.Tag("wrapped"),
                ],
            ],
            discriminator_class(_pick),
        ] = LooseSub()

    patch = JsonPatch().replace("/item/kind", "wrapped").replace("/item/x", 5)
    with pytest.raises(JsonPatchError, match="frozen"):
        patch.apply(Holds(item=LooseSub(sub="right")))
    result: Any = patch.apply(Holds(item=LooseSub(sub="left")))
    assert result.item == Left(x=5)


# --- NaN ------------------------------------------------------------------------------


def test_nan_survives_its_json_form() -> None:
    result = JsonPatch().add("/y", float("nan")).apply({"x": float("nan")})
    assert math.isnan(result["x"])
    assert math.isnan(result["y"])


# --- Items a validator moved ------------------------------------------------------------


class OtherItem(BaseModel):
    id: int


class SortedUnion(BaseModel):
    items: list[Union[Item, OtherItem]] = []

    @pydantic.field_validator("items")
    @classmethod
    def _sort(cls, items: list[Union[Item, OtherItem]]) -> list[Union[Item, OtherItem]]:
        return sorted(items, key=lambda item: item.id)


def test_a_model_value_a_validator_moved_and_changed_is_as_validation_made_it() -> None:
    # Its result item can't be told, so its class isn't checked: the documented
    # limit. In place, it is.
    document = SortedUnion(items=[Item(id=1), Item(id=2)])
    result = JsonPatch().replace("/items/0", OtherItem(id=3)).apply(document)
    assert result.items == [Item(id=2), Item(id=3)]
    with pytest.raises(JsonPatchValidationError, match="OtherItem"):
        JsonPatch().replace("/items/1", OtherItem(id=3)).apply(document)


class Deduplicated(BaseModel):
    items: list[Item] = []

    @pydantic.field_validator("items")
    @classmethod
    def _dedupe(cls, items: list[Item]) -> list[Item]:
        return sorted({item.id: item for item in items}.values(), key=lambda i: -i.id)


def test_a_model_a_validator_dropped_is_not_an_error() -> None:
    document = Deduplicated(items=[Item(id=2), Item(id=1)])
    result = JsonPatch().add("/items/-", Item(id=2)).apply(document)
    assert [item.id for item in result.items] == [2, 1]


class UpsertCat(BaseModel):
    name: str
    meow: bool = True


class UpsertDog(BaseModel):
    name: str
    bark: bool
    age: int = 0


class Upserted(BaseModel):
    items: list[Union[UpsertCat, UpsertDog]] = []

    @pydantic.field_validator("items")
    @classmethod
    def _upsert(
        cls, items: list[Union[UpsertCat, UpsertDog]]
    ) -> list[Union[UpsertCat, UpsertDog]]:
        by_name = {item.name: item for item in items}
        return sorted(by_name.values(), key=lambda item: item.name)


def test_a_pinned_model_a_validator_dropped_beside_a_changed_item_is_not_an_error() -> (
    None
):
    document = Upserted(items=[UpsertCat(name="rex")])
    result = JsonPatch().add("/items/-", {"name": "rex", "bark": True}).apply(document)
    # What validation gives (a dog, or a cat before pydantic's smart unions).
    patched = {"items": [{"name": "rex", "meow": True}, {"name": "rex", "bark": True}]}
    assert result == Upserted.model_validate(patched)


class IdA(BaseModel):
    kind: Literal["a"] = "a"
    id: int
    label: str = ""


class IdB(BaseModel):
    kind: Literal["b"] = "b"
    id: int


class DedupedById(BaseModel):
    items: list[Annotated[Union[IdA, IdB], Field(discriminator="kind")]] = []

    @pydantic.field_validator("items")
    @classmethod
    def _dedupe(cls, items: list[Union[IdA, IdB]]) -> list[Union[IdA, IdB]]:
        return list({item.id: item for item in items}.values())


def test_a_pinned_model_a_dedupe_replaced_is_not_an_error() -> None:
    document = DedupedById(items=[IdA(id=1), IdB(id=2)])
    result = JsonPatch().add("/items/-", {"kind": "a", "id": 2}).apply(document)
    assert result.items == [IdA(id=1), IdA(id=2)]


class DedupedAndSorted(BaseModel):
    items: list[Union[Item, OtherItem]] = []

    @pydantic.field_validator("items")
    @classmethod
    def _dedupe(
        cls, items: list[Union[Item, OtherItem]]
    ) -> list[Union[Item, OtherItem]]:
        by_id = {item.id: item for item in items}
        return sorted(by_id.values(), key=lambda item: item.id)


@pytest.mark.parametrize(
    "patch",
    [
        JsonPatch().replace("/items/0", OtherItem(id=3)).add("/items/-", Item(id=2)),
        JsonPatch().add("/items/-", {"id": 1, "label": "new"}),
    ],
    ids=["moved-beside-a-dropped-one", "replaced"],
)
def test_items_a_validator_drops_are_no_error(patch: JsonPatch) -> None:
    document = DedupedAndSorted(items=[Item(id=1), Item(id=2)])
    patched = DedupedAndSorted.model_validate(
        {
            "items": patch.apply(
                {"items": [{"id": 1, "label": ""}, {"id": 2, "label": ""}]}
            )["items"]
        }
    )
    assert patch.apply(document) == patched


class SameA(BaseModel):
    v: int = 0


class SameB(BaseModel):
    v: int = 0


def test_adapters_of_unions_in_another_order_are_not_shared() -> None:
    assert type(_apply._adapter(Union[SameA, SameB]).validate_python({})) is SameA
    assert type(_apply._adapter(Union[SameB, SameA]).validate_python({})) is SameB
