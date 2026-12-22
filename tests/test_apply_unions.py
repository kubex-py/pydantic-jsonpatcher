"""`apply` on models in unions: which class governs a model during a patch.

The rule (see `_classes_of`): a discriminator decides, also callable, on the root
of a RootModel, or behind an alias. Without one, a model keeps the class it is
remembered as, until an operation writes a field that class doesn't have. When its
class changes, the models in it are those declared in the new class. After
validation, the pinned models (of the document and model values of the patch that
the patch didn't change) must have kept their class.

Each case runs for three origins of the model (in the document, a model value of
the patch, plain JSON of the patch) and each form of the union in `FORMS` (fewer
before pydantic 2.5, which has no callable `Discriminator`).
"""

from __future__ import annotations

from typing import Annotated, Any, Callable, Literal, Optional, Union

import pydantic
import pytest
from pydantic import BaseModel, Field, RootModel

from pydantic_jsonpatcher import (
    JsonPatch,
    JsonPatchApplyError,
    JsonPatchError,
    JsonPatchValidationError,
)


class CatToy(BaseModel):
    n: int = 0


class DogToy(BaseModel):
    n: int = Field(0, frozen=True)
    bone: int = 0


class Cat(BaseModel):
    kind: Literal["cat"] = "cat"
    name: int = 0
    meow: str = ""
    toy: CatToy = CatToy()


class Dog(BaseModel):
    kind: Literal["dog"] = "dog"
    name: int = Field(0, frozen=True)
    bark: str
    toy: DogToy = DogToy()


Discriminated = Annotated[Union[Cat, Dog], Field(discriminator="kind")]


class StrOwner(BaseModel):
    pet: Discriminated = Cat()


class PetRoot(RootModel[Discriminated]):
    pass


# pydantic 2.0.0 can't build a model with a field of a RootModel of a discriminated
# union (TypeError: `discriminator` can only be used with `Union` type ...); 2.0.1 can.
HOLDS_DISCRIMINATED_ROOT = pydantic.VERSION != "2.0"


class PlainOwner(BaseModel):
    pet: Union[Cat, Dog] = Cat()


def _kind(value: Any) -> Any:
    return value.get("kind") if isinstance(value, dict) else value.kind


FORMS: dict[str, tuple[type[BaseModel], Callable[[BaseModel], Any]]] = {
    "discriminator": (StrOwner, lambda pet: pet),
    "no-discriminator": (PlainOwner, lambda pet: pet),
}

if HOLDS_DISCRIMINATED_ROOT:

    class RootOwner(BaseModel):
        pet: PetRoot = PetRoot(Cat())

    FORMS["root-model"] = (RootOwner, PetRoot)

_discriminator_class = getattr(pydantic, "Discriminator", None)
if _discriminator_class is not None:  # pydantic >= 2.5

    class CallableOwner(BaseModel):
        pet: Annotated[
            Union[
                Annotated[Cat, pydantic.Tag("cat")],
                Annotated[Dog, pydantic.Tag("dog")],
            ],
            _discriminator_class(_kind),
        ] = Cat()

    FORMS["callable"] = (CallableOwner, lambda pet: pet)

    class OptionalCallableOwner(BaseModel):
        pet: Optional[
            Annotated[
                Union[
                    Annotated[Cat, pydantic.Tag("cat")],
                    Annotated[Dog, pydantic.Tag("dog")],
                ],
                _discriminator_class(_kind),
            ]
        ] = Cat()

    FORMS["optional-callable"] = (OptionalCallableOwner, lambda pet: pet)

    def _dict_kind(value: Any) -> Any:
        # Valid for pydantic, which gives it a dict or a model: not a dict subclass.
        return value["kind"] if type(value) is dict else value.kind

    class StrictCallableOwner(BaseModel):
        pet: Annotated[
            Union[
                Annotated[Cat, pydantic.Tag("cat")],
                Annotated[Dog, pydantic.Tag("dog")],
            ],
            _discriminator_class(_dict_kind),
        ] = Cat()

    FORMS["callable-on-dicts"] = (StrictCallableOwner, lambda pet: pet)


class OptionalOwner(BaseModel):
    pet: Optional[Discriminated] = Cat()


FORMS["optional-discriminator"] = (OptionalOwner, lambda pet: pet)


def _pet(result: BaseModel) -> Any:
    pet = result.pet  # type: ignore[attr-defined]
    return pet.root if isinstance(pet, RootModel) else pet


def _start(form: str, origin: str, pet: BaseModel) -> tuple[BaseModel, JsonPatch]:
    """The document, and the first operations, that put `pet` at `/pet`."""
    owner, wrap = FORMS[form]
    if origin == "document":
        return owner(pet=wrap(pet)), JsonPatch()
    if origin == "model-value":
        return owner(), JsonPatch().replace("/pet", wrap(pet))
    return owner(), JsonPatch().replace("/pet", pet.model_dump(mode="json"))


forms = pytest.mark.parametrize("form", list(FORMS))
origins = pytest.mark.parametrize("origin", ["document", "model-value", "plain-json"])


def _to_dog(patch: JsonPatch) -> JsonPatch:
    return patch.replace("/pet/kind", "dog").add("/pet/bark", "x")


@forms
@origins
def test_a_model_becomes_the_other_member_step_by_step(form: str, origin: str) -> None:
    document, patch = _start(form, origin, Cat(name=1))
    result = _to_dog(patch).remove("/pet/meow").apply(document)
    assert _pet(result) == Dog(name=1, bark="x")


@forms
@origins
def test_and_back(form: str, origin: str) -> None:
    document, patch = _start(form, origin, Dog(bark="x"))
    result = (
        patch.replace("/pet/kind", "cat")
        .remove("/pet/bark")
        .add("/pet/meow", "m")
        .apply(document)
    )
    assert _pet(result) == Cat(meow="m")


@forms
@origins
def test_a_frozen_field_of_the_new_member_is_not_changed(
    form: str, origin: str
) -> None:
    document, patch = _start(form, origin, Cat())
    with pytest.raises(JsonPatchError, match="frozen"):
        _to_dog(patch).replace("/pet/name", 5).apply(document)


@forms
@origins
def test_a_field_frozen_only_in_the_old_member_can_be_changed(
    form: str, origin: str
) -> None:
    document, patch = _start(form, origin, Dog(bark="x"))
    # Without a discriminator, adding `meow` (which Dog doesn't have) makes it a Cat.
    patch = patch.replace("/pet/kind", "cat").remove("/pet/bark").add("/pet/meow", "")
    assert _pet(patch.replace("/pet/name", 5).apply(document)).name == 5


def test_without_a_discriminator_the_remembered_class_decides_frozen() -> None:
    # Dog has `name` (frozen), so writing it doesn't make the model a Cat.
    patch = JsonPatch().replace("/pet/kind", "cat").replace("/pet/name", 5)
    with pytest.raises(JsonPatchError, match="frozen"):
        patch.apply(PlainOwner(pet=Dog(bark="x")))


@forms
@origins
def test_models_in_the_new_member_are_those_it_declares(form: str, origin: str) -> None:
    document, patch = _start(form, origin, Cat())
    with pytest.raises(JsonPatchError, match="frozen"):
        _to_dog(JsonPatch(root=list(patch.root))).replace("/pet/toy/n", 5).apply(
            document
        )
    result = _to_dog(patch).add("/pet/toy/bone", 3).apply(document)
    assert _pet(result).toy == DogToy(bone=3)


@forms
@pytest.mark.parametrize("when", ["before", "after"])
def test_a_model_value_keeps_its_class_when_the_model_around_it_changes(
    form: str, when: str
) -> None:
    document, patch = _start(form, "document", Cat())
    value = JsonPatch().replace("/pet/toy", CatToy(n=1))
    operations = (
        [*value.root, *_to_dog(JsonPatch()).root]
        if when == "before"
        else [*_to_dog(JsonPatch()).root, *value.root]
    )
    with pytest.raises(JsonPatchValidationError, match="CatToy"):
        JsonPatch(root=operations).apply(document)


@forms
def test_a_model_value_that_the_patch_then_changes_is_validated_as_it_is(
    form: str,
) -> None:
    document, patch = _start(form, "document", Cat())
    result = (
        patch.replace("/pet/toy", CatToy(n=1)).replace("/pet/toy/n", 2).apply(document)
    )
    assert _pet(result).toy == CatToy(n=2)


# --- Cases from the reviews -----------------------------------------------------------


class WithZ(BaseModel):
    x: int
    z: int = 0


class WithY(BaseModel):
    x: int
    y: int


class XOrY(BaseModel):
    u: Union[WithZ, WithY, None] = None


class OnlyA(BaseModel):
    model_config = pydantic.ConfigDict(extra="forbid")

    a: int


class OnlyB(BaseModel):
    model_config = pydantic.ConfigDict(extra="forbid")

    b: int


class AOrB(BaseModel):
    u: Union[OnlyA, OnlyB, None] = None


@pytest.mark.parametrize(
    ("document", "patch", "expected"),
    [
        (
            XOrY(),
            JsonPatch().add("/u", {"x": 1, "y": 2}).remove("/u/y").add("/u/z", 5),
            WithZ(x=1, z=5),
        ),
        (
            AOrB(),
            JsonPatch().add("/u", {"a": 1}).remove("/u/a").add("/u/b", 2),
            OnlyB(b=2),
        ),
        (
            AOrB(u=OnlyA(a=1)),
            JsonPatch().remove("/u/a").add("/u/b", 2),
            OnlyB(b=2),
        ),
        (
            AOrB(u=OnlyA(a=1)),
            JsonPatch().add("/u/b", 2).remove("/u/a"),
            OnlyB(b=2),
        ),
    ],
    ids=["value-json-other-member", "value-json-forbid", "document", "add-first"],
)
def test_without_a_discriminator_a_written_field_picks_the_member(
    document: BaseModel, patch: JsonPatch, expected: BaseModel
) -> None:
    assert patch.apply(document).u == expected  # type: ignore[attr-defined]


@forms
def test_a_model_value_stays_pinned_through_later_operations_around_it(
    form: str,
) -> None:
    document, patch = _start(form, "document", Cat())
    patch = patch.replace("/pet/toy", CatToy(n=1))
    patch = _to_dog(patch).replace("/pet/kind", "dog")  # once more through /pet
    with pytest.raises(JsonPatchValidationError, match="CatToy"):
        patch.apply(document)


# --- Cases from the review of the rule ------------------------------------------------


@pytest.mark.parametrize(
    "steps",
    [
        lambda p: (
            p.replace("/pet/kind", "cat").add("/pet/meow", "").remove("/pet/bark")
        ),
        lambda p: p.replace("/pet/kind", "cat").move("/pet/meow", from_="/pet/bark"),
    ],
    ids=["add-then-remove", "move-rename"],
)
@forms
def test_removing_a_member_does_not_switch_back(form: str, steps: Any) -> None:
    document, patch = _start(form, "document", Dog(bark="x"))
    result = steps(patch).replace("/pet/name", 5).apply(document)
    assert _pet(result).name == 5


class WithXY(BaseModel):
    x: int = 0
    y: int = 0


class FrozenYWithZ(BaseModel):
    y: int = Field(0, frozen=True)
    z: int = 0


class XYOrZ(BaseModel):
    m: Union[WithXY, FrozenYWithZ]


def test_removing_a_member_does_not_unfreeze() -> None:
    patch = JsonPatch().add("/m/z", 3).remove("/m/x").replace("/m/y", 9)
    with pytest.raises(JsonPatchError, match="frozen"):
        patch.apply(XYOrZ(m=WithXY(x=1, y=2)))


class A(BaseModel):
    kind: Literal["a"] = "a"
    x: int = 0


class B(BaseModel):
    kind: Literal["b"] = "b"
    y: int = 0


class WrappedA(RootModel[A]):
    pass


class WrappedOrB(BaseModel):
    item: Annotated[Union[WrappedA, B], Field(discriminator="kind")]


# pydantic's serializer warns for a RootModel member of a discriminated union, also
# in a plain model_dump().
@pytest.mark.filterwarnings("ignore::UserWarning")
def test_a_root_model_member_of_a_discriminated_union() -> None:
    document = WrappedOrB.model_validate({"item": {"kind": "a", "x": 1}})
    result = JsonPatch().replace("/item/x", 5).apply(document)
    assert result.item == WrappedA(A(x=5))


@pytest.mark.skipif(_discriminator_class is None, reason="pydantic < 2.5")
def test_a_callable_discriminator_that_gives_no_tag_is_an_error_of_the_patch() -> None:
    patch = JsonPatch().replace("/pet/kind", {"a": 1}).replace("/pet/name", 1)
    with pytest.raises(JsonPatchApplyError):
        patch.apply(FORMS["callable"][0]())


class FrozenX(BaseModel):
    x: int = Field(0, frozen=True)


class FreeX(BaseModel):
    x: int = 0


class DeclaresFrozenX(BaseModel):
    b: FrozenX = FrozenX()
    o: Optional[FrozenX] = None


@pytest.mark.parametrize("path", ["/b", "/o"])
def test_a_model_value_is_checked_as_the_class_declared_where_it_is(path: str) -> None:
    patch = JsonPatch().replace(path, FreeX()).replace(f"{path}/x", 5)
    with pytest.raises(JsonPatchError, match="frozen"):
        patch.apply(DeclaresFrozenX())


def test_a_value_that_contains_itself_is_an_error_of_its_operation() -> None:
    value: dict[str, Any] = {}
    value["self"] = value
    with pytest.raises(JsonPatchError, match="contains itself") as exc_info:
        JsonPatch().add("/a", 1).add("/b", value).apply_with_changes({})
    assert exc_info.value.index == 1
    assert exc_info.value.applied is not None


class SmallToy(BaseModel):
    n: int = 0


class BigToy(BaseModel):
    n: int = 0
    bone: int = 0


class LiteralCat(BaseModel):
    kind: Literal["cat"] = "cat"
    toy: SmallToy = SmallToy()


class LiteralDog(BaseModel):
    kind: Literal["dog"] = "dog"
    toy: BigToy = BigToy()


class LiteralOwner(BaseModel):
    pet: Union[LiteralCat, LiteralDog] = LiteralCat()


def test_models_in_a_model_validation_moves_to_another_member() -> None:
    document = LiteralOwner(pet=LiteralCat(toy=SmallToy(n=1)))
    result = JsonPatch().replace("/pet/kind", "dog").apply(document)
    assert result.pet == LiteralDog(toy=BigToy(n=1))
    # A model value there is still compared.
    patch = JsonPatch().replace("/pet/toy", SmallToy(n=1)).replace("/pet/kind", "dog")
    with pytest.raises(JsonPatchValidationError, match="SmallToy"):
        patch.apply(document)


class Left(BaseModel):
    kind: Literal["wrapped"] = "wrapped"
    sub: Literal["left"] = "left"
    x: int = Field(0, frozen=True)


class Right(BaseModel):
    kind: Literal["wrapped"] = "wrapped"
    sub: Literal["right"] = "right"
    x: int = 0


class Loose(BaseModel):
    kind: Literal["loose"] = "loose"
    sub: str = ""
    x: int = 0


class WrappedSides(
    RootModel[Annotated[Union[Left, Right], Field(discriminator="sub")]]
):
    pass


# pydantic's serializer warns for a RootModel member of a discriminated union.
@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.skipif(
    not HOLDS_DISCRIMINATED_ROOT,
    reason="pydantic 2.0.0 can't hold a RootModel of a discriminated union",
)
@pytest.mark.parametrize(("sub", "frozen"), [("left", True), ("right", False)])
def test_a_root_model_member_that_is_a_union_of_a_discriminated_union(
    sub: str, frozen: bool
) -> None:
    class LooseOrWrapped(BaseModel):
        item: Annotated[Union[Loose, WrappedSides], Field(discriminator="kind")] = (
            Loose()
        )

    patch = JsonPatch().replace("/item/kind", "wrapped").replace("/item/x", 5)
    document = LooseOrWrapped(item=Loose(sub=sub))
    if frozen:
        with pytest.raises(JsonPatchError, match="frozen"):
            patch.apply(document)
    else:
        assert patch.apply(document).item == WrappedSides(Right(x=5))
