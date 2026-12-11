"""`apply` on models in unions: which class governs a model during a patch.

The rule (see `_classes_of`): a discriminator decides, also callable, on the root
of a RootModel, or behind an alias. Without one, a model keeps the class it is
remembered as, until an operation writes a field that class doesn't have. When its
class changes, the models in it are those declared in the new class. After
validation, the pinned models (of the document and model values of the patch that
the patch didn't change) must have kept their class.

Each case runs for three origins of the model (in the document, a model value of
the patch, plain JSON of the patch) and four forms of the union.
"""

from __future__ import annotations

from typing import Annotated, Any, Callable, Literal, Union

import pydantic
import pytest
from pydantic import BaseModel, Field, RootModel

from pydantic_jsonpatcher import JsonPatch, JsonPatchError, JsonPatchValidationError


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


class RootOwner(BaseModel):
    pet: PetRoot = PetRoot(Cat())


class PlainOwner(BaseModel):
    pet: Union[Cat, Dog] = Cat()


def _kind(value: Any) -> Any:
    return value.get("kind") if isinstance(value, dict) else value.kind


FORMS: dict[str, tuple[type[BaseModel], Callable[[BaseModel], Any]]] = {
    "discriminator": (StrOwner, lambda pet: pet),
    "root-model": (RootOwner, PetRoot),
    "no-discriminator": (PlainOwner, lambda pet: pet),
}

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
