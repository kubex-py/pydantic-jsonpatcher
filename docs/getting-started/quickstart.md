# Quickstart

## Build a patch

`JsonPatch()` starts an empty patch. Each builder method appends one operation and returns the patch, so calls chain:

```python
from pydantic_jsonpatcher import JsonPatch

patch = (
    JsonPatch()
    .add("/items/-", {"name": "c"})
    .remove("/items/0")
    .replace("/status", "done")
    .copy("/backup", from_="/items")
    .move("/archive", from_="/backup")
    .test("/status", "done")
)
```

`from` is a Python keyword, so `move`, `copy` and the `JsonPatchMove` / `JsonPatchCopy` models call it `from_`. On the wire it is always `from`.

You can also build the operation models yourself and pass a list:

```python
from pydantic_jsonpatcher import JsonPatch, JsonPatchAdd, JsonPatchRemove

patch = JsonPatch([JsonPatchAdd(path="/a", value=1), JsonPatchRemove(path="/b")])
```

## Serialize

`serialize()` returns the JSON document, with `from` spelled as RFC 6902 wants it:

```python
patch.serialize()
# '[{"op":"add","path":"/a","value":1},{"op":"remove","path":"/b"}]'
```

!!! warning "Use `by_alias=True` with Pydantic's own dump methods"

    `model_dump_json()` and `model_dump()` write the field name `from_` unless you pass
    `by_alias=True`. `serialize()` does that for you.

`JsonPatch.content_type_header` (also importable as the constant `HTTP_CONTENT_TYPE_HEADER`) is the media type for a JSON Patch request body:

```python
import httpx

httpx.patch(
    url,
    content=patch.serialize(),
    headers={"Content-Type": patch.content_type_header},  # application/json-patch+json
)
```

## Parse

`JsonPatch` validates like any Pydantic model. The `op` member picks the model for each operation:

```python
from pydantic_jsonpatcher import JsonPatch, JsonPatchMove

patch = JsonPatch.model_validate_json('[{"op": "move", "path": "/b", "from": "/a"}]')
move = patch.root[0]
assert isinstance(move, JsonPatchMove)
move.path.tokens   # ('b',)
move.from_.tokens  # ('a',)
```

For a single operation, use `JsonPatchOperation`, the discriminated union of the six models:

```python
from pydantic import TypeAdapter
from pydantic_jsonpatcher import JsonPatchOperation

TypeAdapter(JsonPatchOperation).validate_python({"op": "add", "path": "/x", "value": 1})
# JsonPatchAdd(op=<Operation.ADD: 'add'>, path='/x', value=1)
```

`JsonPatch` also works as a field type:

```python
from pydantic import BaseModel
from pydantic_jsonpatcher import JsonPatch


class PatchRequest(BaseModel):
    patch: JsonPatch
```

## Validation

Parsing raises `pydantic.ValidationError` when:

- `path` or `from` isn't a valid JSON Pointer (RFC 6901): it must be empty or start with `/`, and `~` must be followed by `0` or `1`
- `op` isn't one of `add`, `remove`, `replace`, `move`, `copy`, `test`
- a member the operation needs is missing, such as `value` for `add`
- a `move`'s `from` is a proper prefix of its `path`, because a value can't be moved into one of its own children (RFC 6902, section 4.4)

```python
JsonPatch.model_validate_json('[{"op": "move", "path": "/a/b", "from": "/a"}]')
# ValidationError: 'from' (/a) must not be a proper prefix of 'path' (/a/b)
```

## Apply

`apply()` returns a patched copy of a JSON document or a Pydantic model:

```python
from pydantic_jsonpatcher import JsonPatch

document = {"spec": {"replicas": 1}}
JsonPatch().replace("/spec/replicas", 3).apply(document)
# {'spec': {'replicas': 3}}
```

It is all-or-nothing. The document passed in is never changed, and when an operation fails, including a `test`, the error is raised and there is no result:

```python
from pydantic_jsonpatcher import JsonPatchError, JsonPatchTestFailedError

try:
    JsonPatch().test("/spec/replicas", 2).remove("/spec").apply(document)
except JsonPatchTestFailedError:
    ...  # a `test` found a different value
except JsonPatchError as error:
    error.index, error.operation  # any other operation that can't be applied
```

For a model, `JsonPatchValidationError` is raised when the patched result isn't valid; the `pydantic.ValidationError` is its `__cause__`. It is also raised, without a cause, when a model keeps its JSON but would change its class (see below). `JsonPatchError` and `JsonPatchValidationError` share the base `JsonPatchApplyError`.

A model gives an instance of the same class. Its fields are addressed by their serialization alias, like in `model_dump(by_alias=True)`:

```python
from pydantic import BaseModel, Field


class Container(BaseModel):
    name: str


class Pod(BaseModel):
    node_name: str | None = Field(default=None, alias="nodeName")
    containers: list[Container] = []


pod = JsonPatch().add("/containers/-", {"name": "app"}).apply(Pod())
pod.containers  # [Container(name='app')]
```

A model is patched in its JSON form. `apply()` dumps it as `model_dump(mode="json", by_alias=True)` would (with the model's serializer, so an override of `model_dump` doesn't count), applies the operations to that JSON, and validates the result as the model's class. So:

- the whole result is validated, with all of its validators, and `JsonPatchValidationError` is raised when it isn't valid. JSON objects in the patch use the validation aliases.
- `test` compares the JSON the model dumps, and `copy` and `move` carry JSON
- `remove` of a field gives it its default, or fails validation when it has none
- `model_fields_set` of the result is that of the document, plus the fields the patch changed, at any depth. Models given as values in the patch keep theirs. A model that ends up as another class (copied into a field of another class, or whose discriminator changed) has the fields its JSON has as set, since the other class can have other defaults. So does an item a validator moved (sorted the list, say) when it can't be told which item of the JSON it is. Such an item isn't checked for keeping its class either (below): which item of the result it became, if any, can't be told.
- frozen fields and locations inside frozen models can't be changed, but a frozen model can be replaced as a whole. In a union, the class the model is at that point counts:
    - with a discriminator (a field name or a callable `Discriminator`, also on the root of a `RootModel` or behind a type alias), the member it names in the JSON as it is then. Changing the discriminator changes the class. A member that is a discriminated union itself is decided by its own discriminator.
    - without one, the class the model is remembered as: that of the model in the document or given as a value, or for other JSON the patch added, or that `copy` or `move` carried, the member pydantic validates it as when an operation first goes into it. It changes only when an operation writes a field it doesn't have: then it is the first member that has the field. So a model can be changed into another member field by field, but between operations, when the JSON can be incomplete, it isn't guessed again.
    - when the class changes, the models in it are those declared in the new class.

    Without a discriminator, a field frozen only in the member the model ends up as can be written while it is still another member. A discriminator makes this strict.
- `move` removes its source before it checks its destination, as RFC 6902 defines it, so the destination is checked in the JSON as it is then. A `move` onto its own location changes nothing.
- a member that isn't a field can only be added with `extra="allow"`, but it can always be removed, as validation would drop it. A field dumped under a `serialization_alias` that validation doesn't read as a whole (another name, or an `AliasPath` into it) can't be written; replace the model that holds it, with the names validation reads.
- private attributes of the result have their defaults
- a model has to survive its JSON form: validating what it dumps must give it back, with the same types. If it doesn't, for example because of a `SecretStr`, a field with `exclude=True` or only a `serialization_alias`, a model or an enum in an `Any` field, or a model in a union whose JSON fits an earlier member, `JsonPatchRoundTripError` is raised before any operation runs.
- so does a value of the patch that isn't plain JSON (a model, a `SecretStr`, a `datetime`): if validating its JSON form as its type doesn't give it back, the operation fails with `JsonPatchError`.
- a model of the document, or a model given as a value, keeps its class unless a later operation changes it: if its JSON validates to another class at its location (another member of a union, a same-shaped class, a `dict` member), `JsonPatchValidationError` is raised. A model given as a value keeps it also when the model around it changes class. Only where the declared type can't be a model, like `Any` or `dict[str, Any]`, its JSON is what is kept, and in a list a validator reordered and changed it in (above), it isn't checked. A model the patch changes, or that `copy` or `move` carry, is validated as what its JSON is now and what is declared at its location, and so are the models of the document in it if its class changes, during the patch or when validation makes it another member of a union.

Documents that aren't models are plain JSON: a dict or list that holds models gives their JSON form, not the models. What such a document holds that isn't plain JSON has to survive its JSON form as well: a `SecretStr` in it, or a value pydantic can't serialize, raises `JsonPatchRoundTripError`.

## What each operation changed

`apply_with_changes()` returns the patched copy and, for each operation, the values at its `path` before and after it, for an audit log for example:

```python
from pydantic_jsonpatcher import ABSENT

result, changes = (
    JsonPatch()
    .replace("/spec/replicas", 3)
    .add("/spec/paused", True)
    .apply_with_changes(document)
)
for change in changes:
    change.index, change.operation.op, change.operation.path
    change.old_value, change.new_value  # 1, 3; then ABSENT, True
```

`ABSENT` stands for "nothing there", since `None` is JSON `null`. The values are deep copies in the JSON form the patch is applied to (a model by serialization alias), and they describe the operations on that JSON, before validation:

- `new_value` is what the operation wrote. A validator can still change it: `"3"` written to an `int` field is `"3"` here and `3` in the result.
- `ABSENT` after a `remove` means the patch removed it. A removed model field has its default in the result.
- `add`, `move` and `copy` give `ABSENT` as `old_value` when they insert into an array or add a new member. A `move` whose `path` is a prefix of its `from` gives the value at `path` before the operation.

It is all-or-nothing like `apply()`, and the errors carry the operations that succeeded before the failure, in `applied`:

```python
from pydantic_jsonpatcher import JsonPatchApplyError

try:
    JsonPatch().replace("/spec/replicas", 3).remove("/missing").apply_with_changes(document)
except JsonPatchApplyError as error:
    error.applied  # [AppliedOperation(index=0, ...)]
```

These operations were applied to a working copy only, and the document passed in is unchanged. For a `JsonPatchError` they are the operations before `error.index`; for a `JsonPatchValidationError`, all of them. `apply()` doesn't record changes, so its errors have `applied=None`. `JsonPatchRoundTripError` is raised before any operation runs, and has no `applied`.
