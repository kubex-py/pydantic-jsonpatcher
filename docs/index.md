# pydantic-jsonpatcher

**JSON Patch ([RFC 6902](https://www.rfc-editor.org/rfc/rfc6902)) models for Pydantic 2.x.** Every operation is a Pydantic model whose `path` (and `from`) is a typed, validated [`JsonPointer`](https://pydantic-jsonpointer.codemageddon.me/) from pydantic-jsonpointer. `JsonPatch` is a list of operations, discriminated by `op`, with a chaining builder.

[Get Started](getting-started/installation.md){ .md-button .md-button--primary }
[GitHub](https://github.com/kubex-py/pydantic-jsonpatcher){ .md-button }

!!! note "Beta"

    pydantic-jsonpatcher builds, validates, parses and serializes patch documents, and
    applies them to dicts, lists and Pydantic models.

---

## Quick example

```python
from pydantic_jsonpatcher import JsonPatch

patch = (
    JsonPatch()
    .test("/metadata/name", "web")
    .replace("/spec/replicas", 3)
    .add("/metadata/labels/tier", "frontend")
    .move("/metadata/labels/app", from_="/metadata/labels/name")
)

print(patch.serialize())
# [{"op":"test","path":"/metadata/name","value":"web"},
#  {"op":"replace","path":"/spec/replicas","value":3},
#  {"op":"add","path":"/metadata/labels/tier","value":"frontend"},
#  {"op":"move","path":"/metadata/labels/app","from":"/metadata/labels/name"}]
```

Parsing goes the other way, and picks the right model for each operation:

```python
from pydantic_jsonpatcher import JsonPatch, JsonPatchMove

patch = JsonPatch.model_validate_json(
    '[{"op": "move", "path": "/b", "from": "/a"}]'
)
move = patch.root[0]
assert isinstance(move, JsonPatchMove)
print(move.from_.tokens)  # ('a',)
```

---

## Next steps

- [Installation](getting-started/installation.md)
- [Quickstart](getting-started/quickstart.md): building, serializing, parsing, validating and applying patches
- [API reference](reference/index.md)
