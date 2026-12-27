# pydantic-jsonpatcher

JSON Patch ([RFC 6902](https://www.rfc-editor.org/rfc/rfc6902)) models for Pydantic 2.x.

Every operation is a Pydantic model whose `path` (and `from`) is a validated
[`JsonPointer`](https://github.com/kubex-py/pydantic-jsonpointer). `JsonPatch` is a list of
operations, discriminated by `op`, with a chaining builder. It builds, validates, parses and
serializes patch documents, and applies them to dicts, lists and Pydantic models.

**Docs:** https://pydantic-jsonpatcher.codemageddon.me/

## Install

```shell
pip install pydantic-jsonpatcher
```

Python 3.11–3.15 (including free-threaded 3.14 and 3.15), Pydantic 2. The current release is a beta.

## Example

```python
from pydantic_jsonpatcher import JsonPatch, JsonPatchMove

patch = (
    JsonPatch()
    .replace("/spec/replicas", 3)
    .move("/metadata/labels/app", from_="/metadata/labels/name")
)
patch.serialize()
# '[{"op":"replace","path":"/spec/replicas","value":3},
#   {"op":"move","path":"/metadata/labels/app","from":"/metadata/labels/name"}]'
patch.content_type_header  # 'application/json-patch+json'

parsed = JsonPatch.model_validate_json('[{"op": "move", "path": "/b", "from": "/a"}]')
assert isinstance(parsed.root[0], JsonPatchMove)

parsed.apply({"a": 1})  # {'b': 1}, in a copy: the document passed in is not changed
```

`from` is a Python keyword, so the models and builder call it `from_`; it is serialized as
`from`. Use `serialize()`, or pass `by_alias=True` to Pydantic's dump methods.

## Part of kubex

pydantic-jsonpatcher is part of the [kubex](https://github.com/kubex-py) project, a Kubernetes
client for Python, which is moving its patch requests to it.

## License

MIT
