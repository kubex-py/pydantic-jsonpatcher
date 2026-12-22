"""The json-patch-tests conformance suite, see json_patch_tests/README.md."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from pydantic_jsonpatcher import JsonPatch, JsonPatchError

_SUITE = Path(__file__).parent / "json_patch_tests"

# "Disabled" records that can't be expressed here: JSON with a repeated member is
# already collapsed by the time it is a Python object.
_REPEATED_OP = {"duplicate ops", "A.13 Invalid JSON Patch Document"}


def _records() -> list[Any]:
    return [
        pytest.param(record, id=f"{name}-{i}-{record.get('comment', '')}")
        for name in ("tests", "spec_tests")
        for i, record in enumerate(
            json.loads((_SUITE / f"{name}.json").read_text(encoding="utf-8"))
        )
        if "doc" in record and record.get("comment") not in _REPEATED_OP
    ]


@pytest.mark.parametrize("record", _records())
def test_conformance(record: dict[str, Any]) -> None:
    doc = record["doc"]
    before = copy.deepcopy(doc)
    if "error" in record:
        with pytest.raises((JsonPatchError, ValidationError)):
            JsonPatch.model_validate(record["patch"]).apply(doc)
    else:
        result = JsonPatch.model_validate(record["patch"]).apply(doc)
        # Records without "expected" only check that the patch applies.
        if "expected" in record:
            assert json.dumps(result, sort_keys=True) == json.dumps(
                record["expected"], sort_keys=True
            )
    assert doc == before
