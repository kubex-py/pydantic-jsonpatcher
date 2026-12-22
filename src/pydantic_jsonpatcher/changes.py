"""What each operation of a patch changed, as `JsonPatch.apply_with_changes` reports it."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, Final

if TYPE_CHECKING:
    from .models import JsonPatchOperation


class _Absent(Enum):
    ABSENT = "ABSENT"

    def __repr__(self) -> str:
        return "ABSENT"


ABSENT: Final = _Absent.ABSENT
"""Nothing at the path: before an `add`, or after a `remove`. `None` is JSON `null`."""


@dataclass(frozen=True)
class AppliedOperation:
    """An operation of a patch, and the values at its `path` before and after it.

    The values are in the JSON form the patch is applied to (a model is dumped by
    serialization alias), as deep copies that later operations don't change. They
    describe the operation on that JSON, before the result is validated:

    - `new_value` is what the operation wrote. A validator can still change it, for
      example `"3"` becomes `3` in an `int` field.
    - `ABSENT` means the operation left nothing at `path` in the JSON. After
      validation a removed field has its default.

    | op | `old_value` | `new_value` |
    |---|---|---|
    | `add` | the value it replaced in an object, else `ABSENT` | the added value |
    | `remove` | the removed value | `ABSENT` |
    | `replace` | the replaced value | the new value |
    | `move` | the value at `path` before, unless it inserts into an array, else `ABSENT` | the moved value |
    | `copy` | the value it replaced in an object, else `ABSENT` | the copied value |
    | `test` | the value found | the value found |

    For a `move` whose `path` is a prefix of its `from`, `old_value` is the value
    at `path` before the operation, the moved value included.

    Attributes:
        index: The position of the operation in the patch.
        operation: The operation, as written in the patch.
        old_value: The JSON value at `path` before the operation, or `ABSENT`.
        new_value: The JSON value at `path` after the operation, or `ABSENT`.
    """

    index: int
    operation: JsonPatchOperation
    old_value: Any
    new_value: Any
