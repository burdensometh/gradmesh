"""Canonical names for committed checkpoint state storage formats."""

from .errors import Invalid

STATE_FORMAT_V1 = "json-v1"
STATE_FORMAT_BINARY = "binary-v2"

_ALIASES = {
    "v1": STATE_FORMAT_V1,
    "json": STATE_FORMAT_V1,
    "json-v1": STATE_FORMAT_V1,
    "text": STATE_FORMAT_V1,
    "v2": STATE_FORMAT_BINARY,
    "binary": STATE_FORMAT_BINARY,
    "binary-v2": STATE_FORMAT_BINARY,
    "compact": STATE_FORMAT_BINARY,
}


def normalize_state_format(value: str) -> str:
    """Return the canonical storage format name for a user-facing choice."""
    if not isinstance(value, str):
        raise Invalid("state format must be a string")
    try:
        return _ALIASES[value.strip().lower()]
    except KeyError:
        raise Invalid(f"unknown state format {value!r}") from None
