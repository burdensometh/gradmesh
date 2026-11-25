"""Canonical v1 JSON and Linux durable file helpers."""

from collections.abc import Collection, Mapping
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import re
from tempfile import mkstemp
from typing import Any

from .errors import Invalid

_DIGEST = re.compile(r"[a-f0-9]{64}\Z")
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}\Z")


def canonical(value: Any) -> bytes:
    return json.dumps(
        value, allow_nan=False, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")


def encoded(value: Any) -> bytes:
    return canonical(value) + b"\n"


def _pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    values: dict[str, Any] = {}
    for name, value in pairs:
        if name in values:
            raise Invalid(f"duplicate field {name}")
        values[name] = value
    return values


def _nonfinite(token: str) -> None:
    raise Invalid(f"invalid JSON constant {token}")


def decode(raw: bytes) -> Any:
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs, parse_constant=_nonfinite)
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise Invalid(f"invalid JSON: {exc}") from exc


def fields(
    raw: Any, required: Collection[str], label: str, optional: Collection[str] = (),
) -> Mapping[str, Any]:
    if not isinstance(raw, Mapping):
        raise Invalid(f"{label} must be an object")
    missing = set(required) - raw.keys()
    extra = raw.keys() - set(required) - set(optional)
    if missing or extra:
        raise Invalid(f"{label}: missing {sorted(missing)}, unexpected {sorted(map(str, extra))}")
    return raw


def integer(value: Any, label: str, minimum: int = 0, maximum: int = 2**63 - 1) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise Invalid(f"{label} must be an integer between {minimum} and {maximum}")
    return value


def number(value: Any, label: str) -> float:
    if type(value) not in (int, float):
        raise Invalid(f"{label} must be a finite number")
    try:
        result = float(value)
    except OverflowError:
        raise Invalid(f"{label} must be a finite number") from None
    if not isfinite(result):
        raise Invalid(f"{label} must be a finite number")
    return result


def name(value: Any, label: str) -> str:
    if not isinstance(value, str) or not _NAME.fullmatch(value):
        raise Invalid(f"{label} is not a valid identifier")
    return value


def expect_digest(value: Any, label: str) -> str:
    if not isinstance(value, str) or not _DIGEST.fullmatch(value):
        raise Invalid(f"{label} must be a lowercase SHA-256")
    return value


def digest(raw: bytes) -> str:
    return sha256(raw).hexdigest()


def object_digest(obj: Any) -> str:
    return digest(canonical(obj))


def limited_read(path: Path, limit: int) -> bytes:
    with path.open("rb") as file:
        size = os.fstat(file.fileno()).st_size
        if size > limit:
            raise Invalid(f"{path} exceeds its {limit}-byte limit")
        data = file.read(size)
        if len(data) != size or file.read(1):
            raise Invalid(f"{path} changed during reading")
        return data


def fsync_directory(path: Path) -> None:
    directory = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def write_new(path: Path, data: bytes) -> None:
    with path.open("xb") as file:
        file.write(data)
        file.flush()
        os.fsync(file.fileno())


def atomic_write(path: Path, data: bytes) -> None:
    descriptor, temporary = mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as file:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
        fsync_directory(path.parent)
    finally:
        Path(temporary).unlink(missing_ok=True)
