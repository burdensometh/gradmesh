"""Optional compact binary encoding for committed optimizer state.

A binary state file is a fixed 22-byte prefix, a canonical UTF-8 JSON header,
two contiguous little-endian float64 vectors, and a 64-byte hexadecimal
signature trailer::

    offset  size  field
    0       8     magic  b"GRDMSH2\\0"
    8       2     format version (u16 little-endian, currently 2)
    10      4     header length in bytes (u32 little-endian)
    14      8     payload length in bytes (u64 little-endian)
    22      H     canonical JSON header with the short keys below
    22+H    P     payload: float64 parameters then float64 velocity
    22+H+P  64    lowercase hex SHA-256 of every preceding byte

Every numeric value is IEEE-754 binary64 encoded least-significant byte first
(``struct`` format ``<d``), independent of the host byte order.

Canonical header keys (compact names; values are not abbreviated)::

    v      format version, 2
    bo     byte order, "le" (little-endian)
    dt     dtype, "f64"
    eb     element bytes, 8
    step   committed optimizer step
    cur    cursor object, {"epoch": e, "ordinal": o}
    w      consumed sample weight
    run    run identity
    plan   training plan object
    src    canonical v1 state SHA-256 that the payload must reproduce
    pb     payload byte length
    t      tensor table, one [name, shape, element_offset, byte_offset,
           byte_length] entry per model tensor

Parameters occupy the first payload vector and momentum the second. Byte
offsets are explicit per tensor and bound to the fixed element width, so a
reader never infers a layout. ``src`` binds the payload to the existing v1
digest, which is why a snapshot can swap representations without changing its
object identifier or any digest recorded in ``snapshot.v1.json``. The
whole-file signature detects a truncated, missing, or altered payload before a
training state is constructed.
"""

from struct import Struct
from typing import Any

from ..codec import canonical, decode, digest, encoded, expect_digest, fields, integer, name, number
from ..data import Cursor
from ..errors import Invalid
from ..formats import STATE_FORMAT_BINARY
from ..trainer.state import TrainingPlan, TrainingState

MAGIC = b"GRDMSH2\0"
FORMAT_VERSION = 2
ELEMENT_BYTES = 8
BYTE_ORDER = "little-endian"
BYTE_ORDER_CODE = "le"
DTYPE = "float64"
DTYPE_CODE = "f64"
SIGNATURE_BYTES = 64
MAX_HEADER_BYTES = 1024 * 1024
VECTOR_NAMES = ("parameters", "velocity")
_PREFIX = Struct("<8sHIQ")
_HEADER_FIELDS = ("v", "bo", "dt", "eb", "step", "cur", "w", "run", "plan", "src", "pb", "ph", "t")


def is_binary_state(raw: bytes) -> bool:
    return bytes(raw[: len(MAGIC)]) == MAGIC


def format_of(raw: bytes) -> str:
    """Storage format of a committed state payload."""
    return STATE_FORMAT_BINARY if is_binary_state(raw) else "json-v1"


def tensor_table(state: TrainingState) -> list[list[Any]]:
    """Explicit per-tensor shape, element offset, and payload byte range."""
    return [
        [segment.name, list(segment.shape), segment.offset,
         segment.offset * ELEMENT_BYTES, segment.size * ELEMENT_BYTES]
        for segment in state.plan.model.layout.segments
    ]


def tensors_of(state: TrainingState) -> list[dict[str, Any]]:
    """Descriptive tensor view for human-facing reports."""
    return [
        {"name": name, "shape": shape, "offset": offset, "byte_offset": byte_offset, "byte_length": byte_length}
        for name, shape, offset, byte_offset, byte_length in tensor_table(state)
    ]


def encode_state(state: TrainingState) -> bytes:
    """Serialize a training state to the compact binary format."""
    element_count = state.plan.model.layout.size
    payload = (
        Struct(f"<{element_count}d").pack(*state.parameters)
        + Struct(f"<{element_count}d").pack(*state.velocity)
    )
    header = {
        "bo": BYTE_ORDER_CODE,
        "cur": state.cursor.to_json(),
        "dt": DTYPE_CODE,
        "eb": ELEMENT_BYTES,
        "pb": len(payload),
        "ph": digest(payload),
        "plan": state.plan.to_json(),
        "run": state.run_id,
        "src": digest(encoded(state.to_v1())),
        "step": state.step,
        "t": tensor_table(state),
        "v": FORMAT_VERSION,
        "w": state.weight_seen,
    }
    header_bytes = canonical(header)
    if len(header_bytes) > MAX_HEADER_BYTES:
        raise Invalid("binary state header exceeds its limit")
    body = _PREFIX.pack(MAGIC, FORMAT_VERSION, len(header_bytes), len(payload)) + header_bytes + payload
    return body + digest(body).encode("ascii")


def _expect(value: Any, expected: Any, label: str) -> None:
    if value != expected:
        raise Invalid(f"{label} must be {expected!r}")


def _read_tensor_table(raw: Any, plan: TrainingPlan) -> None:
    segments = plan.model.layout.segments
    if not isinstance(raw, list) or len(raw) != len(segments):
        raise Invalid("binary tensor table does not describe the model tensors")
    for item, segment in zip(raw, segments, strict=True):
        if not isinstance(item, list) or len(item) != 5:
            raise Invalid("binary tensor entry must be [name, shape, offset, byte_offset, byte_length]")
        label, shape, offset, byte_offset, byte_length = item
        if label != segment.name or shape != list(segment.shape):
            raise Invalid(f"binary tensor {segment.name} shape disagrees with the model")
        integer(offset, "binary tensor offset")
        integer(byte_offset, "binary tensor byte offset")
        integer(byte_length, "binary tensor byte length")
        if offset != segment.offset:
            raise Invalid(f"binary tensor {segment.name} element offset disagrees with the model")
        if byte_offset != segment.offset * ELEMENT_BYTES:
            raise Invalid(f"binary tensor {segment.name} byte offset is inconsistent")
        if byte_length != segment.size * ELEMENT_BYTES:
            raise Invalid(f"binary tensor {segment.name} byte length is inconsistent")


def _split(data: bytes) -> tuple[dict[str, Any], bytes, int]:
    if len(data) < _PREFIX.size + SIGNATURE_BYTES:
        raise Invalid("binary state is shorter than its fixed prefix")
    magic, version, header_length, payload_length = _PREFIX.unpack_from(data)
    if magic != MAGIC:
        raise Invalid("binary state has the wrong magic")
    integer(version, "binary state version", FORMAT_VERSION, FORMAT_VERSION)
    if not 0 < header_length <= MAX_HEADER_BYTES:
        raise Invalid("binary state header length is outside its limit")
    body_length = _PREFIX.size + header_length + payload_length
    if len(data) != body_length + SIGNATURE_BYTES:
        raise Invalid("binary state length does not match its header")
    if data[body_length:] != digest(data[:body_length]).encode("ascii"):
        raise Invalid("binary state signature does not match its bytes")
    header = decode(data[_PREFIX.size:_PREFIX.size + header_length])
    if not isinstance(header, dict):
        raise Invalid("binary state header must be an object")
    payload = data[_PREFIX.size + header_length:body_length]
    return fields(header, _HEADER_FIELDS, "binary state header"), payload, body_length


def decode_state(raw: bytes) -> TrainingState:
    """Verify and decode a binary state file into an immutable training state."""
    header, payload, _ = _split(bytes(raw))
    _expect(header["v"], FORMAT_VERSION, "binary format version")
    _expect(header["bo"], BYTE_ORDER_CODE, "binary byte order")
    _expect(header["dt"], DTYPE_CODE, "binary dtype")
    _expect(header["eb"], ELEMENT_BYTES, "binary element size")
    _expect(header["pb"], len(payload), "binary payload length")
    _expect(header["ph"], digest(payload), "binary payload digest")
    plan = TrainingPlan.from_json(header["plan"])
    element_count = plan.model.layout.size
    _read_tensor_table(header["t"], plan)
    if len(payload) != 2 * element_count * ELEMENT_BYTES:
        raise Invalid("binary payload does not hold parameters and momentum")
    unpack = Struct(f"<{element_count}d")
    parameters = unpack.unpack_from(payload, 0)
    velocity = unpack.unpack_from(payload, element_count * ELEMENT_BYTES)
    try:
        state = TrainingState(
            name(header["run"], "run identity"), plan, Cursor.from_json(header["cur"]),
            integer(header["step"], "optimizer step"), number(header["w"], "consumed weight"),
            parameters, velocity,
        )
    except (TypeError, ValueError) as exc:
        raise Invalid(f"binary state values are invalid: {exc}") from exc
    if digest(encoded(state.to_v1())) != header["src"]:
        raise Invalid("binary state does not reproduce its declared source digest")
    return state


def source_digest(raw: bytes) -> str:
    """The canonical v1 state digest that a signed binary payload represents."""
    header, _, _ = _split(bytes(raw))
    return expect_digest(header["src"], "binary source state digest")


def describe_state(raw: bytes) -> dict[str, Any]:
    """Return the verified descriptive header of a binary state payload."""
    header, payload, _ = _split(bytes(raw))
    state = decode_state(raw)
    return {
        "format": STATE_FORMAT_BINARY,
        "byte_order": BYTE_ORDER,
        "dtype": DTYPE,
        "element_bytes": ELEMENT_BYTES,
        "payload_bytes": len(payload),
        "vectors": list(VECTOR_NAMES),
        "tensors": tensors_of(state),
    }
