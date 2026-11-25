"""Errors at the data, persistence, and worker boundaries."""


class MeshError(Exception):
    """Expected product error suitable for a command-line report."""


class Invalid(MeshError):
    """An input does not meet the v1 contract."""


class Conflict(MeshError):
    """An existing identity or committed state disagrees with a request."""


class Corrupt(MeshError):
    """Persistent state cannot be trusted."""


class ProtocolError(MeshError):
    """A worker frame was inconsistent with its assignment."""


class WorkerLost(MeshError):
    def __init__(self, message: str, *, rank: int | None = None):
        self.rank = rank
        super().__init__(message)


class InjectedInterruption(MeshError):
    """A test hook interrupted the coordinator at an explicit boundary."""
