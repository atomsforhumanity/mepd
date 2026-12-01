from dataclasses import dataclass
from typing import Any


class UnsupportedOperation(NotImplementedError):
    """The engine cannot do what was asked (e.g. a transition-state search
    with an engine that has no optimizer for it)."""


class ConvergenceError(RuntimeError):
    """A calculation ran but did not reach a usable result: an optimization
    that did not converge, or a TS search that ended on no saddle."""


class WrongStationaryPointError(ConvergenceError):
    """An optimization converged, but its frequencies say it is not the kind
    of stationary point asked for: a TS search that did not end with exactly
    one imaginary mode, or a minimization that ended on a saddle. The
    frequencies (`mepd.Frequencies`) are on the exception and on `structure`;
    `saddle_escapes`: how many displacements along the imaginary mode a
    minimization tried before it gave up (None: not a minimization)."""

    def __init__(self, message: str, *, structure=None, frequencies=None, saddle_escapes: int | None = None):
        super().__init__(message)
        self.structure = structure
        self.frequencies = frequencies
        self.saddle_escapes = saddle_escapes


class InputsError(ValueError):
    """Inputs that cannot work together, found before anything runs. The
    command line prints the message (which says how to fix it) on one line,
    without a traceback."""


@dataclass
class NoneConvergedException(Exception):

    trajectory: list
    msg: str
    obj: Any = None

    def __post_init__(self) -> None:
        super().__init__(self.msg)


class PathDivergedError(RuntimeError):
    """A path search blew up: a step sent an image's energy or gradient up by
    orders of magnitude, and smaller steps did not help. The branch fails
    (MSMEP records a failed leaf) rather than being checked or split on a
    wrecked path."""


@dataclass
class EnergiesNotComputedError(Exception):
    msg: str = "Energies not computed."

    def __post_init__(self) -> None:
        super().__init__(self.msg)


@dataclass
class GradientsNotComputedError(Exception):
    msg: str = "Gradients not computed."

    def __post_init__(self) -> None:
        super().__init__(self.msg)


@dataclass
class ElectronicStructureError(Exception):

    msg: str
    obj: Any = None

    def __post_init__(self) -> None:
        # Keep Exception args in sync so CLI/error handlers show the message text.
        super().__init__(self.msg)


class GeometryOptimizationNotConvergedError(ElectronicStructureError, ConvergenceError):
    """Raised when a geometry optimization ran to completion but the
    underlying program reported it did not actually converge (as opposed to
    crashing or being unsupported) -- e.g. it exhausted its iteration budget.
    """


class ExternalProgramError(ElectronicStructureError):
    program: str
    original_exception: Exception | None
    logs: str | None

    def __init__(
        self,
        program: str,
        message: str | None = None,
        obj: Any = None,
        original_exception: Exception | None = None,
        logs: str | None = None,
    ):
        self.program = program
        self.original_exception = original_exception
        self.logs = logs
        super().__init__(
            msg=message or f"External program '{program}' failed.",
            obj=obj,
        )


def _coerce_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _truncate(text: str, *, limit: int = 280) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: max(0, limit - 1)] + "..."


def _find_meaningful_error_line(text: str) -> str | None:
    candidate = text[-12000:] if len(text) > 12000 else text
    lines = [line.strip() for line in candidate.splitlines() if line.strip()]
    if not lines:
        return None
    markers = (
        "error",
        "exception",
        "failed",
        "failure",
        "fatal",
        "die called",
        "cannot",
        "not found",
        "invalid",
        "too many electrons",
        "traceback",
    )
    for line in reversed(lines):
        lowered = line.lower()
        if lowered.startswith("traceback (most recent call last):"):
            continue
        if any(marker in lowered for marker in markers):
            return _truncate(line)
    return _truncate(lines[-1])


def _extract_error_line_from_object(value: Any) -> str | None:
    if value is None:
        return None

    if isinstance(value, dict):
        for field in ("message", "error", "stderr", "stdout", "logs", "traceback"):
            line = _find_meaningful_error_line(_coerce_text(value.get(field)))
            if line:
                return line
        for field in ("results", "return_result"):
            if field in value:
                nested_line = _extract_error_line_from_object(value.get(field))
                if nested_line:
                    return nested_line
        return None

    for field in ("message", "error", "stderr", "stdout", "logs", "traceback"):
        line = _find_meaningful_error_line(_coerce_text(getattr(value, field, None)))
        if line:
            return line

    for field in ("results", "return_result"):
        nested = getattr(value, field, None)
        nested_line = _extract_error_line_from_object(nested)
        if nested_line:
            return nested_line

    return None


def format_exception_message(exc: Exception) -> str:
    if getattr(exc, "msg", None):
        return str(getattr(exc, "msg")).strip()
    text = str(exc).strip()
    if text:
        return text
    return type(exc).__name__


def extract_electronic_structure_error_details(obj: Any, *, limit: int = 8) -> list[str]:
    if obj is None:
        return []

    items = list(obj) if isinstance(obj, (list, tuple)) else [obj]
    details: list[str] = []
    seen: set[str] = set()
    for item in items:
        line = _extract_error_line_from_object(item)
        if not line:
            continue
        if line in seen:
            continue
        seen.add(line)
        details.append(line)
        if len(details) >= limit:
            break

    return details


class WorkCapReached(BaseException):
    """The search's engine-call cap (`mepd channels --max-engine-calls`) was reached. A BaseException, as the
    task runner's SIGTERM is turned into one: every `except Exception` on the way (a failed stage, a dropped
    conformer) lets it through, so the search ends where it is, whatever it was doing, the same on any machine."""
