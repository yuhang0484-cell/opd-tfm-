"""Numeric completion protocol shared by rollout, SFT, reward and evaluation."""

import re
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal

from .benchmarks import BENCHMARKS

PROTOCOL_VERSION = "two-decimal-v1"
PREFIX = re.compile(r"^\s*(-?[0-9]+\.[0-9]{2})")
COMPLETE = re.compile(r"-?[0-9]+(?:\.[0-9])?")
CENT = Decimal("0.01")


@dataclass(frozen=True)
class NumericResult:
    status: str
    display: str | None = None


@dataclass(frozen=True)
class Domain:
    lo: Decimal
    hi: Decimal
    delta: Decimal = CENT

    def __post_init__(self):
        if not (self.lo.is_finite() and self.hi.is_finite() and self.delta.is_finite()
                and self.lo < self.hi and self.delta > 0):
            raise ValueError("Expected finite lo < hi and a positive invalid penalty")

    def accept(self, text, status):
        value = Decimal(text)
        if self.lo <= value <= self.hi:
            return NumericResult(status, round_display(value))
        return NumericResult("out_of_range")

    def sft_target(self, teacher_pred):
        """Return the legal two-decimal answer minimizing absolute teacher error."""
        value = Decimal(str(teacher_pred))
        if not value.is_finite():
            raise ValueError("Expected a finite teacher prediction")
        return round_display(min(self.hi, max(self.lo, value)))


def domain_for(dataset):
    if dataset == "synthetic":
        return Domain(Decimal("-999.99"), Decimal("999.99"))
    if dataset == "uci-concrete-165":
        return Domain(Decimal("0"), Decimal("999.99"))
    if dataset in BENCHMARKS:
        return Domain(*map(Decimal, BENCHMARKS[dataset].bounds))
    raise ValueError(f"Unknown dataset {dataset!r}")


def round_display(value):
    rounded = Decimal(str(value)).quantize(CENT, rounding=ROUND_HALF_UP)
    return f"{abs(rounded) if rounded.is_zero() else rounded:.2f}"


def prefix_text(text):
    match = PREFIX.match(text)
    return match[1] if match else None


def first_hit(ids, decode, start=0):
    """Return a count through the trigger and the clipped text, preserving token boundaries."""
    for count in range(start + 1, len(ids) + 1):
        text = prefix_text(decode(ids[:count]))
        if text is not None:
            return count, text
    return None


def finish(text, stop_reason, domain):
    if stop_reason == "numeric_stop":
        clipped = prefix_text(text)
        if clipped is None:
            raise ValueError("Backend reported numeric_stop without a numeric prefix")
        return domain.accept(clipped, "numeric_stop")
    if stop_reason == "length":
        return NumericResult("length")
    if stop_reason == "eos":
        value = text.strip()
        return domain.accept(value, "eos") if COMPLETE.fullmatch(value) else NumericResult("invalid_text")
    raise ValueError(f"Incomplete rollout with finish reason {stop_reason!r}")


def score(result, teacher_pred, domain):
    teacher = Decimal(str(teacher_pred))
    if result.display is None:
        return float(-max(abs(domain.lo - teacher), abs(domain.hi - teacher)) - domain.delta)
    return float(-abs(Decimal(result.display) - teacher))
