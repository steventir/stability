"""Unit conversion utilities for force measurements."""

from enum import Enum


class ForceUnit(Enum):
    NEWTONS = "N"
    KG_FORCE = "kgf"
    LBS_FORCE = "lbf"


# Conversion factors to Newtons
_TO_NEWTONS = {
    ForceUnit.NEWTONS: 1.0,
    ForceUnit.KG_FORCE: 9.80665,
    ForceUnit.LBS_FORCE: 4.44822,
}


def to_newtons(value: float, from_unit: ForceUnit) -> float:
    return value * _TO_NEWTONS[from_unit]


def from_newtons(value_n: float, to_unit: ForceUnit) -> float:
    return value_n / _TO_NEWTONS[to_unit]


def convert(value: float, from_unit: ForceUnit, to_unit: ForceUnit) -> float:
    return from_newtons(to_newtons(value, from_unit), to_unit)


def format_force(value_n: float, unit: ForceUnit, decimals: int = 1) -> str:
    converted = from_newtons(value_n, unit)
    return f"{converted:.{decimals}f} {unit.value}"
