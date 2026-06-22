import pytest
from stability.units import ForceUnit, to_newtons, from_newtons, convert, format_force


def test_to_newtons_identity():
    assert to_newtons(1.0, ForceUnit.NEWTONS) == pytest.approx(1.0)


def test_kgf_to_newtons():
    assert to_newtons(1.0, ForceUnit.KG_FORCE) == pytest.approx(9.80665)


def test_lbf_to_newtons():
    assert to_newtons(1.0, ForceUnit.LBS_FORCE) == pytest.approx(4.44822)


def test_round_trip():
    for unit in ForceUnit:
        assert convert(convert(100.0, ForceUnit.NEWTONS, unit), unit, ForceUnit.NEWTONS) == pytest.approx(100.0, rel=1e-5)


def test_format_force_newtons():
    s = format_force(100.0, ForceUnit.NEWTONS)
    assert "100.0" in s and "N" in s


def test_format_force_kgf():
    s = format_force(9.80665, ForceUnit.KG_FORCE)
    assert "1.0" in s and "kgf" in s
