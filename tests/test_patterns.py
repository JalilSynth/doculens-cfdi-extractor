from datetime import date
from decimal import Decimal

from doculens.patterns import normalize_uuid, parse_amount, parse_date


def test_parse_amount_formats():
    assert parse_amount("$12,345.67") == Decimal("12345.67")
    assert parse_amount("MXN 1,043.97") == Decimal("1043.97")
    assert parse_amount("7.876.63") == Decimal("7876.63")
    assert parse_amount("") is None


def test_parse_date_formats():
    assert parse_date("Fecha de emision: 2026-05-12T19:41:59") == date(2026, 5, 12)
    assert parse_date("Fecha: 11/06/2026 18:06") == date(2026, 6, 11)
    assert parse_date("Fecha: 25 de octubre de 2025") == date(2025, 10, 25)
    assert parse_date("sin fecha") is None


def test_normalize_uuid_fixes_ocr_letters():
    assert normalize_uuid("213FA134-0F77-401F-B3F6-56996ACCCEAG") == "213FA134-0F77-401F-B3F6-56996ACCCEA6"
    assert normalize_uuid("382fc78c-f132-4adf-989b-aff1d7aboaae") == "382FC78C-F132-4ADF-989B-AFF1D7AB0AAE"
    assert normalize_uuid("not a uuid") is None
