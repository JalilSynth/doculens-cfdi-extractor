from doculens.evaluate import cer, score

GOLD = {"rfc_emisor": "AAA010101AA1", "rfc_receptor": "XAXX010101000", "uuid": "U", "fecha": "2026-01-01",
        "subtotal": "100.00", "iva": "16.00", "total": "116.00",
        "conceptos": [{"descripcion": "Servicio", "importe": "100.00"}]}


def test_perfect_prediction():
    s = score([dict(GOLD)], [GOLD])
    assert s["_summary"]["macro_f1"] == 1.0 and s["_summary"]["doc_exact_match"] == 1.0


def test_wrong_value_counts_as_fp_and_fn_missing_as_fn():
    pred = dict(GOLD, rfc_emisor="BBB010101BB1", uuid=None)
    s = score([pred], [GOLD])
    assert s["rfc_emisor"] == {"tp": 0, "fp": 1, "fn": 1, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    assert s["uuid"]["fn"] == 1 and s["uuid"]["fp"] == 0


def test_amounts_compare_numerically():
    s = score([dict(GOLD, total="116")], [GOLD])
    assert s["total"]["f1"] == 1.0


def test_cer_ignores_whitespace_and_seals():
    assert cer("a  b\nc Sello digital XYZ", "a b c") == 0.0
