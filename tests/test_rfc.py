from doculens import rfc


def test_check_digit_known_public_rfc():
    assert rfc.check_digit("SAT970701NN") == "3"
    assert rfc.is_valid("SAT970701NN3")


def test_generic_rfc_is_valid():
    assert rfc.is_valid("XAXX010101000")


def test_format_rejects_bad_date_and_length():
    assert not rfc.has_valid_format("ABC991332XY1")
    assert not rfc.has_valid_format("AB990101XY1")


def test_repair_fixes_positional_ocr_confusions():
    assert rfc.repair("RKU960S18A19") == "RKU960518A19"
    assert rfc.repair("0CAU9312071L3".replace("0", "O", 1)) == "OCAU9312071L3"


def test_repair_uses_check_digit_for_homoclave():
    assert rfc.repair("HYJ881111177") == "HYJ881111T77"
    assert rfc.repair("PXYJ170925094") == "PXYJ170925Q94"


def test_repair_leaves_unfixable_value_alone():
    assert rfc.repair("NOT AN RFC") == "NOTANRFC"
