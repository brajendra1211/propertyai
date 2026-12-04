import pytest

from app.core.accounts import LoginError, Throttle, clean_name, code_hash, mask_phone, normalize_phone


@pytest.mark.parametrize("raw", ["9876543210", "+91 98765 43210", "+919876543210", "919876543210",
                                 "09876543210", "98765-43210", "0091 9876543210"])
def test_phone_formats_normalise(raw):
    assert normalize_phone(raw) == "+919876543210"


@pytest.mark.parametrize("raw", ["", "12345", "5876543210", "98765432101", "+1 2025550123", "98765abcde"])
def test_bad_phones_rejected(raw):
    with pytest.raises(LoginError):
        normalize_phone(raw)


def test_mask_and_name():
    assert mask_phone("+919876543210").endswith("3210") and "98765" not in mask_phone("+919876543210")
    assert clean_name("  Rahul​   Sharma\n") == "Rahul Sharma"  # invisible characters dropped
    assert clean_name("  Rahul   Sharma ") == "Rahul Sharma"
    with pytest.raises(LoginError):
        clean_name("x")


def test_code_hash_is_salted_and_keyed():
    assert code_hash("123456", "a") != code_hash("123456", "b")
    assert code_hash("123456", "a") == code_hash("123456", "a")
    assert "123456" not in code_hash("123456", "a")


def test_throttle_blocks_after_limit():
    t = Throttle(limit=3, window=60)
    for _ in range(3):
        assert not t.blocked("ip")
        t.fail("ip")
    assert t.blocked("ip") and not t.blocked("other")
    t.clear("ip")
    assert not t.blocked("ip")
