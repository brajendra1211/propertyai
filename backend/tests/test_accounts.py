from app.core.accounts import Throttle, hash_password, password_problem, temp_password, verify_password


def test_password_hash_roundtrip_and_salt():
    h1, h2 = hash_password("correct horse battery"), hash_password("correct horse battery")
    assert h1 != h2 and h1.startswith("scrypt$")          # random salt
    assert verify_password("correct horse battery", h1)
    assert not verify_password("correct horse batterY", h1)
    assert not verify_password("x", "not-a-hash")          # malformed stored value never verifies


def test_password_rules_and_temp_passwords():
    assert password_problem("short") and password_problem("aaaaaaaaaaaa")
    assert password_problem("Ghar-ka-kagaz-2026") is None
    t = temp_password()
    assert len(t) == 19 and password_problem(t) is None and t != temp_password()


def test_throttle_blocks_after_limit_and_clears():
    th = Throttle(limit=3, window=60)
    for _ in range(3):
        assert not th.blocked("ip")
        th.fail("ip")
    assert th.blocked("ip") and not th.blocked("other")
    th.clear("ip")
    assert not th.blocked("ip")
