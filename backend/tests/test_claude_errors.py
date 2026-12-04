import anthropic
import httpx
import pytest

from app.llm import claude_client as cc


def _bad_request(msg):
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    return anthropic.BadRequestError(msg, response=httpx.Response(400, request=req), body=None)


def test_no_credit_becomes_claude_unavailable(monkeypatch):
    def fake(**_):
        raise _bad_request("Your credit balance is too low to access the Anthropic API.")
    monkeypatch.setattr(cc, "_create", fake)
    with pytest.raises(cc.ClaudeUnavailable, match="credits are used up"):
        cc.create_message(messages=[])
    assert cc.last_problem and "credits" in cc.last_problem["message"]


def test_other_bad_requests_stay_bugs(monkeypatch):
    def fake(**_):
        raise _bad_request("messages: field required")
    monkeypatch.setattr(cc, "_create", fake)
    with pytest.raises(anthropic.BadRequestError):
        cc.create_message(messages=[])


def test_success_clears_problem(monkeypatch):
    cc.last_problem = {"message": "x", "at": "y"}
    monkeypatch.setattr(cc, "_create", lambda **_: "ok")
    assert cc.create_message(messages=[]) == "ok" and cc.last_problem is None
