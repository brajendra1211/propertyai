"""Single place where the app talks to Claude.

Every call goes through `create_message`, which turns on server-side refusal
fallbacks (`fallbacks="default"`): if the primary model declines a request,
the API re-runs it on a suitable fallback model inside the same call.
"""
from datetime import datetime, timezone
from functools import lru_cache

import anthropic

from app.core.config import get_settings

FALLBACK_BETA = "server-side-fallback-2026-07-01"


@lru_cache
def get_client() -> anthropic.Anthropic:
    key = get_settings().anthropic_api_key
    return anthropic.Anthropic(api_key=key) if key else anthropic.Anthropic()


class ClaudeUnavailable(RuntimeError):
    """Claude could not be reached: no/invalid API key, no credits, overload or network failure."""


# Shown on the admin overview: the last time Claude was unavailable and why (cleared on success).
last_problem: dict | None = None


def create_message(*, model: str | None = None, effort: str | None = None, max_tokens: int | None = None,
                   stream: bool = False, **kwargs):
    """stream=True for long outputs (avoids HTTP timeouts); returns the final message either way."""
    global last_problem
    try:
        result = _create(model=model, effort=effort, max_tokens=max_tokens, stream=stream, **kwargs)
        last_problem = None
        return result
    except ClaudeUnavailable:
        raise
    except Exception as e:
        try:
            _raise_unavailable(e)
        except ClaudeUnavailable as u:
            last_problem = {"message": str(u), "at": datetime.now(timezone.utc).isoformat()}
            raise
        raise


def _raise_unavailable(e: Exception) -> None:
    """Re-raise known 'Claude cannot be used' errors as ClaudeUnavailable; return otherwise."""
    try:
        raise e
    except anthropic.AuthenticationError as e:
        raise ClaudeUnavailable("ANTHROPIC_API_KEY is invalid. Check the key in .env.") from e
    except anthropic.APIConnectionError as e:
        raise ClaudeUnavailable("Could not reach the Claude API. Check the internet connection.") from e
    except anthropic.BadRequestError as e:
        if "credit balance" in str(e).lower():
            raise ClaudeUnavailable("The AI service is paused: Anthropic API credits are used up. "
                                    "The administrator must add credits (console.anthropic.com > Billing).") from e
        raise
    except anthropic.PermissionDeniedError as e:
        raise ClaudeUnavailable("The Anthropic API key is not allowed to use this model. Check the key.") from e
    except (anthropic.RateLimitError, anthropic.InternalServerError) as e:
        raise ClaudeUnavailable("The AI service is busy right now. Please try again in a minute.") from e
    except TypeError as e:
        if "authentication method" not in str(e):
            raise
        raise ClaudeUnavailable("ANTHROPIC_API_KEY is not set. Add it to .env and restart the server.") from e


# Server-side refusal fallbacks exist only on these models (Haiku has none).
_FALLBACK_MODELS = ("claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5", "claude-fable-")


def _params(*, model, effort, max_tokens, json_schema=None, **kwargs) -> dict:
    settings = get_settings()
    model = model or settings.llm_model
    output_config = {"effort": effort or settings.llm_effort}
    if json_schema is not None:
        output_config["format"] = {"type": "json_schema", "schema": json_schema}
    params = dict(model=model, max_tokens=max_tokens or settings.llm_max_tokens,
                  output_config=output_config, **kwargs)
    if model.startswith(_FALLBACK_MODELS):
        params.update(betas=[FALLBACK_BETA], fallbacks="default")
    return params


def _create(*, model, effort, max_tokens, stream=False, json_schema=None, **kwargs):
    params = _params(model=model, effort=effort, max_tokens=max_tokens, json_schema=json_schema, **kwargs)
    if stream:
        with get_client().beta.messages.stream(**params) as s:
            return s.get_final_message()
    return get_client().beta.messages.create(**params)


def stream_message(*, model: str | None = None, effort: str | None = None, max_tokens: int | None = None, **kwargs):
    """Generator: yields ("text", piece) while Claude writes, then ("final", message).
    Errors are mapped like create_message (ClaudeUnavailable for credits/key/overload)."""
    global last_problem
    params = _params(model=model, effort=effort, max_tokens=max_tokens, **kwargs)
    try:
        with get_client().beta.messages.stream(**params) as s:
            for event in s:
                if event.type == "content_block_delta" and getattr(event.delta, "type", "") == "text_delta":
                    yield "text", event.delta.text
            final = s.get_final_message()
        last_problem = None
    except ClaudeUnavailable:
        raise
    except Exception as e:
        try:
            _raise_unavailable(e)
        except ClaudeUnavailable as u:
            last_problem = {"message": str(u), "at": datetime.now(timezone.utc).isoformat()}
            raise
        raise
    yield "final", final


def response_text(response) -> str:
    return "".join(b.text for b in response.content if b.type == "text")
