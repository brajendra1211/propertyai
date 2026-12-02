"""Single place where the app talks to Claude.

Every call goes through `create_message`, which turns on server-side refusal
fallbacks (`fallbacks="default"`): if the primary model declines a request,
the API re-runs it on a suitable fallback model inside the same call.
"""
from functools import lru_cache

import anthropic

from app.core.config import get_settings

FALLBACK_BETA = "server-side-fallback-2026-07-01"


@lru_cache
def get_client() -> anthropic.Anthropic:
    key = get_settings().anthropic_api_key
    return anthropic.Anthropic(api_key=key) if key else anthropic.Anthropic()


class ClaudeUnavailable(RuntimeError):
    """Claude could not be reached: no/invalid API key, or network failure."""


def create_message(*, model: str | None = None, effort: str | None = None, max_tokens: int | None = None,
                   stream: bool = False, **kwargs):
    """stream=True for long outputs (avoids HTTP timeouts); returns the final message either way."""
    try:
        return _create(model=model, effort=effort, max_tokens=max_tokens, stream=stream, **kwargs)
    except anthropic.AuthenticationError as e:
        raise ClaudeUnavailable("ANTHROPIC_API_KEY is invalid. Check the key in .env.") from e
    except anthropic.APIConnectionError as e:
        raise ClaudeUnavailable("Could not reach the Claude API. Check the internet connection.") from e
    except TypeError as e:
        if "authentication method" not in str(e):
            raise
        raise ClaudeUnavailable("ANTHROPIC_API_KEY is not set. Add it to .env and restart the server.") from e


def _create(*, model, effort, max_tokens, stream=False, json_schema=None, **kwargs):
    settings = get_settings()
    output_config = {"effort": effort or settings.llm_effort}
    if json_schema is not None:
        output_config["format"] = {"type": "json_schema", "schema": json_schema}
    params = dict(
        model=model or settings.llm_model,
        max_tokens=max_tokens or settings.llm_max_tokens,
        output_config=output_config,
        betas=[FALLBACK_BETA],
        fallbacks="default",
        **kwargs,
    )
    if stream:
        with get_client().beta.messages.stream(**params) as s:
            return s.get_final_message()
    return get_client().beta.messages.create(**params)


def response_text(response) -> str:
    return "".join(b.text for b in response.content if b.type == "text")
