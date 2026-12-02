"""Chat model client configured from environment variables.

Works with the public OpenAI API or any OpenAI-compatible endpoint
(for example a self-hosted or organisation-managed gateway).
"""
import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

DEFAULT_CHAT_MODEL = "gpt-4o-mini"
DEFAULT_TIMEOUT_SECONDS = 60


def get_required_env(name: str) -> str:
    """Return a required, non-empty environment variable.

    Raises:
        ValueError: If the variable is missing or empty.
    """
    value = os.getenv(name)
    if not value:
        raise ValueError(f"Missing environment variable: {name}")
    return value


def _timeout_seconds() -> int:
    try:
        timeout = int(os.getenv("OPENAI_TIMEOUT_SECONDS", str(DEFAULT_TIMEOUT_SECONDS)))
    except ValueError as exc:
        raise ValueError("OPENAI_TIMEOUT_SECONDS must be an integer") from exc
    if timeout <= 0:
        raise ValueError("OPENAI_TIMEOUT_SECONDS must be positive")
    return timeout


def create_llm(model: str | None = None) -> ChatOpenAI:
    """Create the chat client used by the agent.

    Environment variables:
        OPENAI_API_KEY: API key (required).
        OPENAI_CHAT_MODEL: Model or deployment name (default: gpt-4o-mini).
        OPENAI_BASE_URL: Optional OpenAI-compatible endpoint URL.
        OPENAI_API_VERSION: Optional. When set, requests are routed to
            ``{OPENAI_BASE_URL}/openai/deployments/{model}`` with an
            ``api-version`` query parameter (deployment-style gateways).
        OPENAI_TIMEOUT_SECONDS: Request timeout (default: 60).
    """
    load_dotenv()
    api_key = get_required_env("OPENAI_API_KEY")
    if model is None:
        model = os.getenv("OPENAI_CHAT_MODEL") or DEFAULT_CHAT_MODEL
    elif not model.strip():
        raise ValueError("Chat model name must not be blank")

    base_url = (os.getenv("OPENAI_BASE_URL") or "").rstrip("/") or None
    api_version = os.getenv("OPENAI_API_VERSION")
    options = {}
    if api_version:
        if base_url is None:
            raise ValueError("OPENAI_BASE_URL is required when OPENAI_API_VERSION is set")
        base_url = f"{base_url}/openai/deployments/{model}"
        options["default_query"] = {"api-version": api_version}

    return ChatOpenAI(
        model=model,
        base_url=base_url,
        api_key=api_key,
        temperature=0.0,
        timeout=_timeout_seconds(),
        max_retries=2,
        **options,
    )
