
"""Reliable client for the supplied offline mock LLM and a configurable live endpoint."""

import os
import time
import warnings

import mock_llm


MODEL = "openai/gpt-4o-mini"
BASE_DELAY = 0.05
MAX_RETRIES = 3


def call_llm(messages, temperature=0.0, max_tokens=300):
    """
    Send chat messages to the configured LLM endpoint.

    Uses mock_llm by default. When LLM_MODE=live, uses requests.post
    with the API key stored in OPENROUTER_API_KEY.

    Retries HTTP 429 responses up to three times with exponential backoff.
    Returns generated assistant text for HTTP 200 responses.
    Raises RuntimeError for unsuccessful HTTP responses.
    """
    mode = os.getenv("LLM_MODE", "mock").lower()

    if mode == "live":
        import requests

        url = os.getenv(
            "LLM_URL",
            "https://openrouter.ai/api/v1/chat/completions"
        )
        api_key = os.getenv("OPENROUTER_API_KEY")

        if not api_key:
            raise RuntimeError(
                "LLM_MODE is live, but OPENROUTER_API_KEY is not set."
            )

        post_function = requests.post

    else:
        url = mock_llm.URL
        api_key = "offline-mock-token"
        post_function = mock_llm.post

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    for attempt in range(MAX_RETRIES + 1):
        response = post_function(
            url,
            headers=headers,
            json=payload,
            timeout=30
        )

        if response.status_code == 200:
            result = response.json()
            choice = result["choices"][0]

            if choice.get("finish_reason") == "length":
                warnings.warn(
                    "The model response was cut short because it reached "
                    "the max_tokens limit.",
                    RuntimeWarning
                )

            return choice["message"]["content"]

        if response.status_code == 429:
            if attempt < MAX_RETRIES:
                delay = BASE_DELAY * (2 ** attempt)
                time.sleep(delay)
                continue

            raise RuntimeError(
                f"LLM request failed: HTTP 429 after "
                f"{MAX_RETRIES} retries. Response: {response.text}"
            )

        raise RuntimeError(
            f"LLM request failed: HTTP {response.status_code}. "
            f"Response: {response.text}"
        )

    raise RuntimeError("LLM request failed after exhausting retries.")
