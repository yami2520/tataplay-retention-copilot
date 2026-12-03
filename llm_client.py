
import os
import time
import warnings

import mock_llm

BASE_DELAY = 0.05
MODEL = "openai/gpt-4o-mini"


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Call the mock or live chat API and return assistant text."""

    mode = os.getenv("LLM_MODE", "mock").lower()

    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    if mode == "live":
        import requests

        url = os.getenv(
            "LLM_API_URL",
            "https://openrouter.ai/api/v1/chat/completions"
        )
        api_key = os.getenv("LLM_API_KEY")

        if not api_key:
            raise ValueError("LLM_API_KEY is required in live mode.")

        post = requests.post

    elif mode == "mock":
        url = mock_llm.URL
        api_key = os.getenv("LLM_API_KEY", "mock-token")
        post = mock_llm.post

    else:
        raise ValueError("LLM_MODE must be 'mock' or 'live'.")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    retries = 0

    while True:
        response = post(
            url,
            headers=headers,
            json=payload,
            timeout=30
        )

        status = response.status_code

        if status == 429:
            if retries >= 3:
                raise RuntimeError(
                    "429: Rate limit exceeded after 3 retries."
                )

            delay = BASE_DELAY * (2 ** retries)
            time.sleep(delay)
            retries += 1
            continue

        if status == 400:
            raise RuntimeError("400: Bad request.")

        if status == 401:
            raise RuntimeError("401: Unauthorized. Check API credentials.")

        if status == 404:
            raise RuntimeError("404: API endpoint not found.")

        if status != 200:
            raise RuntimeError(f"API request failed: HTTP {status}")

        data = response.json()

        try:
            choice = data["choices"][0]
            content = choice["message"]["content"]
            finish_reason = choice["finish_reason"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("Invalid API response format.") from exc

        if finish_reason == "length":
            warnings.warn(
                "LLM response was truncated because max_tokens was reached.",
                RuntimeWarning
            )

        if not isinstance(content, str):
            raise RuntimeError("LLM returned non-text content.")

        return content
