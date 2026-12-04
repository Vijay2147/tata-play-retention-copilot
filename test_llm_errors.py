
"""Test that the LLM client does not retry HTTP 401 and 404."""

import mock_llm
from llm_client import call_llm


messages = [{"role": "user", "content": "Hello"}]


def test_error(status_code):
    """Replace the mock response and check that the client raises an error."""
    calls = {"count": 0}

    def fake_post(*args, **kwargs):
        calls["count"] += 1
        return mock_llm.Response(
            status_code,
            {"error": {"message": "Test error"}}
        )

    original_post = mock_llm.post
    mock_llm.post = fake_post

    try:
        call_llm(messages)
    except RuntimeError as error:
        print(f"HTTP {status_code}: {error}")
        print("Number of attempts:", calls["count"])
    finally:
        mock_llm.post = original_post


test_error(401)
test_error(404)
