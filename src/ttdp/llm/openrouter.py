"""OpenRouter chat client, OpenAI-API compatible."""
import os
import re

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*\n?(.*?)\n?```", re.DOTALL)


def _strip_markdown_fences(text: str) -> str:
    """Extract content from a ```...``` fence if present, else return as-is.

    Handles common Claude/GPT-4 patterns:
```json
        [4]
```
    Or with surrounding prose. Returns trimmed inner content; if no fence,
    returns the original text stripped.
    """
    text = text.strip()
    m = _FENCE_RE.search(text)
    if m:
        return m.group(1).strip()
    return text


class OpenRouterChat:
    """Synchronous chat completion via OpenRouter."""

    BASE_URL = "https://openrouter.ai/api/v1"

    def __init__(self, default_model: str, api_key: str | None = None):
        api_key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError(
                "OPENROUTER_API_KEY env var is not set. "
                "Put it in .env or export it."
            )
        self.client = OpenAI(api_key=api_key, base_url=self.BASE_URL)
        self.default_model = default_model

    def chat(
        self,
        messages: list[dict],
        model: str | None = None,
        temperature: float = 0.0,
        strip_fences: bool = True,
    ) -> str:
        response = self.client.chat.completions.create(
            model=model or self.default_model,
            messages=messages,
            temperature=temperature,
        )
        content = response.choices[0].message.content
        return _strip_markdown_fences(content) if strip_fences else content