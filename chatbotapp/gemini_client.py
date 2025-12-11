"""Lightweight Gemini API connection logic.

This module provides a small, dependency-light client for calling
Google's Gemini / Generative Language HTTP API endpoints.

It is intentionally minimal: it manages an authenticated session,
retries, request/response parsing, and a simple `send_message` method.

Note: install `requests` in your environment: `pip install requests`.
"""
from __future__ import annotations

import os
import json
from typing import Optional

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


class GeminiClient:
    """Simple Gemini / Generative Language HTTP client.

    Usage:
        client = GeminiClient(api_key=os.getenv("GEMINI_API_KEY"))
        reply = client.send_message("Hello")

    The client expects a Bearer API key stored in the `GEMINI_API_KEY`
    environment variable by default (you can also pass `api_key`).

    The exact request/response JSON shapes can vary by API version;
    this client uses a common shape that works for `generateMessage`-
    style endpoints. Customize `base_url` or payload formatting if
    your target endpoint differs.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gemini-1.0",
        base_url: str = "https://generativelanguage.googleapis.com/v1beta2",
        timeout: int = 30,
        max_retries: int = 3,
    ) -> None:
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError(
                "Gemini API key not provided. Set GEMINI_API_KEY or pass api_key."
            )

        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

        # Prepare a requests Session with a retry strategy
        self.session = requests.Session()
        retries = Retry(
            total=max_retries,
            backoff_factor=0.3,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("GET", "POST"),
        )
        adapter = HTTPAdapter(max_retries=retries)
        self.session.mount("https://", adapter)
        self.session.mount("http://", adapter)

        # Default headers
        self.session.headers.update(
            {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            }
        )

    def _request(self, method: str, url: str, **kwargs) -> dict:
        """Internal HTTP helper. Returns parsed JSON or raises.

        Raises requests.HTTPError on non-2xx responses.
        """
        resp = self.session.request(method, url, timeout=self.timeout, **kwargs)
        resp.raise_for_status()
        if resp.text:
            try:
                return resp.json()
            except json.JSONDecodeError:
                raise ValueError("Response is not valid JSON: %r" % resp.text)
        return {}

    def send_message(
        self, text: str, temperature: float = 0.0, max_output_tokens: int = 512
    ) -> str:
        """Send a text message to the model and return the text reply.

        This method uses a `generateMessage`-style endpoint. If your
        Gemini API endpoint requires a different payload shape, adapt
        the `payload` dictionary accordingly.
        """
        endpoint = f"{self.base_url}/models/{self.model}:generateMessage"

        payload = {
            "messages": [
                {"author": "user", "content": [{"type": "text", "text": text}]}
            ],
            "temperature": temperature,
            "maxOutputTokens": max_output_tokens,
        }

        data = self._request("POST", endpoint, json=payload)

        # Response parsing: try common patterns safely
        # 1) v1-like: {'candidates': [{'content': [{'text': '...'}]}]}
        try:
            if "candidates" in data and isinstance(data["candidates"], list):
                first = data["candidates"][0]
                if isinstance(first, dict) and "content" in first:
                    for item in first["content"]:
                        if isinstance(item, dict) and "text" in item:
                            return item["text"]
                        if isinstance(item, str):
                            return item
                # fallback to a raw text field
                if "text" in first:
                    return first["text"]

            # 2) alternative shape: {'output': [{'text': '...'}]}
            if "output" in data and isinstance(data["output"], list):
                for item in data["output"]:
                    if isinstance(item, dict) and "text" in item:
                        return item["text"]

            # 3) direct top-level candidates as string
            if isinstance(data, dict):
                for key in ("text", "response", "content"):
                    if key in data and isinstance(data[key], str):
                        return data[key]

        except Exception:
            # Fall through to a conservative fallback below
            pass

        # If we couldn't parse a reply, return the raw JSON as string for debugging
        return json.dumps(data)


__all__ = ["GeminiClient"]
