"""LM Studio backend adapter. OpenAI-compatible SSE. Auto-detect at :1234."""
from __future__ import annotations

from typing import Any, AsyncIterator

import httpx

from techne.connection.base import (
    BackendAdapter,
    RequestMessage,
    ResponseEvent,
    ToolDefinition,
)
from techne.connection.openai_compat import (
    _messages_to_openai,
    _parse_openai_completion,
    _tool_defs_to_openai,
    parse_openai_sse_stream,
)
from techne.errors import ConnectionError as TechneConnectionError, lmstudio_unreachable

DEFAULT_ENDPOINT = "http://localhost:1234"


class LMStudioAdapter(BackendAdapter):
    """Adapter for LM Studio's local server."""

    def __init__(
        self,
        endpoint: str = DEFAULT_ENDPOINT,
        model: str = "",
        api_key: str = "",
    ) -> None:
        super().__init__(endpoint, model, api_key)

    async def health_check(self) -> bool:
        try:
            async with self._make_client(timeout=5.0) as client:
                r = await client.get(f"{self.endpoint}/v1/models")
                return r.status_code == 200
        except httpx.TransportError:
            return False

    async def list_models(self) -> list[str]:
        async with self._make_client() as client:
            r = await client.get(f"{self.endpoint}/v1/models")
            r.raise_for_status()
            data = r.json()
            return [m["id"] for m in data.get("data", [])]

    async def send_request(
        self,
        messages: list[RequestMessage],
        tools: list[ToolDefinition] | None = None,
        stream: bool = True,
    ) -> AsyncIterator[ResponseEvent]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": _messages_to_openai(messages),
            "stream": stream,
        }
        if tools:
            body["tools"] = _tool_defs_to_openai(tools)

        try:
            async with self._make_client() as client:
                if stream:
                    async with client.stream(
                        "POST", f"{self.endpoint}/v1/chat/completions", json=body
                    ) as response:
                        response.raise_for_status()
                        async for event in parse_openai_sse_stream(response):
                            yield event
                else:
                    r = await client.post(
                        f"{self.endpoint}/v1/chat/completions", json=body
                    )
                    r.raise_for_status()
                    async for event in _parse_openai_completion(r.json()):
                        yield event
        except httpx.ConnectError:
            raise lmstudio_unreachable(self.endpoint)
        except httpx.TimeoutException:
            raise TechneConnectionError(
                f"LM Studio at {self.endpoint} did not respond in time",
                hint="Check that LM Studio is running and the local server is enabled.",
            )
