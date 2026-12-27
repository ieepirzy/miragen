"""pydantic-ai: any model PydanticAI can call, or a compatible endpoint."""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlsplit

from pydantic import model_validator
from pydantic_ai import messages as pai
from pydantic_ai.direct import model_request
from pydantic_ai.exceptions import ContentFilterError, ModelAPIError, ModelHTTPError
from pydantic_ai.models import Model, ModelRequestParameters, infer_model
from pydantic_ai.tools import ToolDefinition

from miragen.harness.native.api import (
    API, BaseModel, CallUsage, ContextFull, Facts, Message, ModelReply, ModelRequest, Plugin,
    Registrar, RequestRejected, ToolCall, Unavailable,
)
from miragen.memory.selection import endpoint_model, resolve_api_key, validate_selector_config
from miragen.runs import _pai_token_fields

RAW_KIND = "pydantic-ai/1"
# Parts carry a time that no provider is sent. A fixed one, so that the same
# conversation is the same request.
_NO_TIME = datetime(1970, 1, 1, tzinfo=UTC)
_TOO_LONG = re.compile(
    r"context.?(length|window|size)|prompt is too long|input is too long|too many (input )?tokens|"
    r"maximum (context|number of tokens)|exceeds? the (model|token)", re.IGNORECASE)


class Settings(BaseModel, extra="forbid"):
    base_url: str | None = None  # an OpenAI- or Anthropic-compatible endpoint
    api_key_env: str | None = None  # the name of the variable with its key

    @model_validator(mode="after")
    def _key_needs_an_endpoint(self) -> Settings:
        validate_selector_config(None, self.base_url, self.api_key_env)
        address = urlsplit(self.base_url or "")
        if address.username or address.password or address.query:
            # Settings are written into the session's log.
            raise ValueError("base_url may not hold a user, a password or a query: name the "
                             "variable that has the key in api_key_env")
        return self


def _register(r: Registrar) -> None:
    settings: Settings = r.settings
    validate_selector_config(r.facts.model, settings.base_url, settings.api_key_env)
    r.model(_asking(settings, r.facts))


def _asking(settings: Settings, facts: Facts) -> Callable[[ModelRequest], Awaitable[ModelReply]]:
    made: list[Model] = []  # with the first request: checking a profile needs no key
    options = _options(facts)

    async def ask(request: ModelRequest) -> ModelReply:
        if not made:
            made.append(infer_model(request.model) if settings.base_url is None else endpoint_model(
                request.model, settings.base_url, resolve_api_key(settings.api_key_env)))
        try:
            response = await model_request(
                made[0], _messages(request),
                model_settings=options | ({"thinking": request.effort} if request.effort else {}),
                model_request_parameters=ModelRequestParameters(function_tools=[
                    ToolDefinition(name=t.name, description=t.description or None,
                                   parameters_json_schema=t.parameters) for t in request.tools]))
        except ContentFilterError as exc:
            return ModelReply(text=str(exc), finish="refused")
        except ModelHTTPError as exc:
            if exc.status_code in (408, 409, 429) or exc.status_code >= 500:
                raise Unavailable(str(exc)) from exc
            if exc.status_code == 413 or (exc.status_code == 400 and _TOO_LONG.search(str(exc))):
                raise ContextFull(str(exc)) from exc
            if exc.status_code in (400, 422):
                raise RequestRejected(str(exc)) from exc
            raise
        except ModelAPIError as exc:
            raise Unavailable(str(exc)) from exc
        return _reply(response)

    return ask


def _options(facts: Facts) -> dict[str, Any]:
    options: dict[str, Any] = {"max_tokens": facts.max_output_tokens,
                               "temperature": facts.temperature}
    if facts.model.startswith("anthropic:"):
        # The provider with a cache that has to be asked for.
        options |= {"anthropic_cache_instructions": True, "anthropic_cache_tool_definitions": True,
                    "anthropic_cache": True}
    return {k: v for k, v in options.items() if v is not None}


def _messages(request: ModelRequest) -> list[pai.ModelMessage]:
    out: list[pai.ModelMessage] = []
    parts: list[pai.ModelRequestPart] = []

    def flush() -> None:
        if parts:
            out.append(pai.ModelRequest(parts=list(parts), instructions=request.system))
            parts.clear()

    for m in request.messages:
        if m.role == "assistant":
            flush()
            out.append(_response(m))
        elif m.role == "tool":
            parts.append(pai.ToolReturnPart(
                tool_name=m.tool, content=m.text, tool_call_id=m.call_id, timestamp=_NO_TIME,
                outcome="success" if m.ok else "failed"))
        else:
            parts.append(pai.UserPromptPart(content=m.text, timestamp=_NO_TIME))
    flush()
    return out


def _response(m: Message) -> pai.ModelResponse:
    """The reply as the provider gave it, when this plugin has it; with its
    text replaced when that was edited since."""
    if m.raw_kind != RAW_KIND:
        text: list[pai.ModelResponsePart] = [pai.TextPart(m.text)] if m.text else []
        return pai.ModelResponse(timestamp=_NO_TIME, parts=[*text, *(
            pai.ToolCallPart(tool_name=c.name, args=c.written if c.args is None else c.args,
                             tool_call_id=c.id) for c in m.calls)])
    response = pai.ModelMessagesTypeAdapter.validate_python([m.raw])[0]
    assert isinstance(response, pai.ModelResponse)
    if _text(response) != m.text:
        kept: list[pai.ModelResponsePart] = []
        for part in response.parts:
            if not isinstance(part, pai.TextPart):
                kept.append(part)
            elif m.text and not any(isinstance(p, pai.TextPart) for p in kept):
                kept.append(pai.TextPart(m.text))
        response.parts = kept
    return response


def _reply(response: pai.ModelResponse) -> ModelReply:
    if response.finish_reason == "error":
        raise Unavailable("the provider ended its reply with an error")
    calls = []
    for part in response.parts:
        if isinstance(part, pai.ToolCallPart):
            args, written = part.args, part.args_as_json_str()
            if not isinstance(args, dict):
                try:
                    args = json.loads(args or "{}")
                except ValueError:
                    args = None
            calls.append(ToolCall(part.tool_call_id, part.tool_name,
                                  args if isinstance(args, dict) else None, written))
    return ModelReply(
        text=_text(response), calls=tuple(calls),
        finish={"length": "cut_off", "content_filter": "refused"}.get(  # type: ignore[arg-type]
            response.finish_reason or "", "done"),
        usage=CallUsage(at=response.timestamp, model=response.model_name,
                        **_pai_token_fields(response.usage)),
        raw=pai.ModelMessagesTypeAdapter.dump_python([response], mode="json")[0], raw_kind=RAW_KIND)


def _text(response: pai.ModelResponse) -> str:
    return "\n\n".join(p.content for p in response.parts if isinstance(p, pai.TextPart))


plugin = Plugin(name="pydantic-ai", api=API, register=_register, settings=Settings)
