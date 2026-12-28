"""pydantic-ai: any model PydanticAI can call, or a compatible endpoint.

A reply goes back to the provider exactly as it came, with its signed reasoning.
When a view plugin edits a reply, the provider gets its text and calls only. For
the very last reply that has a downside: the edit loses the signed reasoning, and
a provider that wants it with the results of its calls refuses the request. The
harness then undoes the edit (`RequestRejected`).
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlsplit

from pydantic import model_validator
from pydantic_ai import messages as pai
from pydantic_ai.direct import model_request
from pydantic_ai.exceptions import ContentFilterError, ModelAPIError, ModelHTTPError
from pydantic_ai.models import Model, ModelRequestParameters, infer_model
from pydantic_ai.tools import ToolDefinition

from miragen.credentials import PROVIDER_CREDENTIAL_ENV
from miragen.harness.native.api import (
    API, BaseModel, CallUsage, ContextFull, Facts, Message, ModelError, ModelReply, ModelRequest,
    Plugin, PluginError, Registrar, RequestRejected, ToolCall, Unavailable, api_key,
)
from miragen.memory.selection import (
    KEYLESS_PLACEHOLDER, endpoint_model, validate_selector_config,
)
from miragen.runs import _pai_token_fields

RAW_KIND = "pydantic-ai/1"
# Keys that no profile can be granted under these names, so credentials.py leaves them out.
_OTHER_KEYS = {"huggingface": ("HF_TOKEN",), "heroku": ("HEROKU_INFERENCE_KEY",)}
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
    try:
        validate_selector_config(r.facts.model, settings.base_url, settings.api_key_env)
    except ValueError as exc:
        raise PluginError(str(exc)) from None
    r.model(_asking(settings, r.facts))


def _asking(settings: Settings, facts: Facts) -> Callable[[ModelRequest], Awaitable[ModelReply]]:
    made: list[tuple[Model, list[str]]] = []  # with the first request: a check needs no key
    options = _options(facts)

    async def ask(request: ModelRequest) -> ModelReply:
        if not made:
            keys = _keys(settings, request.model)
            made.append((_model(settings, request.model, keys), keys))
        model, keys = made[0]
        try:
            response = await model_request(
                model, _messages(request),
                model_settings=options | ({"thinking": request.effort} if request.effort else {}),
                model_request_parameters=ModelRequestParameters(function_tools=[
                    ToolDefinition(name=t.name, description=t.description or None,
                                   parameters_json_schema=t.parameters) for t in request.tools]))
        # Some servers repeat the key they were given. `from None`: a cause would be
        # printed with its text.
        except ContentFilterError as exc:
            return ModelReply(text=_without(keys, exc), finish="refused")
        except ModelHTTPError as exc:
            says = _without(keys, exc)
            if exc.status_code in (408, 409, 429) or exc.status_code >= 500:
                raise Unavailable(says) from None
            if exc.status_code == 413 or (exc.status_code == 400 and _TOO_LONG.search(says)):
                raise ContextFull(says) from None
            if exc.status_code in (400, 422):
                raise RequestRejected(says) from None
            if exc.status_code in (401, 403):  # or repeat a part of it
                raise ModelError(f"the provider refused the key (HTTP {exc.status_code})") from None
            raise ModelError(says) from None
        except ModelAPIError as exc:
            raise Unavailable(_without(keys, exc)) from None
        return _reply(response)

    return ask


def _keys(settings: Settings, name: str) -> list[str]:
    """What the provider may be given as a key."""
    if settings.base_url is not None:
        return [api_key(settings.api_key_env)]
    provider = name.partition(":")[0]
    known = PROVIDER_CREDENTIAL_ENV.get(provider) or _OTHER_KEYS.get(provider, ())
    return [os.environ[variable] for variable in known if os.environ.get(variable)]


def _without(keys: Iterable[str], exc: Exception) -> str:
    says = str(exc)
    for key in sorted(keys, key=len, reverse=True):  # one can be the start of another
        if key != KEYLESS_PLACEHOLDER:
            says = says.replace(key, "[the key]")
    return says


def _model(settings: Settings, name: str, keys: list[str]) -> Model:
    if settings.base_url is not None:
        return endpoint_model(name, settings.base_url, keys[0])
    try:
        return infer_model(name)
    except Exception as exc:  # no key, or no such provider: each client has its own error
        raise ModelError(_without(keys, exc)) from None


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
    """The reply as the provider gave it, when this plugin has it. It has not when
    another one asked for it, or when it was edited."""
    if m.raw_kind != RAW_KIND:
        text: list[pai.ModelResponsePart] = [pai.TextPart(m.text)] if m.text else []
        return pai.ModelResponse(timestamp=_NO_TIME, parts=[*text, *(
            pai.ToolCallPart(tool_name=c.name, args=_as_object(c), tool_call_id=c.id)
            for c in m.calls)])
    response = pai.ModelMessagesTypeAdapter.validate_python([m.raw])[0]
    assert isinstance(response, pai.ModelResponse)
    calls = iter(m.calls)  # made of these parts, in this order
    return replace(response, parts=[
        replace(part, args=_as_object(c))
        if isinstance(part, pai.ToolCallPart) and (c := next(calls)).args is None else part
        for part in response.parts])


def _as_object(call: ToolCall) -> dict[str, Any]:
    """The arguments of a call that was cut off, say, are no JSON object. A server that
    reads the history would refuse it with every request from then on."""
    return {pai.INVALID_JSON_KEY: call.written} if call.args is None else call.args


def _reply(response: pai.ModelResponse) -> ModelReply:
    if response.finish_reason == "error":
        raise Unavailable("the provider ended its reply with an error")
    calls = []
    for part in response.parts:
        if isinstance(part, pai.ToolCallPart):
            args, written = part.args, part.args_as_json_str()
            if not isinstance(args, dict):
                try:
                    args = json.loads(args or "{}", parse_constant=_no_constant)
                except ValueError:
                    args = None
            calls.append(ToolCall(id=part.tool_call_id, name=part.tool_name, written=written,
                                  args=args if isinstance(args, dict) else None))
    text = "\n\n".join(p.content for p in response.parts if isinstance(p, pai.TextPart))
    return ModelReply(
        text=text, calls=tuple(calls),
        finish={"length": "cut_off", "content_filter": "refused"}.get(  # type: ignore[arg-type]
            response.finish_reason or "", "done"),
        usage=CallUsage(at=response.timestamp, model=response.model_name,
                        **_pai_token_fields(response.usage)),
        raw=pai.ModelMessagesTypeAdapter.dump_python([response], mode="json")[0], raw_kind=RAW_KIND)


def _no_constant(name: str) -> None:
    raise ValueError(f"{name} is not JSON")


plugin = Plugin(name="pydantic-ai", api=API, register=_register, settings=Settings)
